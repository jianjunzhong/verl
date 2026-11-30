# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Engine-agnostic ``sharded_pull`` receiver: read this rank's boxes and write them where they live.

The read happens inside the inference worker rather than in the rollout worker that drives it, so
the weights cross the network once, and each TP rank reads only its own boxes instead of every byte
of every sharded tensor. A dim-1 box arrives column-major and is untransposed on the device on its
way into the parameter (``stored.transpose(-1, -2)``); names without a box arrive whole and go
through ``load_weights``.

Depends only on PyTorch and ``verl.checkpoint_engine.sharded_pull``, so vLLM, SGLang, TRT-LLM, and
custom rollout backends can share it directly.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import threading
import time
from concurrent.futures import Future
from contextlib import nullcontext
from typing import Callable, ContextManager, Mapping, Optional, Sequence

import torch

from verl.utils.device import get_torch_device, get_visible_devices_keyword
from verl.workers.engine.hf_shard import Box
from verl.workers.rollout import rank_local_bake

from . import moe
from .moe import SKIP
from .puller import PulledSnapshot, SnapshotPuller, TornReadError
from .registry import LeaseError

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["BoxSource", "PullReceiver", "RankLocalBakeSource"]

UNTRANSPOSE_BATCH_BYTES = 256 << 20
"""Device scratch for dim-1 boxes staged in host memory before their untranspose."""

LOAD_BATCH_BYTES = 512 << 20
"""Device scratch for whole tensors handed to ``load_weights``."""


def _slices(offset, origin, shape):
    return tuple(slice(o - w, o - w + s) for o, w, s in zip(offset, origin, shape, strict=True))


def _node_index(device: torch.device) -> int:
    """`device`'s index among all of this node's accelerators, not just the visible ones."""
    if device.type == "cpu":
        return 0
    index = device.index or 0
    visible = [d.strip() for d in os.environ.get(get_visible_devices_keyword(), "").split(",") if d.strip()]
    return int(visible[index]) if index < len(visible) and visible[index].isdigit() else index


class BoxSource:
    """The boxes this rank reads and the parameter views they are written into.

    ``boxes`` maps a loader name to its box; a name it does not mention is read whole.
    """

    name = "none"

    def __init__(self):
        self.boxes: dict[str, Optional[Box]] = {}

    def targets(self) -> dict[str, torch.Tensor]:
        """``{hf_name: in-place view}``, each of its box's shape. Looked up per install, since a
        sleep/wake cycle may remap the storage behind the views."""
        return {}

    def begin(self) -> None:  # noqa: B027
        """Called before the first write of an install."""

    def end(self) -> None:  # noqa: B027
        """Called after the last write of an install, before ``process_weights_after_loading``."""


class RankLocalBakeSource(BoxSource):
    """Generic box tracer that dry-runs ``model.load_weights`` using pure PyTorch fake tensors."""

    name = "rank_local_bake"

    def __init__(self, model: torch.nn.Module, shapes: Mapping[str, Sequence[int]]):
        super().__init__()
        self.model = model
        self.plan = rank_local_bake.bake(model, shapes)
        self.boxes = dict(self.plan.boxes)
        self.boxes.update(dict.fromkeys(self.plan.skip, SKIP))

    def targets(self) -> dict[str, torch.Tensor]:
        return rank_local_bake.targets(self.model, self.plan)


class PullReceiver:
    """One per inference worker; lives as long as the worker and survives across versions.

    Args:
        descriptor: what the checkpoint engine handed down (registry, P2P backend, staging).
        device: the worker's device.
        load_weights: the stock loader for names without a box, ``f([(name, tensor), ...])``.
        make_box_source: optional factory ``(shapes, prefer) -> BoxSource`` choosing which boxes
            this rank reads; when None, every tensor is read whole and passed to `load_weights`.
        reader: optional explicit reader/NIC index; defaults to ``_node_index(device)``.
        puller: override of the puller, for tests; by default one is built from `descriptor`.
    """

    def __init__(
        self,
        descriptor: dict,
        device,
        load_weights: Callable[[list], None],
        make_box_source: Optional[Callable[[Mapping[str, tuple[int, ...]], Optional[str]], BoxSource]] = None,
        *,
        reader: Optional[int] = None,
        puller: Optional[SnapshotPuller] = None,
    ):
        self.device = torch.device(device)
        self.load_weights = load_weights
        self.make_box_source = make_box_source
        self.box_source_name = descriptor.get("box_source")
        self.wait_timeout = descriptor.get("wait_timeout", 600.0)
        self.puller = puller if puller is not None else self._new_puller(descriptor, self.device, reader=reader)
        self.source: Optional[BoxSource] = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="sharded-pull", daemon=True)
        self._thread.start()
        self._prefetch: Optional[tuple[int, Future]] = None
        self.last_metrics: dict = {}

    @staticmethod
    def _new_puller(descriptor: dict, device: torch.device, *, reader: Optional[int] = None) -> SnapshotPuller:
        import ray

        from .registry import RaySnapshotRegistry

        if not ray.is_initialized():
            # Inference workers may run as plain subprocesses: join the cluster the registry lives in.
            ray.init(address=descriptor["ray_address"], namespace=descriptor["registry_namespace"])
        # Inference workers often export no LOCAL_RANK, so without this every one of them binds the
        # first NIC; it also spreads readers of a tensor several trainers hold over all of them.
        index = _node_index(device) if reader is None else reader
        return SnapshotPuller(
            RaySnapshotRegistry(
                name=descriptor["registry_name"], namespace=descriptor["registry_namespace"], create=False
            ),
            reader=index,
            device=descriptor["device"],
            p2p_backend=descriptor["p2p_backend"],
            lease_ttl=descriptor["lease_ttl"],
            replica_id=descriptor["replica_id"],
            **{"local_rank": index, **descriptor["p2p_options"]},
        )

    # -- reading ---------------------------------------------------------------------------------

    def _build_box_source(
        self, shapes: Mapping[str, tuple[int, ...]], dtypes: Mapping[str, torch.dtype]
    ) -> BoxSource:
        if self.make_box_source is None:
            return BoxSource()
        try:
            params = inspect.signature(self.make_box_source).parameters
        except (TypeError, ValueError):
            params = {}
        if "dtypes" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return self.make_box_source(shapes, self.box_source_name, dtypes=dtypes)
        return self.make_box_source(shapes, self.box_source_name)

    async def _ensure_boxes(self, manifest) -> None:
        if self.source is not None:
            return
        if hasattr(self.puller, "tensor_metas"):
            metas = moe.expand_metas(await self.puller.tensor_metas(manifest))
            shapes = {name: shape for name, (shape, _) in metas.items()}
            dtypes = {name: dtype for name, (_, dtype) in metas.items()}
        else:
            shapes = moe.expand_shapes(await self.puller.tensor_shapes(manifest))
            dtypes = {}
        self.source = self._build_box_source(shapes, dtypes)
        self.puller.set_boxes(self.source.boxes or None)

    async def _pull(self, min_version: int) -> PulledSnapshot:
        while True:
            manifest = await self.puller.wait_for_version(min_version, timeout=self.wait_timeout)
            await self._ensure_boxes(manifest)
            try:
                return await self.puller.fetch(manifest)
            except (LeaseError, TornReadError) as e:
                logger.warning(f"Pull of version {manifest.version} failed, retrying: {e}")
                await asyncio.sleep(self.puller.poll_interval)

    def prefetch(self, min_version: int) -> bool:
        """Start reading into the host mirror and return at once, so generation goes on.

        Not before the first install: tracing the boxes dry-runs ``load_weights`` on the live
        parameters, which must not happen while the model is generating.
        """
        if self.source is None:
            return False
        if self._prefetch is not None and (self._prefetch[0] >= min_version or not self._prefetch[1].done()):
            # One read at a time into the one mirror: a newer version waits until the read in
            # flight is done, and an install that finds it too old reads again (see _take).
            return True
        self._prefetch = (min_version, asyncio.run_coroutine_threadsafe(self._pull(min_version), self._loop))
        return True

    def prefetch_done(self) -> Optional[bool]:
        """None while the staged read is still in flight; then whether it succeeded."""
        if self._prefetch is None:
            return False
        future = self._prefetch[1]
        if not future.done():
            return None
        return future.exception() is None

    def _take(self, min_version: int) -> PulledSnapshot:
        prefetch, self._prefetch = self._prefetch, None
        if prefetch is not None:
            try:
                pulled = prefetch[1].result()
            except Exception as e:
                logger.warning(f"Prefetch of version {prefetch[0]} failed, reading it now: {e}")
            else:
                if pulled.version >= min_version:
                    return pulled
        return asyncio.run_coroutine_threadsafe(self._pull(min_version), self._loop).result()

    # -- installing ------------------------------------------------------------------------------

    def _synchronize(self) -> None:
        if self.device.type != "cpu":
            get_torch_device().synchronize(self.device)

    def _to_device(self, view: torch.Tensor) -> torch.Tensor:
        return view if view.device == self.device else view.to(self.device, non_blocking=True)

    @torch.no_grad()
    def _untranspose(self, pending: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
        """Write the column-major boxes, a batch at a time; returns the seconds spent transposing."""
        seconds, batch, nbytes = 0.0, [], 0
        for dst, stored in [*pending, (None, None)]:
            if dst is not None:
                batch.append((dst, self._to_device(stored)))
                nbytes += stored.numel() * stored.element_size()
            if batch and (dst is None or nbytes >= UNTRANSPOSE_BATCH_BYTES):
                self._synchronize()
                start = time.perf_counter()
                for target, stored in batch:
                    target.copy_(stored.transpose(-1, -2))
                self._synchronize()
                seconds += time.perf_counter() - start
                batch, nbytes = [], 0
        return seconds

    @torch.no_grad()
    def install(self, pulled: PulledSnapshot) -> dict:
        """Write every pulled box into its target; load the rest whole."""
        targets = self.source.targets() if self.source is not None else {}
        boxes = self.puller.boxes or {}
        source = self.source or BoxSource()
        source.begin()
        transposed, boxed, whole = [], set(), set()
        for segment in pulled.unstacked_segments():
            target = targets.get(segment.name)
            if target is None:
                whole.add(segment.name)
                continue
            boxed.add(segment.name)
            dst = target[_slices(segment.offset, boxes[segment.name][0], segment.shape)]
            stored = segment.view(pulled.buffer)
            if segment.transposed:
                transposed.append((dst, stored))
            else:
                # Straight from the pinned mirror: no device temporary, which would also stay
                # in the caching allocator while the KV cache is being restored.
                dst.copy_(stored, non_blocking=True)
        untranspose_s = self._untranspose(transposed)

        loaded, batch, nbytes = 0, [], 0
        for name, tensor in pulled.assemble(boxes, only=whole):
            batch.append((name, self._to_device(tensor)))
            nbytes += tensor.numel() * tensor.element_size()
            if nbytes >= LOAD_BATCH_BYTES:
                self.load_weights(batch)
                loaded, batch, nbytes = loaded + len(batch), [], 0
        if batch:
            self.load_weights(batch)
            loaded += len(batch)
        source.end()
        # The host mirror is the next prefetch's target: nothing may still be reading it.
        self._synchronize()
        return {
            "box_source": source.name,
            "boxed_names": len(boxed),
            "transposed_boxes": len(transposed),
            "untranspose_s": untranspose_s,
            "loaded_names": loaded,
        }

    def update(self, min_version: int, reload: Optional[Callable[[str], ContextManager]] = None) -> dict:
        """Read (or take the prefetched) version and install it.

        `reload(box_source)` brackets the install alone, once the box source is known: the read
        stays outside it, and only the source in use says whether the engine's reload window is open.
        """
        start = time.perf_counter()
        pulled = self._take(min_version)
        read_s = time.perf_counter() - start
        with reload((self.source or BoxSource()).name) if reload is not None else nullcontext():
            metrics = self.install(pulled)
        metrics.update(
            version=pulled.version,
            pulled_gib=sum(plan.nbytes for plan in self.puller.plans) / 2**30,
            descriptors=self.puller.descriptors,
            read_s=read_s,
            receive_s=time.perf_counter() - start,
        )
        self.last_metrics = metrics
        return metrics

    def close(self) -> None:
        self.puller.close()
        self._loop.call_soon_threadsafe(self._loop.stop)
