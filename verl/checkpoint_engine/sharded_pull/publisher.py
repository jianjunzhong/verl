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
"""The trainer's half: D2H this rank's own boxes into a registered slab, publish, keep training.

The host hop is the point, not a cost to apologise for. It makes the trainer's cost local, fixed
and measurable (0.09-0.11 s for Qwen3-8B and 0.40 s for Qwen3.5-35B-A3B at M=4, 36-42 GiB/s on
H20, within ~1% of a flat contiguous D2H of the same bytes); it keeps a model-sized snapshot out
of HBM while the next forward/backward wants it; and it turns one snapshot into something many
readers can take at different times, which a push cannot do.

Nothing here knows anything about rollout -- that is what the canonical layout buys, and it is
why a replica can join with a TP width the trainer has never heard of.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import torch

from verl.plugin.platform import get_platform
from verl.workers.engine.hf_shard import HFShardMeta

from . import moe
from .layout import SlabLayout, build_slab_layout
from .registry import ShardManifest

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["SnapshotPublisher"]


@dataclass
class _Slot:
    """One of a publisher's ``num_slots`` registered slabs, and the version it holds."""

    buffer: torch.Tensor
    memory: object
    region: object
    version: Optional[int] = None


class SnapshotPublisher:
    """Publishes one trainer rank's boxes as part of a versioned snapshot.

    Args:
        registry: where versions are announced.
        rank: this publisher's rank among the trainer ranks that publish.
        world_size: how many publishers make up a version.
        device: where the slabs live, ``"cpu"`` (pinned host memory) or a device string.
        p2p_backend: P2P backend name, or ``"auto"`` for the platform's own.
        num_slots: versions held at once; 2 lets v+1 pack while v is still being read.
        rollout_dtype: fp32 tensors are cast to this on the way into the slab; None (the default)
            keeps them, which is what a quantizer's fp32 scales need.
        slab_mode: ``canonical`` (default) or ``raw``; see :mod:`.layout`.
        reclaim_timeout: seconds to wait for the leases on the slot being overwritten.
        engine_factory: override of P2P engine construction, for tests.
    """

    def __init__(
        self,
        registry,
        rank: int,
        world_size: int,
        device: str = "cpu",
        p2p_backend: str = "auto",
        num_slots: int = 2,
        rollout_dtype: Optional[torch.dtype] = None,
        slab_mode: str = "canonical",
        reclaim_timeout: float = 600.0,
        engine_factory=None,
        **engine_options,
    ):
        assert num_slots >= 1
        self.registry = registry
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.p2p_backend = p2p_backend
        self.num_slots = num_slots
        self.rollout_dtype = rollout_dtype
        self.slab_mode = slab_mode
        self.reclaim_timeout = reclaim_timeout
        self.engine_factory = engine_factory
        self.engine_options = engine_options

        self.engine = None
        self.layout: Optional[SlabLayout] = None
        self.slots: list[_Slot] = []
        self._stream = None
        self.pack_seconds = 0.0

    @property
    def key(self) -> str:
        """Registry key this publisher stores its layout under."""
        return f"shard:{self.rank}"

    def _new_engine(self):
        if self.engine_factory is not None:
            return self.engine_factory(role="target", **self.engine_options)
        engine = get_platform().new_p2p_engine(role="target", backend=self.p2p_backend, **self.engine_options)
        if engine is None:
            raise RuntimeError(
                f"{get_platform().device_name} has no P2P backend, so it cannot run sharded_pull; "
                "register one from verl-hardware-plugin or pick another checkpoint engine"
            )
        return engine

    def _alloc(self, nbytes: int) -> torch.Tensor:
        if self.device == "cpu":
            return get_platform().alloc_pinned_host(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, device=self.device)

    def _wire_dtype(self, dtype: torch.dtype) -> torch.dtype:
        return self.rollout_dtype if self.rollout_dtype is not None and dtype == torch.float32 else dtype

    async def setup(self, metas: Sequence[HFShardMeta]) -> None:
        """Allocate, register and announce. Idempotent per membership epoch: everything here
        survives a step, and on HIXL nothing may be registered after ``connect`` anyway."""
        if self.layout is not None:
            return
        self.layout = build_slab_layout(metas, mode=self.slab_mode)
        self.engine = self._new_engine()
        for _ in range(self.num_slots):
            buffer = self._alloc(max(self.layout.total_bytes, 1))
            # One registration per slot, never per tensor: HIXL recommends at most ~4K regions
            # per engine, and a 1,811-tensor model would need one per tensor per slot.
            memory = self.engine.register(buffer)
            self.slots.append(_Slot(buffer=buffer, memory=memory, region=self.engine.remote_region(memory)))
        await self.registry.put_layout(self.key, self.layout)
        logger.info(
            f"Publisher {self.rank}: {self.num_slots} slots of "
            f"{self.layout.total_bytes / 2**30:.2f} GiB, {len(self.layout.segments)} segments"
        )

    async def _acquire_slot(self) -> _Slot:
        """The slot holding the oldest version, once nobody is reading it any more."""
        slot = min(self.slots, key=lambda s: -1 if s.version is None else s.version)
        if slot.version is None:
            return slot
        await self.registry.retire(slot.version)
        deadline = time.monotonic() + self.reclaim_timeout
        while not await self.registry.try_reclaim(slot.version):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Version {slot.version} is still leased after {self.reclaim_timeout}s")
            await asyncio.sleep(0.05)
        slot.version = None
        return slot

    def _key(self, meta: HFShardMeta) -> tuple:
        return meta.name, tuple(meta.offset), tuple(meta.local_shape)

    @torch.no_grad()
    def pack(self, local_shards: Iterable[tuple[str, torch.Tensor, HFShardMeta]], slot: _Slot) -> None:
        """Copy this rank's boxes into `slot` as the source yields them. This is the trainer's
        entire blocking cost, and it never holds more than one converted tensor at a time."""
        platform = get_platform()
        device_module = platform.device_module
        if self._stream is None and platform.is_available() and hasattr(device_module, "Stream"):
            # A dedicated stream keeps the D2H off the compute stream; publish still waits for it.
            self._stream = device_module.Stream()
        stream = self._stream
        # Taken out here: inside ``with device_module.stream(stream)`` this would be `stream`
        # itself, and waiting on it would order nothing.
        compute = device_module.current_stream() if stream is not None else None
        expected = iter(self.layout.segments)
        # The source runs on the compute stream (its gathers and casts are compute work); only
        # the copies run on the D2H stream.
        for _name, tensor, meta in local_shards:
            # One segment per local shard, in the same order, and the same box: each copy is whole.
            segment = next(expected, None)
            if segment is None or (segment.name, segment.offset, segment.shape) != self._key(meta):
                raise ValueError(f"Publisher {self.rank}: the local shards changed since the first publish")
            on_device = stream is not None and tensor.device.type != "cpu"
            if on_device:
                # The source produced this on the compute stream, behind whatever the optimizer
                # step still has queued, and may free it as soon as it yields the next one:
                # order the copy after it and keep the memory alive.
                stream.wait_stream(compute)
                tensor.record_stream(stream)
            with device_module.stream(stream) if on_device else contextlib.nullcontext():
                if segment.transposed:
                    # Transpose on the device, then copy contiguously: a strided D2H of the
                    # same bytes is much slower, while this costs 0.7% of the pack.
                    tensor = tensor.transpose(-1, -2).contiguous()
                segment.view(slot.buffer).copy_(tensor, non_blocking=True)
        if next(expected, None) is not None:
            raise ValueError(f"Publisher {self.rank}: the source yielded fewer shards than the first publish")
        if stream is not None:
            stream.synchronize()

    @torch.no_grad()
    async def publish(
        self, local_shards: Iterable[tuple[str, torch.Tensor, HFShardMeta]], version: int
    ) -> ShardManifest:
        """Pack this rank's local shards into a free slot and announce them as part of `version`.

        `local_shards` is what a shard source yields -- ``(hf_name, local view, meta)``, in the same
        order on every call. The first call has to see every shape before it can allocate, so it
        stages through host memory once; every later one streams straight into the slab.
        """
        start = time.perf_counter()
        local_shards = _stack_experts(local_shards)
        if self.layout is None:
            local_shards = [(name, tensor.detach().to("cpu"), meta) for name, tensor, meta in local_shards]
            await self.setup(
                [
                    HFShardMeta(m.name, m.global_shape, self._wire_dtype(m.dtype), m.offset, m.local_shape)
                    for _n, _t, m in local_shards
                ]
            )
        slot = await self._acquire_slot()
        self.pack(local_shards, slot)
        self.pack_seconds = time.perf_counter() - start

        slot.version = version
        manifest = ShardManifest(
            rank=self.rank,
            connect_info=self.engine.connect_info(),
            region=slot.region,
            total_bytes=self.layout.total_bytes,
        )
        await self.registry.publish_shard(manifest, version, self.world_size)
        logger.info(
            f"Publisher {self.rank} published version {version}: {self.layout.total_bytes / 2**30:.2f} GiB in "
            f"{self.pack_seconds:.3f}s ({self.layout.total_bytes / max(self.pack_seconds, 1e-9) / 2**30:.1f} GiB/s)"
        )
        return manifest

    def close(self) -> None:
        if self.engine is not None:
            for slot in self.slots:
                self.engine.unregister(slot.memory)
            self.engine.close()
        self.slots, self.engine, self.layout = [], None, None


def _stack_experts(local_shards: Iterable[tuple[str, torch.Tensor, HFShardMeta]]):
    """Describe stacked ``gate_up_proj [E, 2I, H]`` as ``[2E, I, H]``; see :mod:`.moe`."""
    for name, tensor, meta in local_shards:
        split = moe.split_gate_up(meta)
        if split is not None:
            yield name, tensor.reshape(split.local_shape), split
            continue
        kind = moe.stacked_kind(meta.name)
        if kind is not None and kind[1] == "gate_up_proj" and len(meta.global_shape) == 3:
            raise ValueError(
                f"{meta.name}: a stacked gate_up_proj box must hold whole experts (offset {meta.offset}, "
                f"shape {meta.local_shape} of {meta.global_shape}), or readers cannot tell gate from up"
            )
        yield name, tensor, meta
