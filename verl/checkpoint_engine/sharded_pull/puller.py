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
"""The reader's half: one batched one-sided READ per publisher, under one lease.

A reader takes only the boxes it will load, which is the whole reason the trainer publishes
boxes rather than tensors. It lands them in a pinned host mirror by default (``host_prefetch``)
and copies to the device locally: without hardware GPUDirect RDMA a direct read into device
memory measured 5.5-6.2x slower, because UCX stages it in software anyway -- and reading into
host memory is also what lets a replica prefetch while it is still generating.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Container, Iterator, Mapping, Optional

import torch

from verl.plugin.platform import get_platform

from .layout import (
    Box,
    ReadPlan,
    Segment,
    assign_duplicates,
    build_read_plan,
)
from .registry import LeaseError, SnapshotManifest

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["PulledSnapshot", "SnapshotPuller", "TornReadError"]


class TornReadError(RuntimeError):
    """The lease lapsed during the read, so the local copy may mix two versions."""


@dataclass
class PulledSnapshot:
    """The boxes one reader pulled for one version, in its own receive buffer."""

    version: int
    buffer: torch.Tensor
    segments: list[Segment]

    def unstacked_segments(self) -> Iterator[Segment]:
        """The pulled segments under the names a loader knows: a stacked expert tensor one per expert."""
        for segment in self.segments:
            yield from segment.unstack()

    def assemble(
        self, boxes: Optional[Mapping[str, Box]] = None, only: Optional[Container[str]] = None
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """``(name, tensor)`` per tensor: the box this rank asked for, or the whole tensor.

        A name this rank wanted a box of comes back as that box, which a receiver writes straight
        into its parameter. A name it did not arrives in segments from several publishers and is
        stitched here, one tensor at a time, for the stock loaders. Stacked experts come back one
        expert at a time, under the per-expert names loaders know. `only` restricts this to some
        names: stitching a tensor (and untransposing it, on the CPU) is not free, so a receiver
        that wrote the rest in place must not pay for it.
        """
        by_name: dict[str, list[Segment]] = {}
        for segment in self.unstacked_segments():
            if only is None or segment.name in only:
                by_name.setdefault(segment.name, []).append(segment)
        for name, segments in by_name.items():
            want = (boxes or {}).get(name)
            shape = tuple(want[1]) if want is not None else segments[0].global_shape
            origin = tuple(want[0]) if want is not None else (0,) * len(shape)
            if len(segments) == 1 and tuple(segments[0].shape) == shape:
                view = segments[0].tensor(self.buffer)
                yield name, view.contiguous() if segments[0].transposed else view
                continue
            out = torch.empty(shape, dtype=segments[0].dtype, device=self.buffer.device)
            for segment in segments:
                box = tuple(
                    slice(o - w, o - w + s) for o, w, s in zip(segment.offset, origin, segment.shape, strict=True)
                )
                out[box] = segment.tensor(self.buffer)
            yield name, out


class SnapshotPuller:
    """Pulls one reader's share of a version from every publisher.

    Args:
        registry: where versions are discovered and leases taken.
        reader: this rank's index among the readers. It picks which of several publishers holding
            the same box this rank reads it from (:func:`~.layout.assign_duplicates`), so readers
            spread over the holders, and names the rank in logs. The publishers never see it.
        boxes: the box of each tensor this rank wants, ``{name: (offset, shape)}``. None means
            it wants whole tensors and will slice them itself.
        device: where the receive buffer lives: ``"cpu"`` (pinned, the default staging) or a
            device string (``direct_rh2d``, only worth it behind a positive GDR probe).
        p2p_backend: P2P backend name, or ``"auto"`` for the platform's own.
        lease_ttl: lease duration in seconds, renewed every ``lease_ttl / 3`` during a fetch.
        poll_interval: seconds between registry polls in :meth:`wait_for_version`.
        replica_id: who holds the leases, so they can be revoked when this replica dies.
        engine_factory: override of P2P engine construction, for tests.
    """

    def __init__(
        self,
        registry,
        reader: int = 0,
        boxes: Optional[Mapping[str, Box]] = None,
        device: str = "cpu",
        p2p_backend: str = "auto",
        lease_ttl: float = 60.0,
        poll_interval: float = 0.1,
        replica_id: Optional[str] = None,
        engine_factory=None,
        **engine_options,
    ):
        self.registry = registry
        self.reader = reader
        self.boxes = boxes
        self.device = device
        self.p2p_backend = p2p_backend
        self.lease_ttl = lease_ttl
        self.poll_interval = poll_interval
        self.replica_id = replica_id
        self.engine_factory = engine_factory
        self.engine_options = engine_options

        self.engine = None
        self.buffer = None
        self.memory = None
        self.plans: list[ReadPlan] = []
        self.segments: list[Segment] = []
        self.peers: list[str] = []
        self._sources: Optional[tuple] = None
        self.read_seconds = 0.0

    @property
    def descriptors(self) -> int:
        return sum(len(plan.ranges) for plan in self.plans)

    def _new_engine(self):
        if self.engine_factory is not None:
            return self.engine_factory(role="initiator", **self.engine_options)
        engine = get_platform().new_p2p_engine(role="initiator", backend=self.p2p_backend, **self.engine_options)
        if engine is None:
            raise RuntimeError(f"{get_platform().device_name} has no P2P backend, so it cannot run sharded_pull")
        return engine

    def _alloc(self, nbytes: int) -> torch.Tensor:
        if self.device == "cpu":
            return get_platform().alloc_pinned_host(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, device=self.device)

    def set_boxes(self, boxes: Optional[Mapping[str, Box]]) -> None:
        """Change what this rank reads; the plans are rebuilt on the next fetch."""
        self.boxes = boxes
        self.close()

    async def tensor_metas(self, manifest: SnapshotManifest) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """``{hf_name: (global_shape, dtype)}`` of everything in `manifest`, from the publishers' layouts."""
        metas: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        for shard in manifest.shards:
            layout = await self.registry.get_layout(f"shard:{shard.rank}")
            if layout is None:
                raise LeaseError(f"Publisher {shard.rank} has not announced its layout")
            for segment in layout.segments:
                metas.setdefault(segment.name, (segment.global_shape, segment.dtype))
        return metas

    async def tensor_shapes(self, manifest: SnapshotManifest) -> dict[str, tuple[int, ...]]:
        """``{hf_name: global shape}`` of everything in `manifest`, from the publishers' layouts.

        What a receiver traces its boxes against, so it needs no model files of its own.
        """
        return {name: shape for name, (shape, _) in (await self.tensor_metas(manifest)).items()}

    async def wait_for_version(self, min_version: int = 0, timeout: Optional[float] = None) -> SnapshotManifest:
        """The newest complete version, once it is at least `min_version`."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            manifest = await self.registry.latest_ready()
            if manifest is not None and manifest.version >= min_version:
                return manifest
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"No version >= {min_version} was published within {timeout}s")
            await asyncio.sleep(self.poll_interval)

    async def _setup(self, manifest: SnapshotManifest) -> None:
        """Plan the reads for this membership epoch, once per publisher set."""
        sources = tuple((shard.rank, bytes(shard.connect_info)) for shard in manifest.shards)
        if sources == self._sources:
            return
        self.close()
        try:
            layouts = []
            for shard in manifest.shards:
                layout = await self.registry.get_layout(f"shard:{shard.rank}")
                if layout is None:
                    raise LeaseError(f"Publisher {shard.rank} has not announced its layout")
                layouts.append(layout)
            skips = assign_duplicates(layouts, self.reader)
            cursor, segments = 0, []
            for shard, layout, skip in zip(manifest.shards, layouts, skips, strict=True):
                plan = build_read_plan(layout, shard.rank, self.boxes, local_start=cursor, skip=skip)
                self.plans.append(plan)
                segments.extend(plan.segments)
                cursor = max([cursor] + [segment.start + segment.nbytes for segment in plan.segments])
            self.buffer = self._alloc(max(cursor, 1))
            self.engine = self._new_engine()
            self.memory = self.engine.register(self.buffer)
            self.peers = [self.engine.add_peer(shard.connect_info) for shard in manifest.shards]
            self.segments, self._sources = segments, sources
        except BaseException:
            self.close()
            raise
        logger.info(
            f"Reader {self.reader}: {cursor / 2**30:.2f} GiB from {len(manifest.shards)} publishers in "
            f"{self.descriptors} descriptors"
        )

    async def _renew(self, lease_id: str) -> None:
        while True:
            await asyncio.sleep(self.lease_ttl / 3)
            await self.registry.renew_lease(lease_id, self.lease_ttl)

    async def fetch(self, manifest: SnapshotManifest) -> PulledSnapshot:
        """Read this rank's boxes of `manifest` from every publisher, under one lease.

        Raises:
            LeaseError: the version was retired before the lease was taken; fetch a newer one.
            TornReadError: the lease lapsed during the read; the local copy must not be installed.
        """
        start = time.perf_counter()
        await self._setup(manifest)
        lease = await self.registry.acquire_lease(manifest.version, self.lease_ttl, self.replica_id)
        renewer = asyncio.create_task(self._renew(lease.lease_id))
        try:
            # Every read runs to its end even when one fails: none may still be writing into the
            # buffer when it is dropped below.
            outcomes = await asyncio.gather(
                *[
                    self.engine.read_ranges(self.memory, shard.region, plan.ranges)
                    for shard, plan in zip(manifest.shards, self.plans, strict=True)
                    if plan.ranges
                ],
                return_exceptions=True,
            )
            failure = next((outcome for outcome in outcomes if isinstance(outcome, BaseException)), None)
            valid = failure is None and await self.registry.is_lease_valid(lease.lease_id)
        finally:
            renewer.cancel()
            try:
                await renewer
            except (asyncio.CancelledError, LeaseError):
                pass
            await self.registry.release_lease(lease.lease_id)
        if failure is not None:
            # A failed or timed-out read leaves the buffer undefined and may have dropped the
            # peer; start the next fetch from a fresh registration and fresh connections.
            self.close()
            raise failure
        if not valid:
            raise TornReadError(f"The lease on version {manifest.version} did not survive the read")

        nbytes = sum(plan.nbytes for plan in self.plans)
        self.read_seconds = time.perf_counter() - start
        logger.info(
            f"Reader {self.reader} pulled version {manifest.version}: {nbytes / 2**30:.2f} GiB in "
            f"{self.read_seconds:.2f}s ({nbytes / max(self.read_seconds, 1e-9) / 2**30:.2f} GiB/s)"
        )
        return PulledSnapshot(version=manifest.version, buffer=self.buffer, segments=self.segments)

    def close(self) -> None:
        if self.engine is not None:
            if self.memory is not None:
                self.engine.unregister(self.memory)
            self.engine.close()
        self.engine, self.memory, self.buffer = None, None, None
        self.plans, self.segments, self.peers, self._sources = [], [], [], None
