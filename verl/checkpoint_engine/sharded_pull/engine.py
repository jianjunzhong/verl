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
"""``sharded_pull``: every trainer rank publishes its own shard; inference workers pull what they need.

Trainer side, per step: each rank D2H-copies its local HF-coordinate boxes into a registered host
slab, in an order that does not depend on rollout, and announces the slab. That is the whole of
the trainer's blocking cost -- no gather, no broadcast, no wait on any reader.

Rollout side: this engine only emits a few-hundred-byte pull descriptor (:meth:`pull_descriptor` /
:meth:`receive_weights`) with ``wire_format = "pull_descriptor"``. Each inference worker uses
:class:`~.receiver.PullReceiver` to take a lease on the newest version, pull only its own boxes
via one-sided RDMA, and install them directly into its live parameters.

There is no topology and nothing per step to set up: readers discover publisher layouts and
endpoints through the registry, which is what lets a replica join with a TP width the trainer has
never seen.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, AsyncGenerator, Optional

import torch

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry

from .layout import MODES
from .publisher import SnapshotPublisher
from .registry import RaySnapshotRegistry

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["ShardedPullCheckpointEngine"]


def _dtype(value) -> Optional[torch.dtype]:
    return getattr(torch, value) if isinstance(value, str) else value


@CheckpointEngineRegistry.register("sharded_pull")
class ShardedPullCheckpointEngine(CheckpointEngine):
    """Sharded publish, one-sided pull.

    Args:
        bucket_size: unused; every read is one batched transfer per publisher, split only at
            ``VERL_P2P_MAX_READ_BYTES``. Accepted because the worker passes it to every engine.
        is_master: True on trainer rank 0, which creates and holds the non-detached snapshot
            registry actor in :meth:`prepare` and shuts it down in :meth:`close`.
        device: where publisher slabs and reader mirrors live. ``"cpu"`` (pinned host) is the
            default and the right answer without GPUDirect RDMA; a device string reads straight
            into device memory.
        p2p_backend: P2P backend name (``nixl``, ``hixl``, ``loopback``, a vendor's), or
            ``"auto"`` for the platform's own.
        p2p_options: backend options, e.g. ``{"num_threads": 4}``.
        num_slots: versions each publisher holds at once.
        rollout_dtype: fp32 tensors are cast to this on publish. None (the default) publishes what
            the shard source yields: the sources already hand over weights in bf16, and the fp32
            scales a rollout quantizer produces must reach rollout as fp32.
        slab_mode: ``canonical`` (default) or ``raw``; see :mod:`.layout`.
        lease_ttl: reader lease in seconds; renewed during a read, so it bounds how long a dead
            reader can pin a slot rather than how long a read may take.
        registry_name: Ray actor name prefix of the snapshot registry shared by trainer and
            rollout; scoped by the Ray job id so concurrent jobs in a fixed namespace never share
            one.
        wait_timeout: seconds a reader waits for the requested version to be published.
        reclaim_timeout: seconds a publisher waits for the leases on the slot it is overwriting.
        box_source: force the in-worker box source (``plan_loads``, ``rank_local_bake``); None
            picks the best one per replica.
        engine_factory: override of P2P engine construction, for tests.
    """

    support_publish_weights = True
    send_weights_takes_engine = True
    persistent_process_group = True
    needs_rollout_layout = False
    wire_format = "pull_descriptor"

    def __init__(
        self,
        bucket_size: int = 0,
        is_master: bool = False,
        device: str = "cpu",
        p2p_backend: str = "auto",
        p2p_options: Optional[dict] = None,
        num_slots: int = 2,
        rollout_dtype: torch.dtype | str | None = None,
        slab_mode: str = "canonical",
        lease_ttl: float = 60.0,
        registry_name: str = "verl_weight_snapshot_registry",
        wait_timeout: float = 600.0,
        reclaim_timeout: float = 600.0,
        box_source: Optional[str] = None,
        engine_factory=None,
    ):
        if slab_mode not in MODES:
            raise ValueError(f"sharded_pull slab_mode must be one of {MODES}, not {slab_mode!r}")
        self.bucket_size = bucket_size
        self.is_master = is_master
        self.device = device
        self.p2p_backend = p2p_backend
        self.p2p_options = dict(p2p_options or {})
        self.num_slots = num_slots
        self.rollout_dtype = _dtype(rollout_dtype)
        self.slab_mode = slab_mode
        self.lease_ttl = lease_ttl
        self.registry_name = registry_name
        self.wait_timeout = wait_timeout
        self.reclaim_timeout = reclaim_timeout
        self.box_source = box_source
        self.engine_factory = engine_factory

        self._registry = None
        self.publisher: Optional[SnapshotPublisher] = None
        self._source = None
        self._publishing = False
        self._replica_id = uuid.uuid4().hex
        self.last_version = -1

    def _registry_actor_name(self) -> str:
        """Resolve the job-scoped Ray actor name from ``self.registry_name`` (a prefix).

        Never pass an already-resolved actor name (such as ``pull_descriptor()["registry_name"]``)
        back into ``ShardedPullCheckpointEngine(registry_name=...)`` or it would be suffixed twice.
        The non-Ray fallback only serves unit tests that run without an initialized Ray cluster.
        """
        import ray

        if not ray.is_initialized():
            return self.registry_name
        return f"{self.registry_name}_{ray.get_runtime_context().get_job_id()}"

    @property
    def registry(self):
        if self._registry is None:
            # Only trainer rank 0 (is_master=True) may create the non-detached actor; non-owners
            # strictly attach via ray.get_actor so a rollout process can never silently take
            # ownership of the shared registry.
            self._registry = RaySnapshotRegistry(name=self._registry_actor_name(), create=self.is_master)
        return self._registry

    # -- generic CE hooks; nothing to do per step -----------------------------------------------

    def prepare(self) -> dict:
        # Trainer rank 0 creates and holds the non-detached registry before rollout connects.
        if self.is_master and self._registry is None:
            import ray

            if ray.is_initialized():
                _ = self.registry
        return {}

    @classmethod
    def build_topology(cls, trainer_world_size: int, rollout_world_size: int, metadata: list[dict]):
        return {}, {}

    def init_process_group(self, **kwargs):
        pass

    def finalize(self):
        pass

    def close(self):
        if self.publisher is not None:
            self.publisher.close()
        # Only trainer rank 0 (is_master=True, the actor's owner) shuts the shared registry down:
        # a reader closing on replica scale-down or a non-master publisher must never kill it.
        shutdown = getattr(self._registry, "shutdown", None)
        if shutdown is not None and self.is_master:
            shutdown()
        self.publisher, self._source = None, None
        self._registry = None

    # -- trainer ---------------------------------------------------------------------------------

    def _new_publisher(self, source) -> Optional[SnapshotPublisher]:
        """One publisher per shipping rank, indexed among the shipping ranks only."""
        import torch.distributed as dist

        ships = source.sender_index is not None
        distributed = dist.is_available() and dist.is_initialized()
        flags = [ships]
        if distributed:
            flags = [None] * dist.get_world_size()
            dist.all_gather_object(flags, ships)
        senders = [rank for rank, flag in enumerate(flags) if flag]
        if not senders:
            # every rank sees the same flags, so all of them raise; publishing nothing would leave
            # rollout waiting out wait_timeout for a version that never comes
            raise RuntimeError(
                f"sharded_pull: no trainer rank ships anything, {type(source).__name__}.sender_index is None everywhere"
            )
        if not ships:
            return None
        return SnapshotPublisher(
            self.registry,
            rank=senders.index(dist.get_rank() if distributed else 0),
            world_size=len(senders),
            device=self.device,
            p2p_backend=self.p2p_backend,
            num_slots=self.num_slots,
            rollout_dtype=self.rollout_dtype,
            slab_mode=self.slab_mode,
            reclaim_timeout=self.reclaim_timeout,
            engine_factory=self.engine_factory,
            **self.p2p_options,
        )

    @torch.no_grad()
    async def send_weights(self, engine, global_steps: int | None = None) -> dict[str, Any]:
        """Publish this rank's shard as version `global_steps`. Called on every trainer rank.

        `engine` is the training engine; its HF shard source yields this rank's own boxes. Ranks
        that ship nothing (an HSDP replica, a non-first CP rank) still drain the source, since a
        gather fallback for an unevenly sharded tensor is collective.
        """
        version = global_steps if global_steps is not None else self.last_version + 1
        # Always query the engine: engines cache the source itself, while MegatronEngine uses this
        # hook to reload offloaded parameters back to GPU before each sync.
        source = engine.get_hf_shard_source()
        if self._source is None:
            self.publisher = self._new_publisher(source)
            self._source, self._publishing = source, self.publisher is not None
        else:
            self._source = source
        local_shards = source.iter_shards()
        if not self._publishing or version <= self.last_version:
            for _ in local_shards:
                pass
            return {}
        await self.publisher.publish(local_shards, version=version)
        self.last_version = version
        nbytes = self.publisher.layout.total_bytes
        return {
            "sharded_pull/pack_s": self.publisher.pack_seconds,
            "sharded_pull/slab_gib": nbytes / 2**30,
        }

    # -- rollout (control-plane descriptor only) -------------------------------------------------

    def pull_descriptor(self, global_steps: int | None = None) -> dict:
        """Everything an inference worker needs to pull for itself: a few hundred bytes.

        Inference workers may run as plain subprocesses rather than Ray actors, so the registry's
        cluster address and namespace travel too; without them a worker would start a Ray instance
        of its own and find an empty registry.
        """
        import ray

        context = ray.get_runtime_context() if ray.is_initialized() else None
        return {
            "version": global_steps if global_steps is not None else self.last_version + 1,
            # Resolved job-scoped Ray actor name (already suffixed with job_id; pass directly to
            # RaySnapshotRegistry(create=False), never back to ShardedPullCheckpointEngine).
            "registry_name": self._registry_actor_name(),
            "registry_namespace": None if context is None else context.namespace,
            "ray_address": None if context is None else context.gcs_address,
            "device": self.device,
            "p2p_backend": self.p2p_backend,
            "p2p_options": self.p2p_options,
            "lease_ttl": self.lease_ttl,
            "wait_timeout": self.wait_timeout,
            "replica_id": self._replica_id,
            "box_source": self.box_source,
        }

    @torch.no_grad()
    async def receive_weights(self, global_steps: int | None = None) -> AsyncGenerator[tuple[str, dict], None]:
        """Yield the pull descriptor for the newest version at least `global_steps`."""
        min_version = global_steps if global_steps is not None else self.last_version + 1
        self.last_version = min_version
        yield "pull_descriptor", self.pull_descriptor(min_version)
