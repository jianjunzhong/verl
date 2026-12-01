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
"""A directory of weight snapshots, not a store: kilobytes of metadata, never a weight byte.

Routing the snapshot itself through a Ray actor is the mistake ``TestD2HCheckpointEngine`` makes
and this design exists to fix. What is here instead, per version, is what a reader needs to issue
its own one-sided reads::

    publish_shard(m) for all M  ->  READY  -- retire --> RETIRED -- try_reclaim, no lease --> gone

One fence, because a one-sided read is invisible to the publisher: a **lease** on the version,
held across the read and re-checked after it. A failed re-check is a ``TornReadError`` and a retry
against the newest version; a dead reader's lease expires on this actor's monotonic clock, and
``revoke_leases`` drops it immediately when the replica is known to be gone.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import ray

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = [
    "Lease",
    "LeaseError",
    "RaySnapshotRegistry",
    "ShardManifest",
    "SnapshotManifest",
    "VersionState",
    "WeightSnapshotRegistry",
]


class VersionState(str, Enum):
    READY = "ready"
    """Readable; new leases may be acquired."""
    RETIRED = "retired"
    """No new leases; the slot is reclaimed once every lease on it ends."""


@dataclass
class ShardManifest:
    """One publisher's slot holding one version: the rank-level shard of a snapshot."""

    rank: int
    connect_info: bytes
    """What a reader passes to ``P2PEngine.add_peer`` to reach this publisher."""
    region: Any
    """The publisher's :class:`~verl.plugin.platform.p2p.RemoteRegion` for this slot."""
    total_bytes: int


@dataclass
class SnapshotManifest:
    """A version of the weights, spread over one slot of each publisher.

    The slab layouts are not here: they do not change between versions, so publishers put them in
    the registry once (``put_layout``) and readers fetch them directly.
    """

    version: int
    shards: list[ShardManifest]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Lease:
    lease_id: str
    version: int
    expires_at: float
    """Expiry on the registry's monotonic clock."""
    replica_id: Optional[str] = None


class LeaseError(RuntimeError):
    """A lease could not be acquired or renewed; the version is gone or was never READY."""


class WeightSnapshotRegistry:
    """The registry itself. Runs as a Ray actor; see :class:`RaySnapshotRegistry` for the client.

    Args:
        clock: monotonic clock used for lease expiry; injectable for tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._manifests: dict[int, SnapshotManifest] = {}
        self._states: dict[int, VersionState] = {}
        self._leases: dict[str, Lease] = {}
        self._partial: dict[int, dict[int, ShardManifest]] = {}
        self._layouts: dict[str, Any] = {}

    # -- publishing --------------------------------------------------------------------------

    async def publish_shard(self, shard: ShardManifest, version: int, num_shards: int) -> bool:
        """Add one publisher's slot of `version`. The version is READY once all M have arrived."""
        if self._states and version <= max(self._states):
            raise ValueError(f"Version {version} is not newer than {max(self._states)}")
        shards = self._partial.setdefault(version, {})
        shards[shard.rank] = shard
        if len(shards) < num_shards:
            return False
        del self._partial[version]
        # Defense against fault/chaos scenarios where an earlier version was only partially
        # published before a later version became READY; never reached in lockstep trainer runs.
        for orphan in [v for v in self._partial if v < version]:
            del self._partial[orphan]
        self._manifests[version] = SnapshotManifest(version=version, shards=[shards[r] for r in sorted(shards)])
        # Only now is there something newer to read, so only now do the older versions stop taking
        # leases; retiring them as each publisher finished would leave a gap with nothing READY.
        for older, state in list(self._states.items()):
            if state == VersionState.READY:
                self._states[older] = VersionState.RETIRED
        self._states[version] = VersionState.READY
        return True

    async def put_layout(self, key: str, layout: Any) -> None:
        """Store one publisher's slab layout."""
        self._layouts[key] = layout

    async def get_layout(self, key: str) -> Any:
        return self._layouts.get(key)

    # -- reading -----------------------------------------------------------------------------

    async def latest_ready(self) -> Optional[SnapshotManifest]:
        ready = [v for v, state in self._states.items() if state == VersionState.READY]
        return self._manifests[max(ready)] if ready else None

    async def get_manifest(self, version: int) -> Optional[SnapshotManifest]:
        return self._manifests.get(version)

    async def acquire_lease(self, version: int, ttl: float, replica_id: Optional[str] = None) -> Lease:
        if self._states.get(version) != VersionState.READY:
            raise LeaseError(f"Version {version} is not READY: {self._states.get(version)}")
        lease = Lease(uuid.uuid4().hex, version, self._clock() + ttl, replica_id)
        self._leases[lease.lease_id] = lease
        return lease

    async def renew_lease(self, lease_id: str, ttl: float) -> Lease:
        # Renewal is allowed on a RETIRED version: the reader may be mid-read when the publisher
        # retires it, and the publisher has to wait for that read either way.
        self._expire_leases()
        if lease_id not in self._leases:
            raise LeaseError(f"Lease {lease_id} expired or unknown")
        lease = self._leases[lease_id]
        lease.expires_at = self._clock() + ttl
        return lease

    async def release_lease(self, lease_id: str) -> None:
        self._leases.pop(lease_id, None)

    async def is_lease_valid(self, lease_id: str) -> bool:
        """Whether the read this lease covered can be trusted: checked after the read."""
        self._expire_leases()
        return lease_id in self._leases

    async def revoke_leases(self, replica_id: str) -> int:
        """Drop every lease held by a replica that is known to be gone."""
        return self._drop_leases(lambda lease: lease.replica_id == replica_id)

    # -- reclaiming --------------------------------------------------------------------------

    async def retire(self, version: int) -> None:
        """Stop handing out leases on a version so its slot can be reused."""
        # Retiring a version that is already gone is a no-op: with several publishers per
        # version, whichever rank reclaims it first removes it while the others still retire it.
        if version in self._states:
            self._states[version] = VersionState.RETIRED

    async def try_reclaim(self, version: int) -> bool:
        """Forget a RETIRED version if no live lease remains; True means the slot is free."""
        if version not in self._states:
            return True
        if self._states[version] != VersionState.RETIRED:
            return False
        self._expire_leases()
        if any(lease.version == version for lease in self._leases.values()):
            return False
        del self._states[version]
        del self._manifests[version]
        return True

    async def versions(self) -> dict[int, str]:
        """``{version: state}``, for tests and for a metric."""
        return {version: state.value for version, state in self._states.items()}

    def _expire_leases(self) -> None:
        now = self._clock()
        self._drop_leases(lambda lease: lease.expires_at <= now)

    def _drop_leases(self, doomed: Callable[[Lease], bool]) -> int:
        before = len(self._leases)
        self._leases = {lease_id: lease for lease_id, lease in self._leases.items() if not doomed(lease)}
        return before - len(self._leases)


class RaySnapshotRegistry:
    """Client of a :class:`WeightSnapshotRegistry` running as a named Ray actor.

    Every process that names the same actor shares one registry, so the trainer and the rollout
    replicas only have to agree on a name. Inference workers are not always Ray actors (vLLM runs
    them as plain subprocesses), so the address and namespace can be passed explicitly.

    The method names and signatures are #8526's ``WeightRegistry``, so ``decoupled_async`` can
    adopt this registry as a configuration change rather than a port.

    The actor is **not detached**: trainer rank 0 (``is_master=True``) creates and holds it in
    ``prepare()``, before any rollout worker connects. A departing or dead rollout replica never
    takes the registry down with it, and if the training job crashes (OOM / SIGKILL) before
    ``close()`` runs, Ray reclaims the actor automatically with no zombie left on the cluster.
    """

    def __init__(
        self,
        name: str = "verl_weight_snapshot_registry",
        namespace: Optional[str] = None,
        address: Optional[str] = None,
        create: bool = True,
        connect_timeout: float = 5.0,
    ):
        if address is not None and not ray.is_initialized():
            ray.init(address=address, namespace=namespace, ignore_reinit_error=True)
        if create:
            self._actor = (
                ray.remote(WeightSnapshotRegistry)
                .options(name=name, namespace=namespace, get_if_exists=True, num_cpus=0)
                .remote()
            )
        else:
            self._actor = self._lookup_actor(name, namespace=namespace, timeout=connect_timeout)

    @staticmethod
    def _lookup_actor(name: str, namespace: Optional[str], timeout: float):
        """Attach to an existing registry without ever creating one on a non-owner process."""
        deadline = time.monotonic() + max(timeout, 0.0)
        while True:
            try:
                return ray.get_actor(name, namespace=namespace)
            except ValueError as e:
                if time.monotonic() >= deadline:
                    raise ValueError(
                        f"Weight snapshot registry actor {name!r} (namespace={namespace!r}) not found; "
                        "trainer rank 0 (is_master=True) must create it in prepare() before non-owners connect."
                    ) from e
                time.sleep(0.05)

    def shutdown(self) -> None:
        """Kill the shared actor, idempotently: called by the owner on teardown."""
        try:
            ray.kill(self._actor)
        except Exception as e:  # already gone, or this process never reached the cluster
            logger.debug(f"The weight snapshot registry was already gone: {e}")

    def __getattr__(self, method: str):
        """Every registry call is the actor's, awaited. Keeps the two in step by construction."""
        if method.startswith("_") or not hasattr(WeightSnapshotRegistry, method):
            raise AttributeError(method)
        remote = getattr(self._actor, method)

        async def call(*args, **kwargs):
            return await remote.remote(*args, **kwargs)

        return call
