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
"""Chaos and elasticity: publishers and readers are processes here, and they get killed.

The loopback backend serves one process's registered memory to another over a socket, so a
``ray.kill`` has the effect it would have over a fabric: an address nobody answers at, a lease
nobody will release, a version that never completes. What is checked is the fault model of
RFC 3.7 -- the trainer is not in the data path, so a dead reader costs the trainer at most the
lease TTL, a dead publisher costs it a version rather than the snapshot, and a reader that has
never been heard of can join at any width.
"""

import asyncio
import socket
import time

import pytest
import ray
import torch

from verl.checkpoint_engine.sharded_pull import (
    RaySnapshotRegistry,
    SnapshotPublisher,
    SnapshotPuller,
    WeightSnapshotRegistry,
)
from verl.checkpoint_engine.sharded_pull.layout import is_column_major
from verl.workers.engine.hf_shard import HFShardMeta

REGISTRY = "test_sharded_pull_chaos_registry"
H = 64
SHAPES = {
    "model.embed_tokens.weight": (128, H),
    "model.layers.0.self_attn.q_proj.weight": (64, H),
    "model.layers.0.self_attn.o_proj.weight": (H, 64),
    "model.layers.0.mlp.down_proj.weight": (H, 128),
    "lm_head.weight": (128, H),
}


def _model(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=generator).to(torch.bfloat16) for name, shape in SHAPES.items()}


def _shards(weights, rank: int, world: int):
    """An even dim-0 cut of every tensor, as FSDP holds them."""
    for name, tensor in weights.items():
        step = tensor.shape[0] // world
        local = tensor[rank * step : (rank + 1) * step]
        offset = (rank * step,) + (0,) * (tensor.dim() - 1)
        yield name, local, HFShardMeta(name, tuple(tensor.shape), tensor.dtype, offset, tuple(local.shape))


def _boxes(rank: int, width: int) -> dict:
    """vLLM TP of `width`: dim 0 of a column-parallel tensor, dim 1 of a row-parallel one."""
    boxes = {}
    for name, shape in SHAPES.items():
        dim = 1 if is_column_major(name, shape) else 0
        offset, size = [0, 0], list(shape)
        size[dim] = shape[dim] // width
        offset[dim] = rank * size[dim]
        boxes[name] = (tuple(offset), tuple(size))
    return boxes


def _mismatched(pulled, boxes, seed: int) -> int:
    weights = _model(seed)
    wrong = 0
    for name, tensor in pulled.assemble(boxes):
        want = weights[name]
        if boxes is not None:
            (o0, o1), (s0, s1) = boxes[name]
            want = want[o0 : o0 + s0, o1 : o1 + s1]
        wrong += int((tensor != want).sum())
    return wrong


@ray.remote(num_cpus=0, num_gpus=0)
class _Trainer:
    """One trainer rank: publishes its own dim-0 band, and can be killed between steps."""

    def __init__(self, rank: int, world: int, **kwargs):
        self.rank, self.world = rank, world
        self.publisher = SnapshotPublisher(
            RaySnapshotRegistry(name=REGISTRY),
            rank=rank,
            world_size=world,
            p2p_backend="loopback",
            rollout_dtype=None,
            **kwargs,
        )

    async def publish(self, version: int, seed: int = 0) -> dict:
        await self.publisher.publish(_shards(_model(seed), self.rank, self.world), version)
        return {
            "layout": self.publisher.layout,
            "slab_bytes": self.publisher.layout.total_bytes,
        }

    def alive(self) -> bool:
        return True


@ray.remote(num_cpus=0, num_gpus=0)
class _Reader:
    """One rollout rank. ``stall_in_read`` leaves it holding a lease, as a reader that dies
    mid-read does: the read itself has happened, and nothing will ever release the lease."""

    def __init__(self, reader: int, width: int, **kwargs):
        self.reader, self.width = reader, width
        self.boxes = _boxes(reader, width) if width else None
        self.puller = SnapshotPuller(
            RaySnapshotRegistry(name=REGISTRY),
            reader=reader,
            boxes=self.boxes,
            p2p_backend="loopback",
            replica_id=f"replica-{reader}",
            **kwargs,
        )
        self.reading = asyncio.Event()

    async def pull(self, version: int, seed: int = 0) -> int:
        manifest = await self.puller.wait_for_version(version, timeout=60)
        pulled = await self.puller.fetch(manifest)
        assert pulled.version >= version
        return _mismatched(pulled, self.boxes, seed)

    async def peers(self) -> list:
        return list(self.puller.peers)

    async def stall_in_read(self, version: int) -> None:
        manifest = await self.puller.wait_for_version(version, timeout=60)
        await self.puller._setup(manifest)
        read = self.puller.engine.read_ranges

        async def never_finish(*args):
            await read(*args)
            self.reading.set()
            await asyncio.Event().wait()

        self.puller.engine.read_ranges = never_finish
        await self.puller.fetch(manifest)

    async def in_read(self) -> str:
        await self.reading.wait()
        return self.puller.replica_id


@pytest.fixture
def cluster():
    ray.init(namespace=REGISTRY, ignore_reinit_error=True, include_dashboard=False)
    registry = RaySnapshotRegistry(name=REGISTRY)
    yield
    registry.shutdown()
    ray.shutdown()


def _registry():
    """The registry as the rollout manager sees it: a handle to the same actor."""
    return ray.get_actor(REGISTRY, namespace=REGISTRY)


def _versions() -> dict:
    return ray.get(_registry().versions.remote())


def _wait_until_unreachable(peer: str, timeout: float = 30.0) -> float:
    """Ray reports an actor dead about a second before the kernel closes its listening socket."""
    host, port = peer.split(":")[0], int(peer.split(":")[1])
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        try:
            socket.create_connection((host, port), timeout=1).close()
        except OSError:
            return time.monotonic() - started
        time.sleep(0.1)
    raise AssertionError(f"{peer} still accepts connections {timeout}s after its process was killed")


def test_a_reader_killed_mid_read_costs_the_trainer_one_lease_ttl(cluster):
    """Case 5 of RFC 3.7: a dead reader is the one failure that reaches the trainer, and only
    once every slot is pinned. The TTL is the bound, because the renewer died with the reader."""
    ttl = 3.0
    trainer = _Trainer.remote(0, 1, num_slots=2, reclaim_timeout=60)
    reader = _Reader.remote(0, 2, lease_ttl=ttl)
    try:
        ray.get(trainer.publish.remote(1))
        stalled = reader.stall_in_read.remote(1)
        ray.get(reader.in_read.remote())
        # The second slot is free, so the step after the one being read costs nothing.
        started = time.monotonic()
        ray.get(trainer.publish.remote(2, 1))
        assert time.monotonic() - started < ttl

        ray.kill(reader)
        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(stalled)
        # Version 3 needs version 1's slot back, and only the TTL can free it.
        started = time.monotonic()
        ray.get(trainer.publish.remote(3, 2))
        waited = time.monotonic() - started
        assert ttl / 2 < waited < ttl + 20, waited
        assert _versions() == {2: "retired", 3: "ready"}
    finally:
        ray.kill(trainer)


def test_revoking_a_dead_replicas_lease_frees_its_slot_at_once(cluster):
    """The immediate half of the same bound: once the replica is known to be gone, its leases
    are dropped without waiting for the clock."""
    trainer = _Trainer.remote(0, 1, num_slots=2, reclaim_timeout=60)
    reader = _Reader.remote(0, 2, lease_ttl=600)
    try:
        ray.get(trainer.publish.remote(1))
        stalled = reader.stall_in_read.remote(1)
        replica_id = ray.get(reader.in_read.remote())
        ray.get(trainer.publish.remote(2, 1))
        ray.kill(reader)
        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(stalled)

        third = trainer.publish.remote(3, 2)
        ready, _ = ray.wait([third], timeout=3)
        assert not ready, "version 3 took the slot a dead reader still holds a lease on"
        assert ray.get(_registry().revoke_leases.remote(replica_id)) == 1
        ray.get(third, timeout=60)
        assert _versions() == {2: "retired", 3: "ready"}
    finally:
        ray.kill(trainer)


def test_a_publisher_killed_mid_publish_loses_its_version_and_not_the_snapshot(cluster):
    """Registry atomicity & connect_info reconnect: an incomplete version is never READY, reading
    a dead publisher's address fails loudly, and when a replacement rank publishes a newer version
    at a new endpoint, readers follow the new connect_info and the orphaned partial version is
    dropped."""
    trainers = [_Trainer.remote(rank, 2) for rank in range(2)]
    reader = _Reader.remote(0, 2)
    try:
        first = ray.get([t.publish.remote(1) for t in trainers])
        assert ray.get(reader.pull.remote(1)) == 0
        before = ray.get(reader.peers.remote())

        # Rank 1 dies after rank 0 has published its half of version 2.
        ray.get(trainers[0].publish.remote(2, 1))
        ray.kill(trainers[1])
        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(trainers[1].alive.remote())
        _wait_until_unreachable(before[1])
        assert _versions() == {1: "ready"}, "half a version must not become readable"
        # Version 1 is still the newest READY one, but half of it now lives in a dead process:
        # reading it fails loudly instead of returning whatever that address holds.
        with pytest.raises(ray.exceptions.RayTaskError):
            ray.get(reader.pull.remote(1))

        # A fresh rank 1 binds a new port (new connect_info) and publishes version 3.
        trainers[1] = _Trainer.remote(1, 2)
        info = ray.get([t.publish.remote(3, 2) for t in trainers])
        # The slab is a property of the rank's own shards, so the replacement rebuilt the same one.
        assert [i["layout"] for i in info] == [f["layout"] for f in first]

        assert ray.get(reader.pull.remote(3, 2)) == 0
        after = ray.get(reader.peers.remote())
        assert after[0] == before[0] and after[1] != before[1], (before, after)
        assert _versions() == {3: "ready"}
        assert ray.get(_registry().get_manifest.remote(2)) is None
    finally:
        for trainer in trainers:
            ray.kill(trainer)


def test_a_replica_joins_mid_training_at_a_width_the_trainer_never_saw(cluster):
    """Case 2 of RFC 3.7: under the canonical layout a joiner announces nothing. The trainer's
    slab is the same bytes in the same order, and the joiner reads boxes of a TP width -- or no
    boxes at all -- that nobody packed for."""
    trainers = [_Trainer.remote(rank, 2) for rank in range(2)]
    readers = [_Reader.remote(rank, 2) for rank in range(2)]
    joiners = []
    try:
        first = ray.get([t.publish.remote(1) for t in trainers])
        assert ray.get([r.pull.remote(1) for r in readers]) == [0, 0]

        # Four TP4 ranks and one reader that wants whole tensors, none of them ever announced.
        joiners = [_Reader.remote(rank, 4) for rank in range(4)] + [_Reader.remote(0, 0)]
        assert ray.get([j.pull.remote(1) for j in joiners]) == [0] * len(joiners)

        # Nothing about the trainer changed: same layout, same slab.
        second = ray.get([t.publish.remote(2, 1) for t in trainers])
        assert second == first
        assert ray.get([r.pull.remote(2, 1) for r in [*readers, *joiners]]) == [0] * 7
    finally:
        for actor in [*trainers, *readers, *joiners]:
            ray.kill(actor)


def test_a_reader_cannot_be_overtaken_while_it_holds_the_slot():
    """The same back-pressure without Ray: a live reader's lease is renewed, so the slot it is
    reading is never handed to a newer version, and the trainer is told so rather than blocked
    forever."""

    async def run():
        registry = WeightSnapshotRegistry()
        publisher = SnapshotPublisher(
            registry, rank=0, world_size=1, p2p_backend="loopback", rollout_dtype=None, reclaim_timeout=0.5
        )
        puller = SnapshotPuller(registry, boxes=_boxes(0, 2), p2p_backend="loopback", lease_ttl=600)
        try:
            await publisher.publish(_shards(_model(0), 0, 1), 1)
            pulled = await puller.fetch(await puller.wait_for_version(1, timeout=10))
            assert _mismatched(pulled, puller.boxes, 0) == 0
            lease = await registry.acquire_lease(1, ttl=600, replica_id="slow")
            await publisher.publish(_shards(_model(1), 0, 1), 2)
            with pytest.raises(TimeoutError):
                await publisher.publish(_shards(_model(2), 0, 1), 3)
            await registry.revoke_leases("slow")
            assert lease.lease_id
            await publisher.publish(_shards(_model(2), 0, 1), 3)
            assert await registry.versions() == {2: "retired", 3: "ready"}
        finally:
            publisher.close()
            puller.close()

    asyncio.run(run())
