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
"""sharded_pull end to end on CPU: M publishers, N readers, the loopback P2P backend, one registry."""

import asyncio

import pytest
import torch

from verl.checkpoint_engine import CheckpointEngineRegistry
from verl.checkpoint_engine.sharded_pull import (
    ShardedPullCheckpointEngine,
    SnapshotPublisher,
    SnapshotPuller,
    TornReadError,
    WeightSnapshotRegistry,
)
from verl.checkpoint_engine.sharded_pull.layout import (
    DEFAULT_ALIGN,
    Segment,
    SlabLayout,
    assign_duplicates,
    build_read_plan,
    build_slab_layout,
    is_column_major,
)
from verl.checkpoint_engine.sharded_pull.registry import LeaseError, ShardManifest
from verl.plugin.platform.p2p.loopback import LoopbackEngine
from verl.workers.engine.hf_shard import HFShardMeta

H = 48
SHAPES = {
    "model.embed_tokens.weight": (96, H),
    "model.layers.0.input_layernorm.weight": (H,),
    "model.layers.0.self_attn.q_proj.weight": (96, H),
    "model.layers.0.self_attn.o_proj.weight": (H, 96),
    "model.layers.0.mlp.down_proj.weight": (H, 144),
    "model.norm.weight": (50,),
    "lm_head.weight": (96, H),
}
"""``model.norm.weight`` does not split evenly over 4 or 3, so every trainer holds it whole."""


def _model(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=g).to(torch.bfloat16) for name, shape in SHAPES.items()}


def _trainer_shards(weights, rank, world):
    """FSDP-style: an even dim-0 cut, or the whole tensor when it does not split evenly."""
    out = []
    for name, tensor in weights.items():
        rows = tensor.shape[0]
        if rows % world:
            offset, local = (0,) * tensor.dim(), tensor
        else:
            step = rows // world
            offset = (rank * step,) + (0,) * (tensor.dim() - 1)
            local = tensor[rank * step : (rank + 1) * step]
        meta = HFShardMeta(name, tuple(tensor.shape), tensor.dtype, offset, tuple(local.shape))
        out.append((name, local, meta))
    return out


def _rollout_boxes(rank, world):
    """vLLM-style TP: column-parallel cut on dim 0, row-parallel cut on dim 1, the rest whole."""
    boxes = {}
    for name, shape in SHAPES.items():
        if len(shape) == 1:
            continue
        dim = 1 if is_column_major(name, shape) else 0
        step = shape[dim] // world
        offset = [0, 0]
        offset[dim] = rank * step
        size = list(shape)
        size[dim] = step
        boxes[name] = (tuple(offset), tuple(size))
    return boxes


def _expected(weights, boxes, name):
    tensor = weights[name]
    if name not in boxes:
        return tensor
    (o0, o1), (s0, s1) = boxes[name]
    return tensor[o0 : o0 + s0, o1 : o1 + s1]


def _slices(offset, origin, shape):
    return tuple(slice(o - w, o - w + s) for o, w, s in zip(offset, origin, shape, strict=True))


def _loopback(role, **_):
    return LoopbackEngine(role=role)


def _metas(shards):
    return [meta for _n, _t, meta in shards]


# -- layout ------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["canonical", "raw"])
@pytest.mark.parametrize("m,n", [(2, 4), (4, 2), (4, 4), (3, 2)])
def test_plans_reassemble_bit_exact(mode, m, n):
    weights = _model()
    reader_boxes = [_rollout_boxes(r, n) for r in range(n)]
    layouts, slabs = [], []
    for rank in range(m):
        shards = _trainer_shards(weights, rank, m)
        layout = build_slab_layout(_metas(shards), mode=mode)
        slab = torch.zeros(layout.total_bytes, dtype=torch.uint8)
        local = {meta.name: (tensor, meta) for _n, tensor, meta in shards}
        for segment in layout.segments:
            tensor, meta = local[segment.name]
            part = tensor[_slices(segment.offset, meta.offset, segment.shape)]
            segment.view(slab).copy_(part.t() if segment.transposed else part)
        layouts.append(layout)
        slabs.append(slab)

    for reader in range(n):
        boxes = reader_boxes[reader]
        skips = assign_duplicates(layouts, reader)
        cursor, segments = 0, []
        received = torch.zeros(1 << 20, dtype=torch.uint8)
        for rank, (layout, slab) in enumerate(zip(layouts, slabs, strict=True)):
            plan = build_read_plan(layout, rank, boxes, local_start=cursor, skip=skips[rank])
            for local, remote, nbytes in plan.ranges:
                received[local : local + nbytes] = slab[remote : remote + nbytes]
            segments.extend(plan.segments)
            cursor = max([cursor] + [s.start + s.nbytes for s in plan.segments])
        got = {}
        for segment in segments:
            got.setdefault(segment.name, []).append(segment)
        assert set(got) == set(SHAPES)
        for name, parts in got.items():
            want = _expected(weights, boxes, name)
            origin = boxes[name][0] if name in boxes else (0,) * want.dim()
            out = torch.full_like(want, float("nan"))
            for segment in parts:
                out[_slices(segment.offset, origin, segment.shape)] = segment.tensor(received)
            assert torch.equal(out, want), (mode, m, n, reader, name)


def _descriptors(mode, m=4, n=4):
    weights = _model()
    reader_boxes = [_rollout_boxes(r, n) for r in range(n)]
    layouts = [build_slab_layout(_metas(_trainer_shards(weights, r, m)), mode=mode) for r in range(m)]
    per_reader = []
    for reader in range(n):
        skips = assign_duplicates(layouts, reader)
        plans = [
            build_read_plan(layout, rank, reader_boxes[reader], skip=skips[rank]) for rank, layout in enumerate(layouts)
        ]
        per_reader.append(plans)
    return per_reader


def test_canonical_is_one_descriptor_per_intersection():
    for plans in _descriptors("canonical"):
        for plan in plans:
            # One range per tensor this publisher shares with this reader: the dim-1 cuts of
            # o_proj and down_proj included, because they were stored column-major.
            assert len(plan.ranges) == len({segment.name for segment in plan.segments})


def test_raw_pays_one_descriptor_per_row_of_a_dim1_cut():
    canonical = sum(len(p.ranges) for plans in _descriptors("canonical") for p in plans)
    raw = sum(len(p.ranges) for plans in _descriptors("raw") for p in plans)
    # o_proj and down_proj are H rows each, split over 4 publishers, read by 4 readers.
    assert raw - canonical == 4 * 4 * 2 * (H // 4 - 1)


def test_slab_layout_is_slotted_and_equal_by_value():
    """SlabLayout and Segment use slots so a schema mismatch fails on unpickle rather than
    silently attaching unknown fields."""
    metas = _metas(_trainer_shards(_model(), 0, 4))
    layout = build_slab_layout(metas)
    assert hasattr(Segment, "__slots__") and hasattr(SlabLayout, "__slots__")
    assert build_slab_layout(list(metas), mode="canonical") == layout
    assert build_slab_layout(metas, mode="raw") != layout
    assert build_slab_layout(metas[::-1]) != layout


def test_duplicates_are_read_once_and_spread_over_holders():
    layouts = [build_slab_layout(_metas(_trainer_shards(_model(), r, 4))) for r in range(4)]
    owners = []
    for reader in range(4):
        skips = assign_duplicates(layouts, reader)
        holders = [rank for rank in range(4) if "model.norm.weight" not in skips[rank]]
        assert len(holders) == 1
        owners.append(holders[0])
    assert sorted(owners) == [0, 1, 2, 3]


# -- registry ----------------------------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _shard(rank):
    return ShardManifest(rank=rank, connect_info=b"", region=None, total_bytes=0)


def test_version_is_ready_only_when_every_publisher_has_published():
    async def run():
        registry = WeightSnapshotRegistry()
        assert not await registry.publish_shard(_shard(0), 1, 2)
        assert await registry.latest_ready() is None
        assert await registry.publish_shard(_shard(1), 1, 2)
        assert (await registry.latest_ready()).version == 1
        # A newer version retires the older one only once it is complete.
        await registry.publish_shard(_shard(0), 2, 2)
        assert (await registry.versions())[1] == "ready"
        await registry.publish_shard(_shard(1), 2, 2)
        assert await registry.versions() == {1: "retired", 2: "ready"}
        with pytest.raises(ValueError):
            await registry.publish_shard(_shard(0), 2, 2)

    asyncio.run(run())


def test_lease_pins_a_retired_version_until_it_expires():
    async def run():
        clock = _Clock()
        registry = WeightSnapshotRegistry(clock=clock)
        await registry.publish_shard(_shard(0), 1, 1)
        lease = await registry.acquire_lease(1, ttl=10)
        await registry.retire(1)
        with pytest.raises(LeaseError):
            await registry.acquire_lease(1, ttl=10)
        assert not await registry.try_reclaim(1)
        await registry.renew_lease(lease.lease_id, ttl=10)
        clock.now = 9
        assert not await registry.try_reclaim(1)
        clock.now = 21
        assert not await registry.is_lease_valid(lease.lease_id)
        assert await registry.try_reclaim(1)
        assert await registry.versions() == {}

    asyncio.run(run())


def test_revoke_frees_a_dead_replicas_leases():
    async def run():
        registry = WeightSnapshotRegistry()
        await registry.publish_shard(_shard(0), 1, 1)
        await registry.acquire_lease(1, ttl=1e9, replica_id="dead")
        await registry.retire(1)
        assert not await registry.try_reclaim(1)
        assert await registry.revoke_leases("dead") == 1
        assert await registry.try_reclaim(1)

    asyncio.run(run())


def test_republishing_or_regressing_version_is_refused():
    async def run():
        registry = WeightSnapshotRegistry()
        await registry.publish_shard(_shard(0), 2, 1)
        with pytest.raises(ValueError, match="not newer"):
            await registry.publish_shard(_shard(0), 2, 1)
        await registry.retire(2)
        with pytest.raises(ValueError, match="not newer"):
            await registry.publish_shard(_shard(0), 2, 1)
        with pytest.raises(ValueError, match="not newer"):
            await registry.publish_shard(_shard(0), 1, 1)

    asyncio.run(run())


def test_ready_drops_older_partial_versions():
    async def run():
        registry = WeightSnapshotRegistry()
        await registry.publish_shard(_shard(0), 1, 2)
        await registry.publish_shard(_shard(1), 1, 2)
        # v2 is incomplete (only rank 0 published); v3 completes and sweeps the orphaned partial v2.
        assert not await registry.publish_shard(_shard(0), 2, 2)
        assert 2 in registry._partial
        assert not await registry.publish_shard(_shard(0), 3, 2)
        assert await registry.publish_shard(_shard(1), 3, 2)
        assert 2 not in registry._partial
        assert (await registry.latest_ready()).version == 3

    asyncio.run(run())


# -- publisher and puller over loopback --------------------------------------------------------


async def _publish_all(registry, publishers, weights, version):
    await asyncio.gather(
        *[
            publisher.publish(_trainer_shards(weights, rank, len(publishers)), version)
            for rank, publisher in enumerate(publishers)
        ]
    )


def _publishers(registry, m, mode="canonical", **kwargs):
    return [
        SnapshotPublisher(registry, rank=r, world_size=m, slab_mode=mode, engine_factory=_loopback, **kwargs)
        for r in range(m)
    ]


@pytest.mark.parametrize("mode", ["canonical", "raw"])
def test_pull_over_loopback(mode):
    async def run():
        m, n = 4, 2
        registry = WeightSnapshotRegistry()
        weights = _model()
        publishers = _publishers(registry, m, mode)
        pullers = [
            SnapshotPuller(registry, reader=r, boxes=_rollout_boxes(r, n), engine_factory=_loopback) for r in range(n)
        ]
        whole = SnapshotPuller(registry, reader=0, engine_factory=_loopback)
        try:
            await _publish_all(registry, publishers, weights, version=1)
            for puller in pullers:
                pulled = await puller.fetch(await puller.wait_for_version(1, timeout=10))
                assert pulled.version == 1
                for name, tensor in pulled.assemble(puller.boxes):
                    assert torch.equal(tensor, _expected(weights, puller.boxes, name)), name
            # A reader of a different shape -- a replica joining with a layout the trainer never saw.
            pulled = await whole.fetch(await whole.wait_for_version(1, timeout=10))
            assembled = dict(pulled.assemble())
            assert set(assembled) == set(weights)
            for name, tensor in weights.items():
                assert torch.equal(assembled[name], tensor), name

            # The next version reuses the slots, the plans and the registrations.
            weights = _model(seed=1)
            await _publish_all(registry, publishers, weights, version=2)
            planned = pullers[0].plans
            pulled = await pullers[0].fetch(await pullers[0].wait_for_version(2, timeout=10))
            assert pullers[0].plans is planned
            for name, tensor in pulled.assemble(pullers[0].boxes):
                assert torch.equal(tensor, _expected(weights, pullers[0].boxes, name)), name
        finally:
            for side in [*publishers, *pullers, whole]:
                side.close()

    asyncio.run(run())


def test_canonical_slab_stores_dim1_tensors_column_major():
    async def run():
        registry = WeightSnapshotRegistry()
        weights = _model()
        (publisher,) = _publishers(registry, 1)
        try:
            await _publish_all(registry, [publisher], weights, version=1)
            slot = next(s for s in publisher.slots if s.version == 1)
            for segment in publisher.layout.segments:
                stored = segment.view(slot.buffer)
                expect = weights[segment.name].t() if segment.transposed else weights[segment.name]
                assert torch.equal(stored, expect), segment.name
            transposed = {s.name for s in publisher.layout.segments if s.transposed}
            assert transposed == {"model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight"}
        finally:
            publisher.close()

    asyncio.run(run())


def test_a_leased_slot_is_not_overwritten():
    async def run():
        registry = WeightSnapshotRegistry()
        (publisher,) = _publishers(registry, 1, num_slots=2, reclaim_timeout=0.2)
        try:
            await _publish_all(registry, [publisher], _model(0), version=1)
            lease = await registry.acquire_lease(1, ttl=60)
            await _publish_all(registry, [publisher], _model(1), version=2)
            # Version 3 needs version 1's slot, which a reader still holds.
            with pytest.raises(TimeoutError):
                await _publish_all(registry, [publisher], _model(2), version=3)
            await registry.release_lease(lease.lease_id)
            await _publish_all(registry, [publisher], _model(2), version=3)
            assert await registry.versions() == {2: "retired", 3: "ready"}
        finally:
            publisher.close()

    asyncio.run(run())


def test_a_lapsed_lease_is_a_torn_read():
    async def run():
        clock = _Clock()
        registry = WeightSnapshotRegistry(clock=clock)
        (publisher,) = _publishers(registry, 1)
        puller = SnapshotPuller(registry, engine_factory=_loopback, lease_ttl=10)
        try:
            await _publish_all(registry, [publisher], _model(), version=1)
            manifest = await puller.wait_for_version(1, timeout=10)
            await puller.fetch(manifest)
            read = puller.engine.read_ranges

            async def slow_read(*args):
                await read(*args)
                clock.now += 100

            puller.engine.read_ranges = slow_read
            with pytest.raises(TornReadError):
                await puller.fetch(manifest)
        finally:
            publisher.close()
            puller.close()

    asyncio.run(run())


def test_a_revoked_lease_is_a_torn_read():
    async def run():
        registry = WeightSnapshotRegistry()
        (publisher,) = _publishers(registry, 1)
        puller = SnapshotPuller(registry, replica_id="replica-0", engine_factory=_loopback)
        try:
            await _publish_all(registry, [publisher], _model(), version=1)
            manifest = await puller.wait_for_version(1, timeout=10)
            await puller._setup(manifest)
            read = puller.engine.read_ranges

            async def read_then_revoke(*args):
                await read(*args)
                await registry.revoke_leases("replica-0")

            puller.engine.read_ranges = read_then_revoke
            with pytest.raises(TornReadError):
                await puller.fetch(manifest)
        finally:
            publisher.close()
            puller.close()

    asyncio.run(run())


def test_a_changed_shard_set_is_refused():
    async def run():
        registry = WeightSnapshotRegistry()
        (publisher,) = _publishers(registry, 1)
        try:
            weights = _model()
            await _publish_all(registry, [publisher], weights, version=1)
            shards = _trainer_shards(weights, 0, 1)[:-1]
            with pytest.raises(ValueError, match="fewer shards"):
                await publisher.publish(shards, 2)
        finally:
            publisher.close()

    asyncio.run(run())


def test_cross_publisher_segments_stay_aligned():
    """Each publisher's read plan must start on DEFAULT_ALIGN, or an odd-byte / 2-mod-4 tail on
    publisher 0 misaligns publisher 1's wider-dtype views (e.g. fp32 scales, bf16 weights)."""

    async def run():
        registry = WeightSnapshotRegistry()
        p0, p1 = _publishers(registry, 2)
        puller = SnapshotPuller(registry, reader=0, engine_factory=_loopback)
        try:
            bf16_tail = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)  # 6 bytes (2 mod 4)
            u8_tail = torch.tensor([7, 8, 9], dtype=torch.uint8)  # 3 bytes (odd)
            fp32_head = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32)
            bf16_head = torch.tensor([4.0, 5.0], dtype=torch.bfloat16)
            await asyncio.gather(
                p0.publish(
                    [
                        ("a.bf16", bf16_tail, HFShardMeta("a.bf16", (3,), torch.bfloat16, (0,), (3,))),
                        ("a.u8", u8_tail, HFShardMeta("a.u8", (3,), torch.uint8, (0,), (3,))),
                    ],
                    version=1,
                ),
                p1.publish(
                    [
                        ("b.scale", fp32_head, HFShardMeta("b.scale", (4,), torch.float32, (0,), (4,))),
                        ("b.bf16", bf16_head, HFShardMeta("b.bf16", (2,), torch.bfloat16, (0,), (2,))),
                    ],
                    version=1,
                ),
            )
            pulled = await puller.fetch(await puller.wait_for_version(1, timeout=10))
            assert all(seg.start % DEFAULT_ALIGN == 0 for seg in pulled.segments)
            assembled = dict(pulled.assemble())
            assert torch.equal(assembled["a.bf16"], bf16_tail)
            assert torch.equal(assembled["a.u8"], u8_tail)
            assert torch.equal(assembled["b.scale"], fp32_head)
            assert torch.equal(assembled["b.bf16"], bf16_head)
        finally:
            p0.close()
            p1.close()
            puller.close()

    asyncio.run(run())


def test_puller_rebuilds_live_engine_when_publishers_change():
    """Without any prior read failure, a publisher replacement or world-size change must tear down
    the live engine inside _setup and rebuild plans/peers for the new membership epoch."""

    async def run():
        registry = WeightSnapshotRegistry()
        pubs = _publishers(registry, 2)
        puller = SnapshotPuller(registry, reader=0, boxes=_rollout_boxes(0, 2), engine_factory=_loopback)
        pubs_small = []
        try:
            w1 = _model(seed=1)
            await _publish_all(registry, pubs, w1, version=1)
            pulled = await puller.fetch(await puller.wait_for_version(1, timeout=10))
            first_engine = puller.engine
            for name, tensor in pulled.assemble(puller.boxes):
                assert torch.equal(tensor, _expected(w1, puller.boxes, name)), name

            # Replace publisher 1 cleanly -> connect_info changes while puller.engine is still live.
            pubs[1].close()
            pubs[1] = SnapshotPublisher(registry, rank=1, world_size=2, engine_factory=_loopback)
            w2 = _model(seed=2)
            await _publish_all(registry, pubs, w2, version=2)
            pulled = await puller.fetch(await puller.wait_for_version(2, timeout=10))
            second_engine = puller.engine
            assert second_engine is not first_engine and len(puller.peers) == 2
            for name, tensor in pulled.assemble(puller.boxes):
                assert torch.equal(tensor, _expected(w2, puller.boxes, name)), name

            # Shrink trainer world size 2 -> 1 -> manifest shard count changes while still live.
            pubs_small = _publishers(registry, 1)
            w3 = _model(seed=3)
            await _publish_all(registry, pubs_small, w3, version=3)
            pulled = await puller.fetch(await puller.wait_for_version(3, timeout=10))
            assert puller.engine is not second_engine and len(puller.peers) == 1
            for name, tensor in pulled.assemble(puller.boxes):
                assert torch.equal(tensor, _expected(w3, puller.boxes, name)), name
        finally:
            for side in [*pubs, *pubs_small, puller]:
                side.close()

    asyncio.run(run())


def test_failed_setup_leaves_puller_clean():
    """A failure mid-_setup (e.g. add_peer on a later shard) must roll back registrations, engine,
    buffer, and plans instead of leaving leaked resources or half-built state."""

    async def run():
        registry = WeightSnapshotRegistry()
        pubs = _publishers(registry, 2)
        fail_once, closed = [True], [False]

        def flaky_engine(role, **_):
            engine = LoopbackEngine(role=role)
            add_peer, close = engine.add_peer, engine.close
            calls = [0]

            def failing_add_peer(info):
                calls[0] += 1
                if fail_once[0] and calls[0] == 2:
                    raise RuntimeError("injected add_peer failure")
                return add_peer(info)

            def tracked_close():
                closed[0] = True
                close()

            engine.add_peer = failing_add_peer
            engine.close = tracked_close
            return engine

        puller = SnapshotPuller(registry, reader=0, engine_factory=flaky_engine)
        try:
            weights = _model(seed=4)
            await _publish_all(registry, pubs, weights, version=1)
            manifest = await puller.wait_for_version(1, timeout=10)
            with pytest.raises(RuntimeError, match="injected add_peer failure"):
                await puller.fetch(manifest)
            assert closed[0]
            assert puller.engine is None and puller.memory is None and puller.buffer is None
            assert puller.plans == [] and puller.segments == [] and puller.peers == [] and puller._sources is None

            fail_once[0] = False
            pulled = await puller.fetch(manifest)
            assembled = dict(pulled.assemble())
            for name, tensor in weights.items():
                assert torch.equal(assembled[name], tensor), name
        finally:
            for side in [*pubs, puller]:
                side.close()

    asyncio.run(run())


# -- the checkpoint engine ---------------------------------------------------------------------


class _Source:
    sender_index = 0
    stage = 0

    def __init__(self, weights):
        self.weights = weights

    def iter_shards(self):
        return iter(_trainer_shards(self.weights, 0, 1))


class _TrainingEngine:
    def __init__(self, weights):
        self.source = _Source(weights)

    def get_hf_shard_source(self):
        return self.source


def _engine(registry, **kwargs):
    engine = ShardedPullCheckpointEngine(engine_factory=_loopback, wait_timeout=5, **kwargs)
    engine._registry = registry
    return engine


def test_engine_is_registered_with_publish_commit_flags():
    cls = CheckpointEngineRegistry.get("sharded_pull")
    assert cls is ShardedPullCheckpointEngine
    assert cls.support_publish_weights and cls.send_weights_takes_engine and cls.persistent_process_group
    assert cls.wire_format == "pull_descriptor"
    assert not ShardedPullCheckpointEngine().needs_rollout_layout
    # There is no slab packed by destination; asking for one fails here, not on the first publish.
    with pytest.raises(ValueError, match="dest_coalesced"):
        ShardedPullCheckpointEngine(slab_mode="dest_coalesced")


def test_engine_refuses_a_source_with_no_sender():
    """A source whose sender_index is None on every rank (a Megatron source read before its plan)
    would publish nothing, and rollout would wait out its timeout. The trainer fails instead, and
    keeps failing rather than settling into a silent non-publisher on the next step."""

    class _NoSender(_Source):
        sender_index = None

    async def run():
        trainer = _engine(WeightSnapshotRegistry())
        training = _TrainingEngine(_model())
        training.source = _NoSender(training.source.weights)
        try:
            for step in (1, 2):
                with pytest.raises(RuntimeError, match="no trainer rank ships"):
                    await trainer.send_weights(training, global_steps=step)
        finally:
            trainer.close()

    asyncio.run(run())


def test_engine_keeps_fp32_scales_by_default():
    """The shard sources already cast weights to bf16; what is still fp32 on the way in is a
    quantizer's scale, which rollout loads into an fp32 parameter."""

    class _Scaled(_Source):
        def iter_shards(self):
            scale = torch.rand(4, 2, dtype=torch.float32) + 1e-3
            yield "w.weight_scale", scale, HFShardMeta("w.weight_scale", (4, 2), torch.float32, (0, 0), (4, 2))

    async def run():
        registry = WeightSnapshotRegistry()
        trainer = _engine(registry)
        puller = SnapshotPuller(registry, engine_factory=_loopback)
        training = _TrainingEngine({})
        training.source = _Scaled({})
        try:
            await trainer.send_weights(training, global_steps=1)
            manifest = await puller.wait_for_version(1, timeout=5)
            pulled = await puller.fetch(manifest)
            received = dict(pulled.assemble())
            assert received["w.weight_scale"].dtype == torch.float32
        finally:
            trainer.close()
            puller.close()

    asyncio.run(run())


def test_engine_publishes_and_rollout_emits_pull_descriptor():
    async def run():
        registry = WeightSnapshotRegistry()
        weights = _model()
        trainer = _engine(registry)
        rollout = _engine(registry, box_source="rank_local_bake")
        puller = SnapshotPuller(registry, engine_factory=_loopback)
        training = _TrainingEngine(weights)
        try:
            metrics = await trainer.send_weights(training, global_steps=3)
            assert metrics["sharded_pull/slab_gib"] > 0
            manifest = await puller.wait_for_version(3, timeout=5)
            pulled = await puller.fetch(manifest)
            received = {name: tensor.clone() for name, tensor in pulled.assemble()}
            assert set(received) == set(weights)
            for name, tensor in weights.items():
                assert torch.equal(received[name], tensor), name

            # A version that was already published is not published again.
            assert await trainer.send_weights(training, global_steps=3) == {}

            # Rollout side only emits the pull descriptor; no weight bytes pass through CE worker.
            desc = rollout.pull_descriptor(3)
            assert desc["version"] == 3 and desc["box_source"] == "rank_local_bake"
            items = [item async for item in rollout.receive_weights(global_steps=3)]
            assert len(items) == 1 and items[0][0] == "pull_descriptor" and items[0][1]["version"] == 3
            assert rollout.last_version == 3
        finally:
            trainer.close()
            rollout.close()
            puller.close()

    asyncio.run(run())


def test_engine_calls_get_hf_shard_source_every_step():
    """MegatronEngine.get_hf_shard_source reloads offloaded params back to GPU before each sync, so
    send_weights must call it on every step rather than only on step 1."""

    class _OffloadSource(_Source):
        def __init__(self, weights):
            super().__init__(weights)
            self.offloaded = False

        def iter_shards(self):
            if self.offloaded:
                raise RuntimeError("parameters were still offloaded when iter_shards ran")
            return super().iter_shards()

    class _OffloadEngine:
        def __init__(self, weights):
            self.source = _OffloadSource(weights)
            self.calls = 0

        def get_hf_shard_source(self):
            self.calls += 1
            self.source.offloaded = False
            return self.source

    async def run():
        registry = WeightSnapshotRegistry()
        weights = _model()
        trainer = _engine(registry)
        training = _OffloadEngine(weights)
        try:
            await trainer.send_weights(training, global_steps=1)
            # Simulate engine_workers offloading actor params back to CPU after step 1.
            training.source.offloaded = True
            await trainer.send_weights(training, global_steps=2)
            assert training.calls == 2
        finally:
            trainer.close()

    asyncio.run(run())


def test_a_failed_read_resets_the_puller():
    """A timed-out read drops its peer and leaves the buffer undefined: the lease must go, and the
    next fetch must register and connect afresh instead of reading from a forgotten peer."""

    async def run():
        registry = WeightSnapshotRegistry()
        trainer = _engine(registry)
        puller = SnapshotPuller(registry, engine_factory=_loopback)
        try:
            await trainer.send_weights(_TrainingEngine(_model()), global_steps=1)
            manifest = await puller.wait_for_version(1, timeout=5)
            await puller._setup(manifest)

            async def hung(*args):
                raise TimeoutError("injected")

            puller.engine.read_ranges = hung
            with pytest.raises(TimeoutError, match="injected"):
                await puller.fetch(manifest)
            assert puller.engine is None and not registry._leases
            assert (await puller.fetch(manifest)).version == 1
        finally:
            trainer.close()
            puller.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "role, is_master, ends_it",
    [
        ("reader", False, False),
        ("publisher 1", False, False),
        ("publisher 0", False, False),
        ("publisher 0", True, True),
        ("master_before_publish", True, True),
    ],
)
def test_only_the_owner_ends_the_registry(role, is_master, ends_it):
    class Registry:
        ended = False

        def shutdown(self):
            Registry.ended = True

    class Closeable:
        def __init__(self, rank=None):
            self.rank = rank

        def close(self):
            pass

    engine = ShardedPullCheckpointEngine(is_master=is_master, p2p_backend="loopback")
    engine._registry = Registry()
    if role.startswith("publisher "):
        engine.publisher = Closeable(rank=int(role[-1]))
    engine.close()
    assert Registry.ended is ends_it


@pytest.mark.parametrize(
    "backend, rollout_name, wire_formats, should_pass",
    [
        ("sharded_pull", "trtllm", ("named_tensors",), False),
        ("sharded_pull", "sglang", ("named_tensors", "delta_flush"), False),
        ("sharded_pull", "vllm", ("named_tensors", "delta_flush", "pull_descriptor"), True),
        ("delta_sharded", "trtllm", ("named_tensors",), False),
        ("delta_sharded", "sglang", ("named_tensors", "delta_flush"), True),
    ],
)
def test_worker_fail_fast_by_declarative_wire_formats(monkeypatch, backend, rollout_name, wire_formats, should_pass):
    from types import SimpleNamespace

    from verl.checkpoint_engine import base

    class _Adapter:
        pass

    _Adapter.wire_formats = wire_formats

    class _StubDelta:
        wire_format = "delta_flush"

    monkeypatch.setattr(base.Worker, "__init__", lambda self: None)
    monkeypatch.setattr(base, "initialize_global_process_group_ray", lambda **kwargs: None)
    if backend == "delta_sharded":
        monkeypatch.setattr(
            base.CheckpointEngineRegistry, "new", classmethod(lambda cls, b, **kwargs: _StubDelta())
        )

    rollout_config = SimpleNamespace(
        name=rollout_name,
        mode="async",
        checkpoint_engine=SimpleNamespace(
            backend=backend,
            update_weights_bucket_megabytes=512,
            engine_kwargs={},
            custom_backend_module=None,
        ),
    )

    if should_pass:
        worker = base.CheckpointEngineWorker(rollout_config, None, server_adapter=_Adapter())
        assert worker.checkpoint_engine.wire_format in wire_formats
    else:
        with pytest.raises(NotImplementedError, match=f"backend={backend!r}"):
            base.CheckpointEngineWorker(rollout_config, None, server_adapter=_Adapter())


def test_sglang_server_adapter_declares_supported_wire_formats():
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "verl/workers/rollout/sglang_rollout/sglang_rollout.py"
    tree = ast.parse(path.read_text())
    adapter_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ServerAdapter")
    wire_formats = None
    for stmt in adapter_cls.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "wire_formats":
                    wire_formats = ast.literal_eval(stmt.value)
    assert wire_formats == ("named_tensors", "delta_flush")
