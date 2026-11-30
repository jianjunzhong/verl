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
"""Stacked MoE experts over the sharded_pull path: trainers ship layers, rollout ranks name experts.

The trainer holds a transformers-v5 layer as two tensors (``gate_up_proj [E, 2I, H]`` and
``down_proj [E, H, I]``) while a rollout loader names ``3E`` per-expert ones, so the two sides
meet in the box arithmetic: a reader's per-expert boxes fold into one box of the stack, and a
stacked box names itself back per expert on arrival. Under the canonical layout that folding is
what keeps the descriptor count proportional to layers rather than to experts.
"""

import asyncio
import re

import pytest
import torch

from verl.checkpoint_engine.sharded_pull import SnapshotPublisher, SnapshotPuller, WeightSnapshotRegistry, moe
from verl.checkpoint_engine.sharded_pull.layout import build_read_plan, build_slab_layout, is_column_major
from verl.plugin.platform.p2p.loopback import LoopbackEngine
from verl.workers.engine.hf_shard import HFShardMeta

LAYER = "model.layers.0"
GATE_UP = f"{LAYER}.mlp.experts.gate_up_proj"
DOWN = f"{LAYER}.mlp.experts.down_proj"
ROUTER = f"{LAYER}.mlp.gate.weight"
E, INTER, H = 4, 6, 8
DTYPE = torch.bfloat16

SHAPES = {GATE_UP: (E, 2 * INTER, H), DOWN: (E, H, INTER), ROUTER: (E, H)}
"""As transformers v5 holds them. The publisher re-describes gate_up as ``[2E, I, H]``."""

STACKED = {GATE_UP: (2 * E, INTER, H), DOWN: (E, H, INTER), ROUTER: (E, H)}
"""As they travel, which is what a reader traces its boxes against."""


def _model(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=g).to(DTYPE) for name, shape in SHAPES.items()}


def _per_expert(weights):
    """The same weights under the names a rollout loader knows them by."""
    out = {ROUTER: weights[ROUTER]}
    for expert in range(E):
        gate, up = moe.expert_names(LAYER, "gate_up_proj", expert)
        out[gate] = weights[GATE_UP][expert][:INTER]
        out[up] = weights[GATE_UP][expert][INTER:]
        (down,) = moe.expert_names(LAYER, "down_proj", expert)
        out[down] = weights[DOWN][expert]
    return out


def _trainer_shards(weights, rank, world):
    """FSDP-style dim-0 cut, which on a stacked tensor is a cut between experts."""
    out = []
    for name, tensor in weights.items():
        step = tensor.shape[0] // world
        local = tensor[rank * step : (rank + 1) * step]
        offset = (rank * step,) + (0,) * (tensor.dim() - 1)
        out.append((name, local, HFShardMeta(name, tuple(tensor.shape), tensor.dtype, offset, tuple(local.shape))))
    return out


def _metas(rank, world):
    """What the publisher announces: the same cut, with gate_up two rows per expert."""
    experts = E // world
    return [
        HFShardMeta(GATE_UP, STACKED[GATE_UP], DTYPE, (2 * experts * rank, 0, 0), (2 * experts, INTER, H)),
        HFShardMeta(DOWN, STACKED[DOWN], DTYPE, (experts * rank, 0, 0), (experts, H, INTER)),
        HFShardMeta(ROUTER, STACKED[ROUTER], DTYPE, (experts * rank, 0), (experts, H)),
    ]


def _rollout_boxes(experts, tp=1, tp_rank=0):
    """What a rollout rank owning `experts` asks for.

    Expert parallelism alone cuts nothing inside an expert, so a loader that copies one whole
    reports no box and the name is simply absent; tensor parallelism inside the expert cuts
    gate/up on dim 0 and down on dim 1, exactly as it does a dense layer. Experts this rank does
    not own are :data:`moe.SKIP`: not read at all.
    """
    step = INTER // tp
    boxes = {}
    for expert in range(E):
        gate, up = moe.expert_names(LAYER, "gate_up_proj", expert)
        (down,) = moe.expert_names(LAYER, "down_proj", expert)
        if expert not in experts:
            boxes[gate] = boxes[up] = boxes[down] = moe.SKIP
        elif tp > 1:
            boxes[gate] = boxes[up] = ((tp_rank * step, 0), (step, H))
            boxes[down] = ((0, tp_rank * step), (H, step))
    return boxes


def _loopback(role, **_):
    return LoopbackEngine(role=role)


async def _publish(publishers, weights, version):
    await asyncio.gather(
        *[
            publisher.publish(_trainer_shards(weights, rank, len(publishers)), version)
            for rank, publisher in enumerate(publishers)
        ]
    )


class _ExpertRank(torch.nn.Module):
    """One vLLM rank at EP 2 x TP 2: experts 2 and 3, and the upper half of every expert's
    intermediate dim, fused into ``w13_weight`` / ``w2_weight`` the way ``FusedMoE`` holds them."""

    experts = (2, 3)

    def __init__(self, tp=2, tp_rank=1):
        super().__init__()
        self.step, self.tp_rank = INTER // tp, tp_rank
        local = len(self.experts)
        self.w13_weight = torch.nn.Parameter(torch.zeros(local, 2 * self.step, H, dtype=DTYPE), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(local, H, self.step, dtype=DTYPE), requires_grad=False)
        self.router = torch.nn.Parameter(torch.zeros(E, H, dtype=DTYPE), requires_grad=False)

    def load_weights(self, weights):
        start, step = self.tp_rank * self.step, self.step
        for name, weight in weights:
            if name == ROUTER:
                self.router.data.copy_(weight)
                continue
            match = re.fullmatch(rf"{re.escape(LAYER)}\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight", name)
            if match is None or int(match[1]) not in self.experts:
                continue  # an expert another EP rank owns: consumed, and nothing is written
            local, projection = self.experts.index(int(match[1])), match[2]
            if projection == "down":
                self.w2_weight.data[local].copy_(weight.narrow(1, start, step))
            else:
                row = 0 if projection == "gate" else step
                self.w13_weight.data[local].narrow(0, row, step).copy_(weight.narrow(0, start, step))


# -- names -------------------------------------------------------------------------------------


def test_stacked_names_round_trip():
    assert moe.stacked_kind(GATE_UP) == (LAYER, "gate_up_proj", "weight")
    assert moe.stacked_kind(f"{DOWN}.weight_scale") == (LAYER, "down_proj", "weight_scale")
    assert moe.stacked_kind(ROUTER) is None
    assert moe.expert_names(LAYER, "gate_up_proj", 1) == [
        f"{LAYER}.mlp.experts.1.gate_proj.weight",
        f"{LAYER}.mlp.experts.1.up_proj.weight",
    ]
    # What a reader traces against: the names on the wire, expanded to the ones a loader knows.
    shapes = moe.expand_shapes(STACKED)
    assert len(shapes) == 3 * E + 1
    assert shapes[f"{LAYER}.mlp.experts.3.up_proj.weight"] == (INTER, H)
    assert shapes[f"{LAYER}.mlp.experts.3.down_proj.weight"] == (H, INTER)
    assert shapes[ROUTER] == (E, H)


def test_gate_up_is_described_as_two_rows_per_expert():
    whole_experts = HFShardMeta(GATE_UP, SHAPES[GATE_UP], DTYPE, (2, 0, 0), (2, 2 * INTER, H))
    split = moe.split_gate_up(whole_experts)
    assert (split.global_shape, split.offset, split.local_shape) == ((2 * E, INTER, H), (4, 0, 0), (4, INTER, H))
    # A cut inside an expert leaves gate and up sharing a row, so it cannot be re-described.
    assert moe.split_gate_up(HFShardMeta(GATE_UP, SHAPES[GATE_UP], DTYPE, (0, 0, 0), (E, INTER, H))) is None
    assert moe.split_gate_up(HFShardMeta(DOWN, SHAPES[DOWN], DTYPE, (0, 0, 0), SHAPES[DOWN])) is None


def test_unstack_names_each_row():
    assert [name for name, _box in moe.unstack(GATE_UP, (4, 0, 0), (4, INTER, H))] == [
        f"{LAYER}.mlp.experts.2.gate_proj.weight",
        f"{LAYER}.mlp.experts.2.up_proj.weight",
        f"{LAYER}.mlp.experts.3.gate_proj.weight",
        f"{LAYER}.mlp.experts.3.up_proj.weight",
    ]
    assert moe.unstack(DOWN, (2, 0, 2), (2, H, 4)) == [
        (f"{LAYER}.mlp.experts.2.down_proj.weight", ((0, 2), (H, 4))),
        (f"{LAYER}.mlp.experts.3.down_proj.weight", ((0, 2), (H, 4))),
    ]


@pytest.mark.parametrize("mode", ["canonical", "raw"])
def test_an_unstacked_segment_is_its_row_of_the_stack(mode):
    """Unstacking only moves `start`: each per-expert segment views the very bytes of its row of
    the stacked one, including a column-major down_proj, whose rows are swapped inside but whose
    dim 0 is outermost all the same."""
    layout = build_slab_layout(_metas(1, 2), mode=mode)
    slab = torch.randn(layout.total_bytes // DTYPE.itemsize).to(DTYPE).view(torch.uint8)
    assert any(segment.transposed for segment in layout.segments) == (mode == "canonical")
    for segment in layout.segments:
        rows = segment.unstack()
        if not moe.is_stacked(segment.name, segment.global_shape):
            assert rows == [segment]
            continue
        stacked = segment.view(slab)
        assert [row.name for row in rows] == [
            name for name, _box in moe.unstack(segment.name, segment.offset, segment.shape)
        ]
        for r, row in enumerate(rows):
            assert (row.global_shape, row.dtype, row.transposed) == (
                segment.global_shape[1:],
                DTYPE,
                segment.transposed,
            )
            view = row.view(slab)
            assert (view.data_ptr(), view.shape, view.stride()) == (
                stacked[r].data_ptr(),
                stacked[r].shape,
                stacked[r].stride(),
            )
            assert torch.equal(row.tensor(slab), segment.tensor(slab)[r])


# -- what a reader asks for ----------------------------------------------------------------------


def test_expert_parallel_rank_asks_for_its_rows():
    boxes = _rollout_boxes([2, 3])
    assert moe.stacked_box(GATE_UP, STACKED[GATE_UP], boxes) == ((4, 0, 0), (4, INTER, H))
    assert moe.stacked_box(DOWN, STACKED[DOWN], boxes) == ((2, 0, 0), (2, H, INTER))


def test_tensor_parallel_cut_applies_to_every_expert():
    half = INTER // 2
    boxes = _rollout_boxes([0, 1], tp=2, tp_rank=1)
    assert moe.stacked_box(GATE_UP, STACKED[GATE_UP], boxes) == ((0, half, 0), (4, half, H))
    assert moe.stacked_box(DOWN, STACKED[DOWN], boxes) == ((0, 0, half), (2, H, half))


def test_a_rank_that_keeps_no_expert_of_a_layer_reads_none_of_it():
    boxes = _rollout_boxes([])
    assert moe.stacked_box(GATE_UP, STACKED[GATE_UP], boxes) is moe.SKIP
    assert moe.stacked_box(DOWN, STACKED[DOWN], boxes) is moe.SKIP


@pytest.mark.parametrize(
    "boxes,why",
    [
        (_rollout_boxes([0, 2]), "the experts it keeps are not one run"),
        (
            {**_rollout_boxes([0, 1]), f"{LAYER}.mlp.experts.1.gate_proj.weight": ((0, 0), (INTER // 2, H))},
            "one expert is cut differently from the other",
        ),
        ({**_rollout_boxes([0, 1]), f"{LAYER}.mlp.experts.1.up_proj.weight": moe.SKIP}, "half an expert"),
        ({}, "it named no expert at all, so it does not know about them"),
    ],
)
def test_anything_else_travels_whole(boxes, why):
    assert moe.stacked_box(GATE_UP, STACKED[GATE_UP], boxes) is moe.WHOLE, why


# -- what that costs in descriptors ---------------------------------------------------------------


def test_a_layer_is_one_range_per_publisher_under_expert_parallelism():
    layouts = [build_slab_layout(_metas(rank, 2)) for rank in range(2)]
    plans = [build_read_plan(layout, rank, _rollout_boxes([2, 3])) for rank, layout in enumerate(layouts)]
    # Publisher 0 holds experts 0 and 1, which this reader does not own: it reads only the router.
    assert [[segment.name for segment in plan.segments] for plan in plans] == [[ROUTER], [GATE_UP, DOWN, ROUTER]]
    assert [len(plan.ranges) for plan in plans] == [1, 3]


def test_tensor_parallelism_inside_an_expert_costs_a_range_per_row():
    layout = build_slab_layout(_metas(1, 2))
    plan = build_read_plan(layout, 1, _rollout_boxes([2, 3], tp=2, tp_rank=1))
    # Two experts x (gate, up) rows of the gate_up stack, one per expert of the column-major
    # down, and the router: proportional to the experts kept, never to the experts held.
    assert len(plan.ranges) == 4 + 2 + 1


def test_raw_pays_a_range_per_row_of_every_expert():
    layout = build_slab_layout(_metas(1, 2), mode="raw")
    plan = build_read_plan(layout, 1, _rollout_boxes([2, 3], tp=2, tp_rank=1))
    assert len(plan.ranges) == 4 + 2 * H + 1


def test_a_stacked_down_proj_is_stored_column_major():
    assert is_column_major(DOWN, STACKED[DOWN])
    assert not is_column_major(GATE_UP, STACKED[GATE_UP])
    assert not is_column_major(ROUTER, STACKED[ROUTER])
    layout = build_slab_layout(_metas(0, 1))
    assert {segment.name for segment in layout.segments if segment.transposed} == {DOWN}


# -- the whole path over loopback -----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["canonical", "raw"])
@pytest.mark.parametrize("tp", [1, 2])
def test_expert_parallel_pull_is_bit_exact(mode, tp):
    """Two trainer ranks hold expert halves; two EP replicas of `tp` ranks each keep one half."""

    async def run():
        m = 2
        registry = WeightSnapshotRegistry()
        reader_boxes = [_rollout_boxes([2 * (r // tp), 2 * (r // tp) + 1], tp, r % tp) for r in range(2 * tp)]
        publishers = [
            SnapshotPublisher(
                registry,
                rank=rank,
                world_size=m,
                slab_mode=mode,
                rollout_dtype=None,
                engine_factory=_loopback,
            )
            for rank in range(m)
        ]
        pullers = [
            SnapshotPuller(registry, reader=r, boxes=boxes, engine_factory=_loopback)
            for r, boxes in enumerate(reader_boxes)
        ]
        try:
            weights = _model()
            await _publish(publishers, weights, version=1)
            expect = _per_expert(weights)
            for reader, puller in enumerate(pullers):
                pulled = await puller.fetch(await puller.wait_for_version(1, timeout=10))
                got = dict(pulled.assemble(puller.boxes))
                boxes = reader_boxes[reader]
                skipped = {name for name, box in boxes.items() if box is moe.SKIP}
                # Every expert it owns, under the per-expert names, and not one it does not.
                assert set(got) == set(expect) - skipped
                for name, tensor in got.items():
                    want = expect[name]
                    if boxes.get(name) is not None:
                        (row, col), (rows, cols) = boxes[name]
                        want = want[row : row + rows, col : col + cols]
                    assert torch.equal(tensor, want), (mode, tp, reader, name)
            if tp == 1:
                # One range per stacked tensor from the publisher holding this reader's
                # experts, plus the router from both -- an expert costs a descriptor only when
                # it is cut, so raw, which differs only in how cuts are stored, costs the same.
                assert [puller.descriptors for puller in pullers] == [4, 4]
        finally:
            for side in [*publishers, *pullers]:
                side.close()

    asyncio.run(run())


def test_a_reader_that_does_not_know_about_experts_gets_them_one_at_a_time():
    """The generic CE-worker path: no boxes at all, and the stack still arrives per expert."""

    async def run():
        registry = WeightSnapshotRegistry()
        publishers = [
            SnapshotPublisher(registry, rank=r, world_size=2, rollout_dtype=None, engine_factory=_loopback)
            for r in range(2)
        ]
        puller = SnapshotPuller(registry, engine_factory=_loopback)
        try:
            weights = _model()
            await _publish(publishers, weights, version=1)
            pulled = await puller.fetch(await puller.wait_for_version(1, timeout=10))
            got = dict(pulled.assemble())
            expect = _per_expert(weights)
            assert set(got) == set(expect)
            for name, tensor in got.items():
                assert torch.equal(tensor, expect[name]), name
        finally:
            for side in [*publishers, puller]:
                side.close()

    asyncio.run(run())


def test_a_vllm_rank_installs_only_the_experts_it_owns():
    """The in-worker receiver at EP 2 x TP 2: the bake reports the experts another rank owns as
    skipped, so they are never read, and the two this one owns land in its fused parameters."""
    from verl.checkpoint_engine.sharded_pull.receiver import PullReceiver, RankLocalBakeSource

    registry = WeightSnapshotRegistry()
    publishers = [
        SnapshotPublisher(registry, rank=r, world_size=2, rollout_dtype=None, engine_factory=_loopback)
        for r in range(2)
    ]
    model = _ExpertRank()
    puller = SnapshotPuller(registry, engine_factory=_loopback)
    descriptor = {"box_source": "rank_local_bake", "wait_timeout": 10}
    receiver = PullReceiver(
        descriptor,
        "cpu",
        model.load_weights,
        make_box_source=lambda shapes, _: RankLocalBakeSource(model, shapes),
        puller=puller,
    )
    try:
        for version in (1, 2):
            weights = _model(seed=version)
            asyncio.run(_publish(publishers, weights, version))
            for param in model.parameters():
                param.data.zero_()
            metrics = receiver.update(version)
            expect = _per_expert(weights)
            step, start = model.step, model.tp_rank * model.step
            for local, expert in enumerate(model.experts):
                gate, up = moe.expert_names(LAYER, "gate_up_proj", expert)
                (down,) = moe.expert_names(LAYER, "down_proj", expert)
                want = torch.cat([expect[gate][start : start + step], expect[up][start : start + step]])
                assert torch.equal(model.w13_weight[local], want), (version, expert)
                assert torch.equal(model.w2_weight[local], expect[down][:, start : start + step]), (version, expert)
            assert torch.equal(model.router, weights[ROUTER])
            assert metrics["box_source"] == "rank_local_bake"
            # Its own two experts, cut three ways each; the other two are never read.
            assert metrics["boxed_names"] == 6
            assert metrics["transposed_boxes"] == 2
            assert sum(plan.nbytes for plan in puller.plans) == DTYPE.itemsize * (2 * (3 * step * H) + E * H)
            # The router from both publishers, and from the one holding its experts: gate and up
            # of each, plus one range per expert of the column-major down.
            assert puller.descriptors == 2 + (4 + 2)
    finally:
        receiver.close()
        for publisher in publishers:
            publisher.close()


def test_a_gate_up_piece_that_cuts_experts_is_refused():
    async def run():
        registry = WeightSnapshotRegistry()
        publisher = SnapshotPublisher(registry, rank=0, world_size=1, rollout_dtype=None, engine_factory=_loopback)
        local = _model()[GATE_UP][:, :INTER]
        meta = HFShardMeta(GATE_UP, SHAPES[GATE_UP], DTYPE, (0, 0, 0), (E, INTER, H))
        try:
            with pytest.raises(ValueError, match="whole experts"):
                await publisher.publish([(GATE_UP, local, meta)], 1)
        finally:
            publisher.close()

    asyncio.run(run())


def test_stacked_experts_out_of_the_v5_layout_are_refused():
    prefix = "model.layers.0.mlp.experts"
    experts, hidden, inter = 4, 8, 6
    v5 = {f"{prefix}.gate_up_proj": (2 * experts, inter, hidden), f"{prefix}.down_proj": (experts, hidden, inter)}
    assert len(moe.expand_shapes(v5)) == 3 * experts
    # gpt_oss: gate_up_proj [E, H, 2I], which the publisher re-describes as [2E, H / 2, 2I].
    gpt_oss = {
        f"{prefix}.gate_up_proj": (2 * experts, hidden // 2, 2 * inter),
        f"{prefix}.down_proj": (experts, inter, hidden),
    }
    with pytest.raises(ValueError, match="gpt_oss"):
        moe.expand_shapes(gpt_oss)
