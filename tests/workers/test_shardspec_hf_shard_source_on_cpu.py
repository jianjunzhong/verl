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
"""CPU unit tests for ``HFShardSource(ABC)`` and ``ShardSpecHFShardSource``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.tensor import Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from verl.workers.engine.hf_shard import (
    HFShardMeta,
    HFShardSource,
    ShardSpecHFShardSource,
    _is_dense_box,
    _is_dense_box_dtensor,
    _is_v5_stacked_moe,
    assign_sender_index,
)
from verl.workers.engine.spec import BlockPlacement, ShardSpec


class _FakeMesh:
    """Minimal DeviceMesh stand-in for pure-CPU placement geometry checks."""

    def __init__(self, shape: tuple[int, ...], coord: tuple[int, ...] = (0,)):
        self._shape = shape
        self._coord = coord

    def size(self, dim: int = 0) -> int:
        return self._shape[dim]

    def get_coordinate(self):
        return list(self._coord)


class _StubEngine:
    """Engine stub recording ``meta_only`` calls and yielding scripted ``(name, local, spec)``."""

    def __init__(self, entries):
        self.entries = entries
        self.calls: list[bool] = []

    def get_per_tensor_param_shard(self, meta_only: bool = False, **kwargs):
        self.calls.append(meta_only)

        def _gen():
            for name, local, spec in self.entries:
                yield name, (None if meta_only else local), spec

        return _gen(), None


def test_hf_shard_source_abc_contract():
    assert issubclass(ShardSpecHFShardSource, HFShardSource)
    assert assign_sender_index(stage=0, ships=True) == 0
    assert assign_sender_index(stage=0, ships=False) is None
    with pytest.raises(TypeError):
        HFShardSource()


def test_dense_box_dtensor_predicate():
    # Pure Shard(0), even and uneven (including empty tail)
    m4 = _FakeMesh((4,))
    assert _is_dense_box_dtensor(ShardSpec(full_shape=(1001, 16), mesh=m4, placements=(Shard(0),)))
    assert _is_dense_box_dtensor(ShardSpec(full_shape=(2, 16), mesh=m4, placements=(Shard(0),)))

    # 2D uneven (Shard(0), Shard(1))
    m22 = _FakeMesh((2, 2))
    assert _is_dense_box_dtensor(ShardSpec(full_shape=(5, 7), mesh=m22, placements=(Shard(0), Shard(1))))

    # HSDP (Replicate, Shard(0)) uneven
    assert _is_dense_box_dtensor(ShardSpec(full_shape=(5, 4), mesh=m22, placements=(Replicate(), Shard(0))))

    # TorchTitan TP x FSDP2 column-parallel: (_StridedShard(0, sf=2), Shard(0))
    assert _is_dense_box_dtensor(
        ShardSpec(full_shape=(8, 4), mesh=m22, placements=(_StridedShard(0, split_factor=2), Shard(0)))
    )
    # Uneven strided is NOT a dense box
    assert not _is_dense_box_dtensor(
        ShardSpec(full_shape=(6, 4), mesh=m22, placements=(_StridedShard(0, split_factor=2), Shard(0)))
    )
    # Fractured _StridedShard (sf=2 but no inner Shard(0)) is NOT a dense box
    assert not _is_dense_box_dtensor(
        ShardSpec(full_shape=(8, 4), mesh=m22, placements=(_StridedShard(0, split_factor=2), Shard(1)))
    )
    # Partial is NOT a dense box
    assert not _is_dense_box_dtensor(ShardSpec(full_shape=(8, 4), mesh=m22, placements=(Partial(), Replicate())))


def test_profile1_identity_plan_meta_only_and_skip_empty():
    w_dense = torch.arange(24, dtype=torch.float32).view(6, 4)
    w_skip = torch.empty(0, dtype=torch.bfloat16)
    entries = [
        (
            "model.layers.0.self_attn.q_proj.weight",
            w_dense[2:5].reshape(-1),
            ShardSpec(full_shape=(6, 4), place=BlockPlacement((3, 4), (2, 0), (6, 4)), contributes=True),
        ),
        (
            "model.tiny.weight",
            w_skip,
            ShardSpec(full_shape=(2, 4), place=BlockPlacement((0, 4), (2, 0), (2, 4)), contributes=True),
        ),
        (
            "model.hsdp_replica.weight",
            torch.ones(8, dtype=torch.bfloat16),
            ShardSpec(full_shape=(4, 2), place=BlockPlacement((4, 2), (0, 0), (4, 2)), contributes=False),
        ),
    ]
    engine = _StubEngine(entries)
    source = ShardSpecHFShardSource(engine)
    source.plan()
    assert engine.calls == [True]
    assert source.sender_index == 0

    out = list(source.iter_shards())
    assert engine.calls == [True, False]
    assert len(out) == 1
    name, view, meta = out[0]
    assert name == "model.layers.0.self_attn.q_proj.weight"
    assert view.dtype == torch.bfloat16
    assert torch.equal(view, w_dense[2:5].to(torch.bfloat16))
    assert meta == HFShardMeta(name, (6, 4), torch.bfloat16, (2, 0), (3, 4))


def test_hsdp_plus_ep_mixed_contributes():
    """A rank with ddp_coord=1 skips dense params (contributes=False) but still ships its EP experts."""
    expert_w = torch.arange(32, dtype=torch.bfloat16).view(2, 4, 4)
    entries = [
        (
            "model.layers.0.self_attn.k_proj.weight",
            torch.zeros(16, dtype=torch.bfloat16),
            ShardSpec(full_shape=(4, 4), place=BlockPlacement((4, 4), (0, 0), (4, 4)), contributes=False),
        ),
        (
            "model.layers.0.mlp.experts.down_proj",
            expert_w.reshape(-1),
            ShardSpec(
                full_shape=(8, 4, 4),
                place=BlockPlacement((2, 4, 4), (4, 0, 0), (8, 4, 4)),
                contributes=True,
                to_hf_chunk=lambda start, seg: [
                    (f"model.layers.0.mlp.experts.{start + i}.down_proj.weight", seg[i]) for i in range(seg.shape[0])
                ],
                hf_slots=[(f"model.layers.0.mlp.experts.{e}.down_proj.weight", (4, 4)) for e in range(8)],
            ),
        ),
    ]
    source = ShardSpecHFShardSource(_StubEngine(entries))
    source.plan()
    assert source.sender_index == 0

    out = list(source.iter_shards())
    assert len(out) == 1
    name, view, meta = out[0]
    assert name == "model.layers.0.mlp.experts.down_proj"
    assert torch.equal(view, expert_w)
    assert meta == HFShardMeta(name, (8, 4, 4), torch.bfloat16, (4, 0, 0), (2, 4, 4))


def test_profile2_row_slot_stack_2d_box():
    """TorchTitan MoE w1/w2/w3 with hf_slots cut on both expert dim 0 and inner dim 2 (EP x ETP)."""
    full = torch.arange(4 * 6 * 8, dtype=torch.bfloat16).view(4, 6, 8)
    # Local rank holds experts [2, 4) and columns [4, 8)
    local = full[2:4, :, 4:8].contiguous()
    slots = [(f"model.layers.0.mlp.experts.{e}.gate_proj.weight", (6, 8)) for e in range(4)]
    spec = ShardSpec(
        full_shape=(4, 6, 8),
        place=BlockPlacement((2, 6, 4), (2, 0, 4), (4, 6, 8)),
        contributes=True,
        hf_slots=slots,
    )
    source = ShardSpecHFShardSource(_StubEngine([("layers.0.moe.experts.w1", local.reshape(-1), spec)]))
    out = list(source.iter_shards())
    assert len(out) == 2
    for r, (name, view, meta) in enumerate(out):
        e = 2 + r
        assert name == f"model.layers.0.mlp.experts.{e}.gate_proj.weight"
        assert torch.equal(view, full[e, :, 4:8])
        assert meta == HFShardMeta(name, (6, 8), torch.bfloat16, (0, 4), (6, 4))


def test_profile3_v5_stacked_fast_path_vs_gpt_oss_general_path():
    # Standard v5 gate_up_proj [E=4, 2I=8, H=6] -> passes through stacked
    full_v5 = torch.arange(4 * 8 * 6, dtype=torch.bfloat16).view(4, 8, 6)
    v5_name = "model.layers.0.mlp.experts.gate_up_proj"
    v5_slots = []
    for e in range(4):
        v5_slots.append((f"model.layers.0.mlp.experts.{e}.gate_proj.weight", (4, 6)))
        v5_slots.append((f"model.layers.0.mlp.experts.{e}.up_proj.weight", (4, 6)))
    v5_spec = ShardSpec(
        full_shape=(4, 8, 6),
        place=BlockPlacement((2, 8, 6), (2, 0, 0), (4, 8, 6)),
        contributes=True,
        to_hf_chunk=lambda start, seg: [],  # should not even be called on fast path
        hf_slots=v5_slots,
    )
    assert _is_v5_stacked_moe(v5_name, v5_spec)
    out_v5 = list(ShardSpecHFShardSource(_StubEngine([(v5_name, full_v5[2:4].reshape(-1), v5_spec)])).iter_shards())
    assert len(out_v5) == 1
    assert out_v5[0][0] == v5_name
    assert torch.equal(out_v5[0][1], full_v5[2:4])
    assert out_v5[0][2] == HFShardMeta(v5_name, (4, 8, 6), torch.bfloat16, (2, 0, 0), (2, 8, 6))

    # gpt_oss interleaved [E=4, H=6, 2I=8] without .weight -> runs to_hf_chunk locally (no gather)
    full_oss = torch.arange(4 * 6 * 8, dtype=torch.bfloat16).view(4, 6, 8)
    oss_slots = [(f"model.layers.0.mlp.experts.{e}.gate_up_proj", (6, 8)) for e in range(4)]
    oss_spec = ShardSpec(
        full_shape=(4, 6, 8),
        place=BlockPlacement((2, 6, 8), (1, 0, 0), (4, 6, 8)),
        contributes=True,
        to_hf_chunk=lambda start, seg: [
            (f"model.layers.0.mlp.experts.{start + i}.gate_up_proj", seg[i]) for i in range(seg.shape[0])
        ],
        hf_slots=oss_slots,
    )
    assert not _is_v5_stacked_moe(v5_name, oss_spec)
    out_oss = list(ShardSpecHFShardSource(_StubEngine([(v5_name, full_oss[1:3].reshape(-1), oss_spec)])).iter_shards())
    assert len(out_oss) == 2
    assert out_oss[0][0] == "model.layers.0.mlp.experts.1.gate_up_proj"
    assert torch.equal(out_oss[0][1], full_oss[1])
    assert out_oss[0][2] == HFShardMeta(
        "model.layers.0.mlp.experts.1.gate_up_proj", (6, 8), torch.bfloat16, (0, 0), (6, 8)
    )
    assert out_oss[1][0] == "model.layers.0.mlp.experts.2.gate_up_proj"
    assert torch.equal(out_oss[1][1], full_oss[2])

    # Converter cut on dim > 0 must report not a dense box (triggers gather fallback)
    cut_dim1_place = BlockPlacement((2, 3, 8), (0, 3, 0), (4, 6, 8))
    cut_spec = ShardSpec(
        full_shape=(4, 6, 8),
        place=cut_dim1_place,
        contributes=True,
        to_hf_chunk=oss_spec.to_hf_chunk,
        hf_slots=oss_slots,
    )
    assert not _is_dense_box(cut_spec, cut_dim1_place)


def test_engine_guards_fsdp1_lora_and_veomni_converter():
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    # FSDP1 guard
    stub_fsdp1 = SimpleNamespace(module=torch.nn.Linear(4, 4), _is_lora=False)
    with patch("verl.workers.engine.fsdp.transformer_impl.fsdp_version", return_value=1):
        with pytest.raises(NotImplementedError, match="FSDP2"):
            FSDPEngine.get_hf_shard_source(stub_fsdp1)

    # LoRA guard
    stub_lora = SimpleNamespace(module=torch.nn.Linear(4, 4), _is_lora=True)
    with patch("verl.workers.engine.fsdp.transformer_impl.fsdp_version", return_value=2):
        with pytest.raises(NotImplementedError, match="LoRA"):
            FSDPEngine.get_hf_shard_source(stub_lora)

    # VeOmni converter guard (only runs if veomni is importable)
    veomni_mod = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    VeOmniEngine = veomni_mod.VeOmniEngine
    stub_veomni = SimpleNamespace(module=torch.nn.Linear(4, 4), _is_lora=False)
    fake_converter = SimpleNamespace(export_weights=lambda m: [])
    with (
        patch("verl.workers.engine.veomni.transformer_impl.fsdp_version", return_value=2),
        patch(
            "verl.workers.engine.veomni.transformer_impl.get_checkpoint_tensor_converter",
            return_value=fake_converter,
        ),
    ):
        with pytest.raises(NotImplementedError, match="checkpoint tensor converter"):
            VeOmniEngine.get_hf_shard_source(stub_veomni)


def test_virtual_rank0_quant_alignment():
    from verl.workers.engine.hf_shard import _quant_aligned_globally, _virtual_rank0_shape

    class _FakeBlockQuant:
        def __init__(self, block: int):
            self.block = block

        def aligned(self, name, global_shape, offset, local_shape):
            for total, start, length in zip(global_shape, offset, local_shape, strict=True):
                if length != total and (start % self.block or (length % self.block and start + length != total)):
                    return False
            return True

    m4 = _FakeMesh((4,))
    # 512 / 4 = 128 -> aligned to 128
    s_aligned = ShardSpec(full_shape=(512, 256), mesh=m4, placements=(Shard(0),))
    assert _virtual_rank0_shape(s_aligned) == (128, 256)
    assert _quant_aligned_globally(_FakeBlockQuant(128), "w", s_aligned, None, None)

    # 385 over 4 -> ceil(385/4) = 97 -> NOT aligned to 128
    s_unaligned = ShardSpec(full_shape=(385, 256), mesh=m4, placements=(Shard(0),))
    assert _virtual_rank0_shape(s_unaligned) == (97, 256)
    assert not _quant_aligned_globally(_FakeBlockQuant(128), "w", s_unaligned, None, None)

    # Uneven shapes: ceil(500/4)=125 (misaligned), ceil(510/4)=128 (aligned, last rank ends at 510)
    s_uneven_misaligned = ShardSpec(full_shape=(500, 256), mesh=m4, placements=(Shard(0),))
    assert not _quant_aligned_globally(_FakeBlockQuant(128), "w", s_uneven_misaligned, None, None)
    s_uneven_block = ShardSpec(full_shape=(510, 256), mesh=m4, placements=(Shard(0),))
    assert _virtual_rank0_shape(s_uneven_block) == (128, 256)
    assert _quant_aligned_globally(_FakeBlockQuant(128), "w", s_uneven_block, None, None)
