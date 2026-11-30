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
"""4-GPU distributed tests for :class:`ShardSpecHFShardSource` across all 3 ShardSpec profiles.

Covers:
1. FSDP2 uneven & empty-tail shards (zero gather)
2. TorchTitan 2D TP x FSDP2 column-parallel ``(_StridedShard(0, sf=2), Shard(0))`` &
   row-parallel uneven ``(Shard(0), Shard(1))`` (zero gather)
3. TorchTitan Profile 2 row-slot MoE stack (``hf_slots``) cut across 2D mesh (zero gather)
4. VeOmni Profile 3 HSDP + EP hybrid (``ddp=1`` skips dense, ships its own EP experts):
   - transformers-v5 stacked fast path (2 tensors/layer)
   - ``gpt_oss`` general ``to_hf_chunk`` path (zero gather)
   - explicit ``BlockPlacement`` cut on dim 1 -> ``gather_group`` fallback
5. DTensor ``Partial`` -> ``DTensor.from_local().full_tensor()`` fallback gather

Run with:
    torchrun --nproc_per_node=4 tests/special_distributed/test_shardspec_hf_shard_source.py
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from verl.workers.engine.hf_shard import ShardSpecHFShardSource
from verl.workers.engine.spec import BlockPlacement, ShardSpec


class _ScriptedEngine:
    def __init__(self, entries):
        self.entries = entries
        self.meta_only_calls = 0

    def get_per_tensor_param_shard(self, meta_only: bool = False, **kwargs):
        if meta_only:
            self.meta_only_calls += 1

        def _gen():
            for name, local, spec in self.entries:
                yield name, (None if meta_only else local), spec

        return _gen(), None


def _verify_coverage(shards, expected_full: dict[str, torch.Tensor], rank: int, world: int, label: str):
    failures = []
    for name, view, meta in shards:
        ref = expected_full[name]
        box = ref[tuple(slice(o, o + n) for o, n in zip(meta.offset, meta.local_shape, strict=True))]
        if not torch.equal(box.view(torch.int16), view.view(torch.int16)):
            failures.append(f"{label}/{name}: bitwise mismatch on rank {rank}")

    every: list = [None] * world
    dist.all_gather_object(every, [(n, m.offset, m.local_shape) for n, _, m in shards])
    if rank == 0:
        covered: dict[str, set] = {}
        for boxes in every:
            for n, off, size in boxes:
                covered.setdefault(n, set()).add((tuple(off), tuple(size)))
        for n, ref in expected_full.items():
            area = sum(torch.Size(size).numel() for _, size in covered.get(n, ()))
            if area != ref.numel():
                failures.append(f"{label}/{n}: covered {area} != {ref.numel()} (boxes={covered.get(n)})")
    all_fail: list = [None] * world
    dist.all_gather_object(all_fail, failures)
    flat = [f for fs in all_fail for f in fs]
    assert not flat, f"{label} failed: {flat[:10]}"


def _test_fsdp_uneven_and_empty(rank: int, world: int, device: torch.device):
    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("fsdp",))
    torch.manual_seed(11)
    ref_uneven = torch.randn(1001, 16, dtype=torch.bfloat16, device=device)
    ref_tiny = torch.randn(2, 16, dtype=torch.bfloat16, device=device)
    dt_uneven = distribute_tensor(ref_uneven, mesh, [Shard(0)])
    dt_tiny = distribute_tensor(ref_tiny, mesh, [Shard(0)])

    entries = [
        ("embed.weight", dt_uneven.to_local().reshape(-1), ShardSpec.from_param(dt_uneven)),
        ("tiny.weight", dt_tiny.to_local().reshape(-1), ShardSpec.from_param(dt_tiny)),
    ]
    eng = _ScriptedEngine(entries)
    src = ShardSpecHFShardSource(eng)
    src.plan()
    assert eng.meta_only_calls == 1
    assert src.sender_index == rank
    shards = [(n, v.clone(), m) for n, v, m in src.iter_shards()]
    # Ranks >= 2 have empty local shard for tiny.weight (2 rows over 4 ranks) and must skip it
    names = [n for n, _, _ in shards]
    assert "embed.weight" in names
    embed_meta = next(m for n, _, m in shards if n == "embed.weight")
    assert not embed_meta.is_full and embed_meta.shard_dim() == 0
    if rank >= 2:
        assert "tiny.weight" not in names
    _verify_coverage(shards, {"embed.weight": ref_uneven, "tiny.weight": ref_tiny}, rank, world, "fsdp_uneven")


def _test_torchtitan_strided_and_row_slots(rank: int, world: int, device: torch.device):
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("fsdp", "tp"))
    torch.manual_seed(22)
    ref_col = torch.randn(8, 16, dtype=torch.bfloat16, device=device)
    ref_row = torch.randn(5, 7, dtype=torch.bfloat16, device=device)
    ref_moe = torch.randn(4, 6, 8, dtype=torch.bfloat16, device=device)
    ref_partial = torch.randn(4, 8, dtype=torch.bfloat16, device=device)

    dt_col = distribute_tensor(ref_col, mesh, [_StridedShard(0, split_factor=2), Shard(0)])
    dt_row = distribute_tensor(ref_row, mesh, [Shard(0), Shard(1)])
    dt_moe = distribute_tensor(ref_moe, mesh, [Shard(0), Shard(2)])
    # Partial sum: split ref_partial evenly across all 4 ranks so sum == ref_partial
    partial_local = ref_partial / float(world)
    spec_partial = ShardSpec(full_shape=(4, 8), mesh=mesh, placements=(Partial(), Partial()))

    moe_spec = ShardSpec.from_param(dt_moe)
    moe_spec.hf_slots = [(f"model.layers.0.mlp.experts.{e}.gate_proj.weight", (6, 8)) for e in range(4)]

    entries = [
        ("q_proj.weight", dt_col.to_local().reshape(-1), ShardSpec.from_param(dt_col)),
        ("o_proj.weight", dt_row.to_local().reshape(-1), ShardSpec.from_param(dt_row)),
        ("layers.0.moe.experts.w1", dt_moe.to_local().reshape(-1), moe_spec),
        ("partial.weight", partial_local.reshape(-1), spec_partial),
    ]
    src = ShardSpecHFShardSource(_ScriptedEngine(entries))
    shards = [(n, v.clone(), m) for n, v, m in src.iter_shards()]

    by_name = {n: m for n, _, m in shards}
    # Col-parallel _StridedShard must be zero-gather local box of 2 rows
    assert by_name["q_proj.weight"].local_shape == (2, 16)
    # Partial must fall back to full_tensor()
    assert by_name["partial.weight"].is_full
    # Partial tolerance check (bf16 division/sum): compare partial separately
    partial_view = next(v for n, v, _ in shards if n == "partial.weight")
    assert torch.allclose(partial_view.float(), ref_partial.float(), atol=5e-2, rtol=5e-2)

    expected = {"q_proj.weight": ref_col, "o_proj.weight": ref_row}
    for e in range(4):
        expected[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = ref_moe[e]
    non_partial = [(n, v, m) for n, v, m in shards if n != "partial.weight"]
    _verify_coverage(non_partial, expected, rank, world, "torchtitan_2d")


def _test_veomni_hsdp_plus_ep(rank: int, world: int, device: torch.device):
    mesh_hsdp = init_device_mesh("cuda", (2, 2), mesh_dim_names=("ddp", "fsdp"))
    ddp_coord = mesh_hsdp.get_coordinate()[0]
    torch.manual_seed(33)
    ref_dense = torch.randn(5, 8, dtype=torch.bfloat16, device=device)
    ref_v5 = torch.randn(8, 8, 6, dtype=torch.bfloat16, device=device)
    ref_oss = torch.randn(8, 6, 8, dtype=torch.bfloat16, device=device)
    ref_cut = torch.randn(4, 8, 6, dtype=torch.bfloat16, device=device)

    dt_dense = distribute_tensor(ref_dense, mesh_hsdp, [Replicate(), Shard(0)])

    # EP=4: every rank holds 2 whole experts (even ddp_coord=1!)
    ep_start = rank * 2
    v5_name = "model.layers.0.mlp.experts.gate_up_proj"
    v5_slots = []
    for e in range(8):
        v5_slots.append((f"model.layers.0.mlp.experts.{e}.gate_proj.weight", (4, 6)))
        v5_slots.append((f"model.layers.0.mlp.experts.{e}.up_proj.weight", (4, 6)))
    v5_spec = ShardSpec(
        full_shape=(8, 8, 6),
        place=BlockPlacement((2, 8, 6), (ep_start, 0, 0), (8, 8, 6)),
        gather_group=dist.group.WORLD,
        contributes=True,
        to_hf_chunk=lambda start, seg: [],
        hf_slots=v5_slots,
    )

    oss_name = "model.layers.1.mlp.experts.gate_up_proj"
    oss_slots = [(f"model.layers.1.mlp.experts.{e}.gate_up_proj", (6, 8)) for e in range(8)]
    oss_spec = ShardSpec(
        full_shape=(8, 6, 8),
        place=BlockPlacement((2, 6, 8), (ep_start, 0, 0), (8, 6, 8)),
        gather_group=dist.group.WORLD,
        contributes=True,
        to_hf_chunk=lambda start, seg: [
            (f"model.layers.1.mlp.experts.{start + i}.gate_up_proj", seg[i]) for i in range(seg.shape[0])
        ],
        hf_slots=oss_slots,
    )

    # Explicit BlockPlacement cut on dim 1 (2x2 grid over experts x rows): forces gather_group fallback
    r_e, r_i = divmod(rank, 2)
    cut_local = ref_cut[r_e * 2 : (r_e + 1) * 2, r_i * 4 : (r_i + 1) * 4, :].contiguous()
    cut_name = "model.layers.2.mlp.experts.down_proj"
    cut_slots = [(f"model.layers.2.mlp.experts.{e}.down_proj", (8, 6)) for e in range(4)]
    cut_spec = ShardSpec(
        full_shape=(4, 8, 6),
        place=BlockPlacement((2, 4, 6), (r_e * 2, r_i * 4, 0), (4, 8, 6)),
        gather_group=dist.group.WORLD,
        contributes=True,
        to_hf_chunk=lambda start, seg: [
            (f"model.layers.2.mlp.experts.{start + i}.down_proj", seg[i]) for i in range(seg.shape[0])
        ],
        hf_slots=cut_slots,
    )

    entries = [
        ("dense.weight", dt_dense.to_local().reshape(-1), ShardSpec.from_param(dt_dense)),
        (v5_name, ref_v5[ep_start : ep_start + 2].reshape(-1), v5_spec),
        (oss_name, ref_oss[ep_start : ep_start + 2].reshape(-1), oss_spec),
        (cut_name, cut_local.reshape(-1), cut_spec),
    ]
    src = ShardSpecHFShardSource(_ScriptedEngine(entries))
    src.plan()
    # Every rank ships its own experts, so sender_index is set even when ddp_coord == 1!
    assert src.sender_index == rank
    shards = [(n, v.clone(), m) for n, v, m in src.iter_shards()]
    names = {n for n, _, _ in shards}
    if ddp_coord == 1:
        assert "dense.weight" not in names, "ddp=1 rank must not ship HSDP dense replica"
    else:
        assert "dense.weight" in names
    assert v5_name in names

    expected = {"dense.weight": ref_dense, v5_name: ref_v5}
    for e in range(8):
        expected[f"model.layers.1.mlp.experts.{e}.gate_up_proj"] = ref_oss[e]
    for e in range(4):
        expected[f"model.layers.2.mlp.experts.{e}.down_proj"] = ref_cut[e]
    _verify_coverage(shards, expected, rank, world, "veomni_hsdp_ep")


def main():
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4, f"expected 4 ranks, got {world}"
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    _test_fsdp_uneven_and_empty(rank, world, device)
    _test_torchtitan_strided_and_row_slots(rank, world, device)
    _test_veomni_hsdp_plus_ep(rank, world, device)

    dist.barrier()
    if rank == 0:
        print("SHARDSPEC HF SHARD SOURCE 4-GPU SUITE PASSED")
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if dist.is_initialized():
            dist.destroy_process_group()
        raise
