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
"""FSDP2 HF shard source vs ``full_tensor()``, bitwise.

Every rank exports its local HF shards through
:class:`verl.workers.engine.hf_shard.ShardSpecHFShardSource` (via
:meth:`verl.workers.engine.fsdp.transformer_impl.FSDPEngine.get_hf_shard_source`) and checks each
one against the same box of the full tensor. Rank 0 also checks that the senders' boxes cover every
HF tensor, that uneven rows (e.g. 1001-row ``embed_tokens``) export locally without all-gather, and
that under HSDP only the ranks at replicate coordinate 0 send.

    torchrun --nproc_per_node=2 tests/special_distributed/test_fsdp_hf_shard_source.py
    REPLICATE=2 torchrun --nproc_per_node=4 tests/special_distributed/test_fsdp_hf_shard_source.py
"""

import os
import pathlib
import sys

import torch
import torch.distributed as dist

REPLICATE = int(os.environ.get("REPLICATE", "1"))


def _tiny_qwen3(rank: int) -> str:
    from transformers import AutoConfig

    path = "/tmp/tiny_qwen3_fsdp_hf_shard_source"
    if rank == 0 and not pathlib.Path(path, "model.safetensors").exists():
        from transformers import AutoModelForCausalLM

        cfg = AutoConfig.for_model(
            "qwen3",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            # 1001 rows do not split evenly over 2 or 4 ranks: that tensor must be gathered
            vocab_size=1001,
            max_position_embeddings=256,
            tie_word_embeddings=False,
        )
        cfg.architectures = ["Qwen3ForCausalLM"]
        AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(path, safe_serialization=True)
    dist.barrier()
    return path


class _Engine:
    """Minimal FSDPEngine stub delegating to FSDPEngine's shard export and HF shard source."""

    def __init__(self, module):
        self.module = module
        self._is_lora = False
        self._uses_fsdp2_cpu_offload_policy = False
        self._is_offload_param = False

    def get_per_tensor_param_shard(self, meta_only: bool = False, **kwargs):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

        return FSDPEngine.get_per_tensor_param_shard(self, meta_only=meta_only, **kwargs)

    def get_hf_shard_source(self):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

        return FSDPEngine.get_hf_shard_source(self)


def main():
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from transformers import AutoModelForCausalLM

    path = _tiny_qwen3(rank)
    ref = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda()
    full = {n: t.detach().clone() for n, t in ref.state_dict().items()}
    if REPLICATE > 1:
        mesh = init_device_mesh("cuda", (REPLICATE, world // REPLICATE), mesh_dim_names=("ddp", "fsdp"))
    else:
        mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("fsdp",))
    for layer in ref.model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(ref, mesh=mesh)

    from verl.workers.engine.hf_shard import HFShardSource, ShardSpecHFShardSource

    source = _Engine(ref).get_hf_shard_source()
    assert isinstance(source, HFShardSource) and isinstance(source, ShardSpecHFShardSource)
    shards = [(n, v.clone(), m) for n, v, m in source.iter_shards()]

    failures, counts = [], {"R": 0, "S0": 0, "S1": 0}
    expect_sender = REPLICATE == 1 or mesh.get_coordinate()[0] == 0
    if (source.sender_index is not None) != expect_sender:
        failures.append(f"sender_index {source.sender_index}, expected a sender: {expect_sender}")
    for name, view, meta in shards:
        t = full[name]
        box = t[tuple(slice(o, o + n) for o, n in zip(meta.offset, meta.local_shape, strict=True))]
        if not torch.equal(box.view(torch.int16), view.view(torch.int16)):
            failures.append(f"{name}: bitwise mismatch")
        d = meta.shard_dim()
        counts["R" if d is None else f"S{d}"] += 1
    if shards and "model.embed_tokens.weight" in dict((n, m) for n, _, m in shards):
        meta = next(m for n, _, m in shards if n == "model.embed_tokens.weight")
        if world // REPLICATE > 1 and (meta.is_full or meta.shard_dim() != 0):
            failures.append(f"embed_tokens (uneven rows) should export locally on dim 0, got {meta}")

    every: list = [None] * world
    dist.all_gather_object(every, [(n, m.offset, m.local_shape) for n, _, m in shards])
    if rank == 0:
        covered: dict = {}
        for boxes in every:
            for n, off, size in boxes:
                covered.setdefault(n, set()).add((tuple(off), tuple(size)))
        for n, t in full.items():
            area = sum(torch.Size(size).numel() for _, size in covered.get(n, ()))
            if area != t.numel():
                failures.append(f"{n}: sender boxes cover {area} of {t.numel()} elements")

    all_fail: list = [None] * world
    dist.all_gather_object(all_fail, failures)
    if rank == 0:
        flat = [f for fs in all_fail for f in fs]
        for f in flat[:20]:
            print("FAIL:", f)
        print(f"FSDP HF SHARD SOURCE [world={world} replicate={REPLICATE}]: rank0 {len(shards)} shards {counts}")
        print("FSDP HF SHARD SOURCE PASSED" if not flat else "FSDP HF SHARD SOURCE FAILED")
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and any(all_fail):
        sys.exit(1)


if __name__ == "__main__":
    main()
