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
"""``LocalShardQuantizer``: quantizing each trainer rank's own piece and placing every output at
its box is bitwise the quantization of the full tensor. One GPU, no communication.

The last test is the measurement the design owes: quantizing on the trainer multiplies the number
of tensors, and under the canonical layout the descriptor count follows the tensor count, so the
pinned slab and the pack time it saves have to be weighed against the descriptors it adds.

    pytest -s tests/checkpoint_engine/test_sharded_pull_quant_on_gpu.py
    VERL_TEST_MODEL=~/models/Qwen/Qwen3-8B pytest -s -k cost tests/checkpoint_engine/...
"""

import asyncio
import glob
import json
import os
import struct
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("compressed_tensors")

from verl.checkpoint_engine.sharded_pull import SnapshotPublisher, WeightSnapshotRegistry, moe  # noqa: E402
from verl.checkpoint_engine.sharded_pull.layout import build_read_plan, build_slab_layout, is_column_major  # noqa: E402
from verl.plugin.platform.p2p.loopback import LoopbackEngine  # noqa: E402
from verl.workers.engine.hf_shard import HFShardMeta  # noqa: E402
from verl.workers.engine.hf_shard_quant import LocalShardQuantizer  # noqa: E402

# (linear, moe) presets; MXFP4 and NVFP4 are routed-expert only
SCHEMES = [("FP8_BLOCK", "FP8_BLOCK"), ("MXFP8", "MXFP8"), ("MXFP8", "MXFP4"), (None, "NVFP4")]
LAYER = "model.layers.0"
Q_PROJ = f"{LAYER}.self_attn.q_proj.weight"
GATE_UP = f"{LAYER}.mlp.experts.gate_up_proj"
DOWN = f"{LAYER}.mlp.experts.down_proj"


def _quantizer(linear, moe_scheme):
    from verl.utils.qat import dispatch_rollout_weight_quantizer
    from verl.workers.config.rollout import RolloutQuantizationConfig

    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"), local_path=None)
    rollout = SimpleNamespace(name="vllm", quantization=RolloutQuantizationConfig(linear=linear, moe=moe_scheme))
    return dispatch_rollout_weight_quantizer(model_config=model_config, rollout_config=rollout)


def _pieces(name, full, dim, count):
    """`count` even pieces of `full` on `dim` (None: one whole piece), as ``(name, view, meta)``."""
    out = []
    for index in range(1 if dim is None else count):
        offset, size = [0] * full.dim(), list(full.shape)
        if dim is not None:
            size[dim] //= count
            offset[dim] = index * size[dim]
        view = full[tuple(slice(o, o + s) for o, s in zip(offset, size, strict=True))].contiguous()
        out.append((name, view, HFShardMeta(name, tuple(full.shape), full.dtype, tuple(offset), tuple(size))))
    return out


def _bytes(tensor):
    tensor = tensor.contiguous()
    return tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor


def _unstack(name, tensor):
    """A full stacked output under the per-expert names a rollout loader knows."""
    kind = moe.stacked_kind(name)
    if kind is None or tensor.dim() != 3:
        return {name: tensor}
    prefix, projection, key = kind
    out = {}
    for expert in range(tensor.shape[0]):
        parts = [tensor[expert]] if projection == "down_proj" else list(tensor[expert].chunk(2))
        out.update(zip(moe.expert_names(prefix, projection, expert, key), parts, strict=True))
    return out


def _assemble(outputs):
    """``name -> full tensor`` from every rank's ``(name, tensor, meta)``, as a reader would."""
    full = {}
    for name, tensor, meta in outputs:
        assert tuple(tensor.shape) == tuple(meta.local_shape) and tensor.dtype == meta.dtype, (name, tensor.shape)
        buffer = full.setdefault(name, torch.zeros(meta.global_shape, dtype=_bytes(tensor).dtype, device=tensor.device))
        buffer[tuple(slice(o, o + s) for o, s in zip(meta.offset, meta.local_shape, strict=True))] = _bytes(tensor)
    out = {}
    for name, tensor in full.items():
        out.update(_unstack(name, tensor))
    return out


def _check(got, reference):
    reference = {name: _bytes(tensor) for name, tensor in reference}
    assert sorted(got) == sorted(reference)
    for name, tensor in reference.items():
        assert torch.equal(got[name], tensor), name


@pytest.mark.parametrize("linear, moe_scheme", SCHEMES)
@pytest.mark.parametrize("dim", [None, 0, 1])
def test_dense_pieces_quantize_locally(linear, moe_scheme, dim):
    quantizer = _quantizer(linear, moe_scheme)
    local = LocalShardQuantizer(quantizer)
    weight = torch.randn(512, 1024, dtype=torch.bfloat16, device="cuda")
    pieces = _pieces(Q_PROJ, weight, dim, 4)  # 128-row or 256-column pieces
    assert all(local.aligned(n, m.global_shape, m.offset, m.local_shape) for n, _v, m in pieces)
    _check(_assemble([out for piece in pieces for out in local([piece])]), quantizer([(Q_PROJ, weight)]))


def _experts(count, inter, hidden):
    torch.manual_seed(0)
    per, shapes = {}, {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}
    for expert in range(count):
        for projection, shape in shapes.items():
            name = f"{LAYER}.mlp.experts.{expert}.{projection}.weight"
            per[name] = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    gate_up = torch.stack(
        [
            torch.cat(
                [per[f"{LAYER}.mlp.experts.{e}.gate_proj.weight"], per[f"{LAYER}.mlp.experts.{e}.up_proj.weight"]]
            )
            for e in range(count)
        ]
    )
    down = torch.stack([per[f"{LAYER}.mlp.experts.{e}.down_proj.weight"] for e in range(count)])
    return per, gate_up, down


@pytest.mark.parametrize("linear, moe_scheme", SCHEMES)
@pytest.mark.parametrize("etp", [False, True])
def test_stacked_expert_pieces_stay_stacked(linear, moe_scheme, etp):
    """EP cuts the expert dim of both tensors; ETP cuts the intermediate dim of down_proj, which
    is still one dense box of the HF packed tensor (gate_up's is not, so it is gathered)."""
    quantizer = _quantizer(linear, moe_scheme)
    local = LocalShardQuantizer(quantizer)
    per, gate_up, down = _experts(4, 256, 512)
    pieces = _pieces(GATE_UP, gate_up, 0, 2) + _pieces(DOWN, down, 2 if etp else 0, 2)
    if moe_scheme == "NVFP4" and etp:
        # One global scale per expert, so an ETP piece of down_proj cannot be quantized alone.
        assert not local.aligned(DOWN, (4, 512, 256), (0, 0, 128), (4, 512, 128))
        return
    outputs = [out for piece in pieces for out in local([piece])]
    if moe_scheme != "NVFP4":
        # One stacked tensor per output, not one per expert: the descriptor count follows the
        # tensor count, so an MoE layer has to stay two tensors however it is quantized.
        assert all(moe.stacked_kind(name) for name, _t, _m in outputs), [name for name, _t, _m in outputs]
    _check(_assemble(outputs), quantizer(per.items()))


def test_a_cut_that_splits_blocks_is_not_aligned():
    fp8 = LocalShardQuantizer(_quantizer("FP8_BLOCK", "FP8_BLOCK"))
    mx = LocalShardQuantizer(_quantizer("MXFP8", "MXFP8"))
    # 192-row pieces cut 128-row FP8 blocks; MXFP8 groups are 1 x 32
    assert not fp8.aligned(Q_PROJ, (384, 1024), (192, 0), (192, 1024))
    assert mx.aligned(Q_PROJ, (384, 1024), (192, 0), (192, 1024))
    assert not mx.aligned(Q_PROJ, (128, 96), (0, 48), (128, 48))
    # the end of the tensor may hold a partial block
    assert fp8.aligned(Q_PROJ, (320, 1024), (256, 0), (64, 1024))
    # a name the quantizer passes through is always local
    assert fp8.aligned("model.norm.weight", (1024,), (512,), (512,))
    # gate and up share dim 1 of the HF packed tensor, so a piece cutting it has neither whole
    assert fp8.aligned(GATE_UP, (4, 512, 256), (2, 0, 0), (2, 512, 256))
    assert not fp8.aligned(GATE_UP, (4, 512, 256), (0, 0, 0), (4, 256, 256))


# -- what it costs ---------------------------------------------------------------------------


def _headers(path):
    """``{hf_name: shape}`` from the safetensors headers, without reading a byte of data."""
    shapes = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(file, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        for name, entry in header.items():
            if name != "__metadata__" and entry["dtype"] != "BOOL":
                shapes[name] = tuple(entry["shape"])
    return shapes


def _bands(shapes, rank, world, device=None):
    """Rank's dim-0 band of every tensor, as FSDP2 holds it; whole when it does not split evenly."""
    out = []
    for name, shape in shapes.items():
        rows = shape[0]
        step = rows // world
        if rows % world or len(shape) == 1:
            offset, size = (0,) * len(shape), tuple(shape)
        else:
            offset = (rank * step,) + (0,) * (len(shape) - 1)
            size = (step, *shape[1:])
        tensor = torch.empty(0) if device is None else torch.randn(size, dtype=torch.bfloat16, device=device)
        out.append((name, tensor, HFShardMeta(name, tuple(shape), torch.bfloat16, offset, size)))
    return out


def _tp_boxes(pieces, width):
    """What a vLLM TP rank 0 of `width` asks for: dim 0, or dim 1 of a row-parallel tensor."""
    boxes = {}
    for _name, _tensor, meta in pieces:
        shape = meta.global_shape
        if len(shape) < 2:
            continue
        dim = 1 if is_column_major(meta.name, shape) else 0
        if shape[dim] % width:
            continue
        size = list(shape)
        size[dim] //= width
        boxes[meta.name] = ((0,) * len(shape), tuple(size))
    return boxes


def _descriptors(layouts, boxes):
    return sum(len(build_read_plan(layout, rank, boxes).ranges) for rank, layout in enumerate(layouts))


@pytest.mark.parametrize("scheme", [None, "FP8_BLOCK", "MXFP8"])
def test_cost_of_quantizing_on_the_trainer(scheme, publishers=4, readers=4):
    """Pack one rank's slab bf16 and quantized, at a real model's shapes, and count what each
    costs the trainer (pinned bytes, blocking D2H) and the reader (descriptors)."""
    path = os.path.expanduser(os.getenv("VERL_TEST_MODEL", "~/models/Qwen/Qwen3-0.6B"))
    if not os.path.isdir(path):
        pytest.skip(f"needs a model at {path}")
    shapes = _headers(path)
    quantizer = None if scheme is None else LocalShardQuantizer(_quantizer(scheme, scheme))

    def pieces(rank):
        band = _bands(shapes, rank, publishers, "cuda")
        return band if quantizer is None else quantizer(band)

    async def run():
        registry = WeightSnapshotRegistry()
        publisher = SnapshotPublisher(
            registry,
            rank=0,
            world_size=publishers,
            num_slots=1,
            rollout_dtype=None,
            engine_factory=lambda role, **_: LoopbackEngine(role=role),
        )
        try:
            local = pieces(0)
            await publisher.publish(local, version=1)
            torch.cuda.synchronize()
            await publisher.publish(local, version=2)  # steady state: no allocation, no staging
            boxes = _tp_boxes(local, readers)
            layouts = [build_slab_layout([meta for _n, _t, meta in local])]
            del local
            torch.cuda.empty_cache()
            # The other publishers hold the same tensors one band down; one rank at a time, since
            # a 70 GiB model's bands do not fit on one device together.
            for rank in range(1, publishers):
                layouts.append(build_slab_layout([meta for _n, _t, meta in pieces(rank)]))
                torch.cuda.empty_cache()
            print(
                f"\n{scheme or 'bf16':>9}: {len(publisher.layout.segments):>5} tensors  "
                f"slab {publisher.layout.total_bytes / 2**30:6.3f} "
                f"GiB  pack {publisher.pack_seconds * 1e3:7.1f} ms  "
                f"{publisher.layout.total_bytes / publisher.pack_seconds / 2**30:5.1f} GiB/s  "
                f"{_descriptors(layouts, boxes):>6} descriptors/reader"
            )
        finally:
            publisher.close()

    asyncio.run(run())
