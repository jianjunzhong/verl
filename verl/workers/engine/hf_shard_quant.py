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
"""Trainer-side rollout quantization of local HF shards, for the pull checkpoint engines.

verl's rollout weight quantizers (:func:`verl.utils.qat.dispatch_rollout_weight_quantizer`) turn
full HF tensors into the rollout's ``(weight, scale, ...)`` tensors. :class:`LocalShardQuantizer`
runs the same quantizer on each rank's own piece and derives the box of every output from the
weight's box, so each output is bitwise the slice of quantizing the full tensor -- provided that

* every cut of the piece falls on a quantization block boundary (or the end of the tensor), and
* outputs not shaped like the weight (per-tensor global scales) come from an uncut weight.

:meth:`LocalShardQuantizer.aligned` tells a shard source which pieces break that, so it gathers
those tensors and quantizes them whole. Block factors are learned once per name by quantizing a
probe tensor, which is also how a name the quantizer passes through is recognised.

Quantizing here helps three times over: the D2H, which is the trainer's only blocking cost, the
wire, and the pinned host slab all shrink with the bytes, and the slab is the design's real
scaling limit. It costs descriptors, though -- under the canonical layout the count scales with
tensor count, and a weight becomes two or three tensors -- which is what the measurement in
``tests/checkpoint_engine/test_sharded_pull_quant_on_gpu.py`` is for.

Stacked experts stay stacked: the quantizer's packed-expert path returns one output per expert,
and they are restacked into the HF packed layout so a quantized MoE layer still travels as two
tensors rather than ``3E``. A scheme whose outputs include one scalar per expert (per-token
NVFP4's global scale) has no box inside the stack, so those keep the expert-by-expert path.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator, Optional

import torch

from verl.checkpoint_engine.sharded_pull import moe
from verl.utils.device import get_device_name

from .hf_shard import HFShardMeta

__all__ = ["LocalShardQuantizer"]

Piece = tuple[str, torch.Tensor, HFShardMeta]

_PROBE = 512
_GATE_UP = re.compile(r"^(?P<base>.+\.experts\.\d+)\.(?:gate_proj|up_proj)\.weight$")
_EXPERT_OUT = re.compile(
    r"^(?P<prefix>.+)\.mlp\.experts\.(?P<expert>\d+)\.(?P<projection>gate_proj|up_proj|down_proj)\.(?P<key>\w+)$"
)


class _Cut(ValueError):
    """This piece cuts something the quantizer needs whole."""


def _module(name: str) -> str:
    return name.rsplit(".", 1)[0]


def _group(name: str) -> list[str]:
    """The names a quantizer may need together with `name` (per-token NVFP4 pairs gate and up)."""
    match = _GATE_UP.match(name)
    return [f"{match['base']}.gate_proj.weight", f"{match['base']}.up_proj.weight"] if match else [name]


def _box(factors: Optional[tuple[int, ...]], meta: HFShardMeta):
    """``(global_shape, offset, local_shape)`` of an output with per-dim block `factors` of the
    weight piece `meta`; None for an output not shaped like the weight, ``_Cut`` if it cannot be
    derived from this piece alone."""
    if factors is None:
        if tuple(meta.local_shape) != tuple(meta.global_shape):
            raise _Cut(f"{meta.name}: a per-tensor output needs the whole weight")
        return None
    shape, offset, size = [], [], []
    dims = zip(meta.global_shape, meta.offset, meta.local_shape, factors, strict=True)
    for dim, (total, start, length, block) in enumerate(dims):
        if length != total and (start % block or (length % block and start + length != total)):
            raise _Cut(
                f"{meta.name}: the cut [{start}, {start + length}) of dim {dim} splits {block}-wide quantization blocks"
            )
        shape.append(-(-total // block))
        offset.append(start // block)
        size.append(-(-length // block))
    return tuple(shape), tuple(offset), tuple(size)


def _expert_row(meta: HFShardMeta) -> Optional[HFShardMeta]:
    """The 2-D per-expert piece a stacked expert tensor piece quantizes as, or None if it is not
    one. The same box in every expert, so one is enough to derive every output's."""
    kind = moe.stacked_kind(meta.name)
    if kind is None or len(meta.global_shape) != 3:
        return None
    prefix, projection, key = kind
    name = moe.expert_names(prefix, projection, 0, key)[0]
    if projection == "down_proj":
        return HFShardMeta(name, meta.global_shape[1:], meta.dtype, meta.offset[1:], meta.local_shape[1:])
    if meta.global_shape[1] % 2 or meta.offset[1] or meta.local_shape[1] != meta.global_shape[1]:
        raise _Cut(f"{meta.name}: gate and up share dim 1, so a piece that cuts it has neither whole")
    rows = meta.global_shape[1] // 2
    return HFShardMeta(name, (rows, meta.global_shape[2]), meta.dtype, (0, meta.offset[2]), (rows, meta.local_shape[2]))


def _check(meta: HFShardMeta, tensor: torch.Tensor) -> HFShardMeta:
    if tuple(tensor.shape) != tuple(meta.local_shape):
        raise RuntimeError(
            f"{meta.name}: the quantized piece {tuple(tensor.shape)} does not match its box {meta.local_shape}"
        )
    return meta


class LocalShardQuantizer:
    """Wraps a rollout weight quantizer -- ``Callable[[Iterable[(name, tensor)]], Iterator[...]]``."""

    def __init__(self, quantizer):
        self.quantizer = quantizer
        self._factors: dict[str, dict[str, Optional[tuple[int, ...]]]] = {}
        self._packs: dict[str, bool] = {}

    def factors(self, name: str, ndim: int) -> dict[str, Optional[tuple[int, ...]]]:
        """Output key -> block factor per dim (None: not shaped like the weight) of HF tensor
        `name`, or ``{}`` if the quantizer passes that name through."""
        if name not in self._factors:
            probe = torch.ones((_PROBE,) * ndim, dtype=torch.bfloat16, device=get_device_name())
            module = _module(name)
            outputs = [(n, t) for n, t in self.quantizer([(n, probe) for n in _group(name)]) if _module(n) == module]
            self._factors[name] = (
                {}
                if any(t is probe for _n, t in outputs)
                else {
                    n[len(module) + 1 :]: tuple(_PROBE // s for s in t.shape)
                    if t.dim() == ndim and all(_PROBE % s == 0 for s in t.shape)
                    else None
                    for n, t in outputs
                }
            )
        return self._factors[name]

    def aligned(self, name: str, global_shape, offset, local_shape) -> bool:
        """Whether the piece ``offset + local_shape`` of HF tensor `name` quantizes on its own."""
        meta = HFShardMeta(name, tuple(global_shape), torch.bfloat16, tuple(offset), tuple(local_shape))
        try:
            row = _expert_row(meta) or meta
            for factors in self.factors(row.name, len(row.global_shape)).values():
                _box(factors, row)
        except _Cut:
            return False
        return True

    def _packed(self, name: str) -> bool:
        """Whether the quantizer takes the stacked expert tensor `name` in one call."""
        if name not in self._packs:
            probe = torch.ones(2, 256, 256, dtype=torch.bfloat16, device=get_device_name())
            try:
                outputs = list(self.quantizer([(name, probe)]))
                # An output with one scalar per expert (NVFP4's global scale) has no box inside
                # the stack, so such a scheme keeps the expert-by-expert path.
                self._packs[name] = all(t.dim() >= 2 for _n, t in outputs)
            except (NotImplementedError, ValueError):
                self._packs[name] = False
        return self._packs[name]

    def __call__(self, shards: Iterable[Piece]) -> list[Piece]:
        """Quantize ``(hf_name, local_view, meta)`` pieces into the rollout's tensors and boxes."""
        out, plain = [], []
        for name, tensor, meta in shards:
            if _expert_row(meta) is None:
                plain.append((name, tensor, meta))
            elif self._packed(name):
                out.extend(self._stack(name, tensor, meta))
            else:
                plain.extend(_per_expert(name, tensor, meta))

        todo, feed = {}, []
        for name, tensor, meta in plain:
            if self.factors(name, tensor.dim()):
                todo[_module(name)] = (name, meta)
                feed.append((name, tensor))
            else:
                out.append((name, tensor, meta))
        for name, tensor in self.quantizer(feed):
            module = _module(name)
            source, meta = todo[module]
            out.append(self._piece(name, tensor, meta, self._factors[source][name[len(module) + 1 :]]))
        return out

    def _piece(self, name: str, tensor: torch.Tensor, meta: HFShardMeta, factors) -> Piece:
        tensor = tensor.contiguous()
        box = _box(factors, meta)
        if box is None:  # a per-tensor output, which aligned() only allows from an uncut weight
            shape = tuple(tensor.shape)
            return name, tensor, HFShardMeta(name, shape, tensor.dtype, (0,) * len(shape), shape)
        shape, offset, size = box
        return name, tensor, _check(HFShardMeta(name, shape, tensor.dtype, offset, size), tensor)

    def _stack(self, name: str, tensor: torch.Tensor, meta: HFShardMeta) -> list[Piece]:
        """Quantize a stacked expert piece in one call and restack each output per expert."""
        prefix, projection, _key = moe.stacked_kind(name)
        rows = 2 if projection == "gate_up_proj" else 1
        outputs = [(value, _EXPERT_OUT.match(output)) for output, value in self.quantizer([(name, tensor)])]
        if not outputs or any(match is None or match["prefix"] != prefix for _value, match in outputs):
            return [(name, tensor, meta)]  # passed through, e.g. an ignored module

        experts: dict[str, list[list[Optional[torch.Tensor]]]] = {}
        for value, match in outputs:
            per_key = experts.setdefault(match["key"], [[None] * rows for _ in range(meta.local_shape[0])])
            per_key[int(match["expert"])][match["projection"] == "up_proj"] = value

        row = _expert_row(meta)
        factors = self.factors(row.name, 2)
        out = []
        for key, per_expert in experts.items():
            if any(value is None for values in per_expert for value in values):
                raise RuntimeError(f"{name}: the quantizer returned {key} for only some experts")
            # gate before up, which is how the HF packed layout holds them.
            stacked = torch.stack([torch.cat(values) if rows > 1 else values[0] for values in per_expert])
            box = _box(factors[key], row)
            if box is None:
                raise _Cut(f"{name}: {key} is not shaped like the weight, so it has no box in the stack")
            shape, offset, size = box
            stacked_name = name if key == "weight" else f"{prefix}.mlp.experts.{projection}.{key}"
            stacked_meta = HFShardMeta(
                stacked_name,
                (meta.global_shape[0], rows * shape[0], *shape[1:]),
                stacked.dtype,
                (meta.offset[0], rows * offset[0], *offset[1:]),
                (meta.local_shape[0], rows * size[0], *size[1:]),
            )
            out.append((stacked_name, stacked, _check(stacked_meta, stacked)))
        return out


def _per_expert(name: str, tensor: torch.Tensor, meta: HFShardMeta) -> Iterator[Piece]:
    """A stacked expert piece as per-expert 2-D pieces, for a scheme that cannot pack them."""
    prefix, projection, key = moe.stacked_kind(name)
    row = _expert_row(meta)
    for index in range(meta.local_shape[0]):
        expert = meta.offset[0] + index
        parts = [tensor[index]] if projection == "down_proj" else list(tensor[index].chunk(2))
        for part, part_name in zip(parts, moe.expert_names(prefix, projection, expert, key), strict=True):
            part = part.contiguous()
            yield part_name, part, HFShardMeta(part_name, row.global_shape, part.dtype, row.offset, row.local_shape)
