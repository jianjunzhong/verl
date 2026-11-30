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
"""Stacked experts on the wire, per-expert names on arrival.

transformers v5 keeps a layer's experts stacked -- ``gate_up_proj [E, 2I, H]`` and ``down_proj
[E, H, I]`` -- while inference loaders name them one by one. Stacking is load-bearing under the
canonical layout, not an optimisation: the descriptor count scales with tensor count, so a layer
must be two tensors rather than ``3E``.

* ``gate_up_proj`` travels described as ``[2E, I, H]`` (row ``2e`` is expert ``e``'s
  ``gate_proj``, ``2e + 1`` its ``up_proj``): the same memory, and it lets a reader ask for one
  projection of one expert.
* ``down_proj`` is cut by rollout TP on its last dim, so the canonical layout stores it with its
  last two dims swapped, as it does a 2-D ``down_proj``.
* A reader's per-expert boxes fold into one box of the stacked tensor whenever the experts it
  keeps are a contiguous run cut alike, which is what EP and TP produce. An EP rank therefore
  reads one range per (layer tensor, publisher) and never an expert it does not own.
"""

from __future__ import annotations

import re
from typing import Mapping, Optional, Sequence

from verl.workers.engine.hf_shard import Box, HFShardMeta

__all__ = [
    "SKIP",
    "WHOLE",
    "expand_shapes",
    "expert_names",
    "split_gate_up",
    "stacked_box",
    "stacked_kind",
    "unstack",
]

WHOLE = object()
"""No box: the reader takes the whole tensor and slices it itself."""
SKIP = None
"""``boxes[name] = SKIP``: the reader does not load this name at all (an expert another EP rank owns,
a tied ``lm_head``), so nothing of it is read."""

_STACKED = re.compile(r"^(?P<prefix>.+)\.mlp\.experts\.(?P<kind>gate_up_proj|down_proj)(?:\.(?P<key>\w+))?$")


def stacked_kind(name: str) -> Optional[tuple[str, str, str]]:
    """``(layer prefix, "gate_up_proj" | "down_proj", key)`` of a stacked expert name, else None.

    ``key`` is ``"weight"``, or a quantized output such as ``"weight_scale"``.
    """
    match = _STACKED.match(name)
    return (match["prefix"], match["kind"], match["key"] or "weight") if match else None


def is_stacked(name: str, shape: Sequence[int]) -> bool:
    return len(shape) == 3 and stacked_kind(name) is not None


def _rows_per_expert(kind: str) -> int:
    return 2 if kind == "gate_up_proj" else 1


def expert_names(prefix: str, kind: str, expert: int, key: str = "weight") -> list[str]:
    """The per-expert names a stacked tensor's rows stand for, in row order."""
    base = f"{prefix}.mlp.experts.{expert}."
    if kind == "gate_up_proj":
        return [f"{base}gate_proj.{key}", f"{base}up_proj.{key}"]
    return [f"{base}down_proj.{key}"]


def split_gate_up(meta: HFShardMeta) -> Optional[HFShardMeta]:
    """``[E, 2I, H]`` stacked gate/up described as ``[2E, I, H]``, or None if it is not one.

    Only a box holding whole experts (cut on dim 0 only) can be re-described this way.
    """
    kind = stacked_kind(meta.name)
    if kind is None or kind[1] != "gate_up_proj" or len(meta.global_shape) != 3:
        return None
    if meta.global_shape[1] % 2:
        return None
    rows, inner = meta.global_shape[1], meta.global_shape[2]
    if tuple(meta.offset[1:]) != (0, 0) or tuple(meta.local_shape[1:]) != (rows, inner):
        return None
    return HFShardMeta(
        meta.name,
        (2 * meta.global_shape[0], rows // 2, inner),
        meta.dtype,
        (2 * meta.offset[0], 0, 0),
        (2 * meta.local_shape[0], rows // 2, inner),
    )


def stacked_box(name: str, global_shape: Sequence[int], boxes: Mapping[str, Optional[Box]]):
    """What a reader wants of a stacked tensor, read off its per-expert boxes.

    Returns a box when the experts it keeps are a contiguous run cut alike, :data:`SKIP` when it
    keeps none of them, and :data:`WHOLE` otherwise -- including when it named no expert of this
    tensor at all, which means it does not know about experts and slices for itself.

    An expert the reader keeps but named no box of counts as its whole per-expert tensor, which
    is what pure expert parallelism looks like: nothing is cut inside an expert, so a loader
    copies it whole and reports no box, and the run of kept experts is still one box of the stack.
    """
    kind = stacked_kind(name)
    if kind is None or len(global_shape) != 3:
        return WHOLE
    prefix, projection, key = kind
    rest = tuple(global_shape[1:])
    whole_expert = ((0,) * len(rest), rest)
    inner, experts, named = None, [], False
    for expert in range(global_shape[0] // _rows_per_expert(projection)):
        names = expert_names(prefix, projection, expert, key)
        wanted = [boxes.get(n, WHOLE) for n in names]
        named |= any(box is not WHOLE for box in wanted)
        if all(box is SKIP for box in wanted):
            continue
        for box in wanted:
            if box is SKIP:  # half an expert: let the reader slice the stack itself
                return WHOLE
            normalized = whole_expert if box is WHOLE else (tuple(box[0]), tuple(box[1]))
            if inner is None:
                inner = normalized
            elif normalized != inner:
                return WHOLE
        experts.append(expert)
    if not named:
        return WHOLE
    if not experts:
        return SKIP
    if experts != list(range(experts[0], experts[-1] + 1)):
        return WHOLE
    rows = _rows_per_expert(projection)
    return (experts[0] * rows, *inner[0]), (len(experts) * rows, *inner[1])


def unstack(name: str, offset: Sequence[int], shape: Sequence[int]) -> list[tuple[str, Box]]:
    """``(per-expert name, box in that expert's tensor)`` per row of a box of a stacked tensor."""
    prefix, projection, key = stacked_kind(name)
    rows = _rows_per_expert(projection)
    out = []
    for row in range(shape[0]):
        expert, part = divmod(offset[0] + row, rows)
        out.append((expert_names(prefix, projection, expert, key)[part], (tuple(offset[1:]), tuple(shape[1:]))))
    return out


def expand_shapes(shapes: Mapping[str, Sequence[int]]) -> dict[str, tuple[int, ...]]:
    """The names a loader knows, from the names on the wire: stacked tensors become per-expert ones.

    Raises if a layer's stacked experts are not in the v5 layout: gpt_oss keeps ``gate_up_proj``
    as ``[E, H, 2I]`` with gate and up interleaved, which unstacking would turn into per-expert
    tensors no loader asks for -- a weight sync that silently changes nothing.
    """
    for name, shape in shapes.items():
        kind = stacked_kind(name) if len(shape) == 3 else None
        if kind is None or kind[1] != "gate_up_proj" or kind[2] != "weight":
            continue
        down = shapes.get(f"{kind[0]}.mlp.experts.down_proj{'' if name.endswith('_proj') else '.weight'}")
        if down is None or len(down) != 3:
            continue
        # On the wire gate_up_proj is [2E, I, H]; down_proj is [E, H, I].
        if (shape[0], shape[1], shape[2]) != (2 * down[0], down[2], down[1]):
            raise ValueError(
                f"{name} {tuple(shape)} does not pair with down_proj {tuple(down)} as stacked experts "
                f"[E, 2I, H] and [E, H, I] do; sharded_pull cannot unstack this layout (e.g. gpt_oss)"
            )
    out = {}
    for name, shape in shapes.items():
        if not is_stacked(name, shape):
            out[name] = tuple(shape)
            continue
        prefix, projection, key = stacked_kind(name)
        for expert in range(shape[0] // _rows_per_expert(projection)):
            for expert_name in expert_names(prefix, projection, expert, key):
                out[expert_name] = tuple(shape[1:])
    return out


def expand_metas(metas: Mapping[str, tuple[Sequence[int], object]]) -> dict[str, tuple[tuple[int, ...], object]]:
    """Like :func:`expand_shapes`, preserving each tensor's dtype alongside its expanded shape."""
    expanded_shapes = expand_shapes({name: shape for name, (shape, _) in metas.items()})
    out = {}
    for name, (shape, dtype) in metas.items():
        if not is_stacked(name, shape):
            out[name] = (expanded_shapes[name], dtype)
            continue
        prefix, projection, key = stacked_kind(name)
        for expert in range(shape[0] // _rows_per_expert(projection)):
            for expert_name in expert_names(prefix, projection, expert, key):
                out[expert_name] = (expanded_shapes[expert_name], dtype)
    return out
