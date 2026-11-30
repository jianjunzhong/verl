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
"""Backend-neutral HF shard contract and ``ShardSpec`` shard source.

Point-to-point checkpoint engines (``sharded_pull``) consume :class:`HFShardSource` instances that
yield ``(hf_name, local_view, HFShardMeta)``: the view is this rank's dense box of the full HF
tensor.

Every DTensor-based training engine in verl (FSDP2, VeOmni, TorchTitan, Automodel) exports local
shards through the unified :class:`~verl.workers.engine.spec.ShardSpec` contract.
:class:`ShardSpecHFShardSource` consumes that contract as its sole boundary -- never reaching into
backend-private module attributes -- and translates all three ``ShardSpec`` profiles into
``(hf_name, local_view, HFShardMeta)`` pieces:

* **Profile 1 (Identity)** -- ``hf_slots is None and to_hf_chunk is None``: dense / unsharded /
  DTensor parameters (FSDP2, VeOmni dense, TorchTitan dense, Automodel). Supports uneven ``Shard``
  (including empty tail shards) and contiguous ``_StridedShard`` (TorchTitan TP x FSDP2) locally
  with zero all-gather.
* **Profile 2 (Row-Slot Stack)** -- ``hf_slots is not None and to_hf_chunk is None``: stacked
  expert weights where each dim-0 row is one HF tensor (TorchTitan MoE ``w1/w2/w3``). Unpacks
  locally across arbitrary EP x ETP x EFSDP boxes with zero gather.
* **Profile 3 (Dim-0 Converter)** -- ``to_hf_chunk is not None``: VeOmni EP x FSDP expert stacks.
  Standard transformers-v5 stacked layouts (``gate_up_proj [E, 2I, H]`` / ``down_proj [E, H, I]``)
  pass through stacked to preserve 2 tensors/layer; custom layouts (e.g. ``gpt_oss``) run
  ``to_hf_chunk`` locally when only dim 0 is sharded, and fall back to ``gather_group`` only when
  a trailing dim is cut.
"""

from __future__ import annotations

import inspect
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from .spec import BlockPlacement, ShardSpec, _prod, _row_major_strides, _shard_dim

__all__ = [
    "Box",
    "HFShardMeta",
    "HFShardSource",
    "ShardSpecHFShardSource",
    "assign_sender_index",
    "dense_box",
]

Box = tuple[tuple[int, ...], tuple[int, ...]]
"""``(offset, shape)`` of a dense box in a tensor, in row-major order."""


class HFShardSource(ABC):
    """Thin trainer-side shard source contract (symmetric with rollout's ``BoxSource``).

    Concrete sources (:class:`ShardSpecHFShardSource` and
    :class:`~verl.workers.engine.megatron.hf_shard_source.MegatronHFShardSource`) expose
    ``stage``, ``sender_index`` (``None`` if this rank ships nothing), and :meth:`iter_shards`.
    """

    stage: int = 0
    sender_index: Optional[int] = None

    @abstractmethod
    def iter_shards(self) -> Iterator[tuple[str, torch.Tensor, HFShardMeta]]:
        """Yield ``(hf_name, local_view, HFShardMeta)`` for every HF piece this rank ships."""


def assign_sender_index(stage: int, ships: bool) -> Optional[int]:
    """Number the shipping ranks within ``stage`` in global rank order, or ``None`` if not shipping."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        every: list = [None] * dist.get_world_size()
        dist.all_gather_object(every, (stage, ships))
        senders = [r for r, (st, s) in enumerate(every) if st == stage and s]
        return senders.index(dist.get_rank()) if ships else None
    return 0 if ships else None


@dataclass(frozen=True)
class HFShardMeta:
    """Where a local HF shard sits in its full tensor."""

    name: str
    global_shape: tuple[int, ...]
    dtype: torch.dtype
    # start of this rank's box in the full tensor, and the box size (= local view shape)
    offset: tuple[int, ...]
    local_shape: tuple[int, ...]

    @property
    def is_full(self) -> bool:
        return self.local_shape == self.global_shape

    def shard_dim(self) -> Optional[int]:
        """The single dim this box is cut on (``None`` for the full tensor); raises if cut on several."""
        dims = [d for d, (n, g) in enumerate(zip(self.local_shape, self.global_shape, strict=True)) if n != g]
        if not dims:
            return None
        if len(dims) > 1:
            raise ValueError(f"{self.name}: box {self.offset}+{self.local_shape} is cut on dims {dims}")
        return dims[0]


def dense_box(flat_pos: torch.Tensor, shape: tuple[int, ...]) -> Optional[Box]:
    """``(offset, size)`` of the box ``flat_pos`` covers in ``shape``, or ``None`` if the positions
    are not exactly one dense box in ascending row-major order."""
    n = flat_pos.numel()
    if n == 0:
        return None
    coords = torch.stack(torch.unravel_index(flat_pos.long(), tuple(shape)), dim=1)
    lo = coords.min(0).values
    size = coords.max(0).values - lo + 1
    if int(size.prod()) != n:
        return None
    # dense and ascending: every position equals the row-major enumeration of the box
    strides = torch.ones(len(shape), dtype=torch.int64, device=flat_pos.device)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    start = int((lo * strides).sum())
    local = torch.arange(n, device=flat_pos.device)
    expect = torch.zeros(n, dtype=torch.int64, device=flat_pos.device)
    rem = local
    for d in range(len(shape) - 1, -1, -1):
        expect += (rem % size[d]) * strides[d]
        rem = rem // size[d]
    if not torch.equal(flat_pos.long() - start, expect):
        return None
    return tuple(lo.tolist()), tuple(size.tolist())


_STACKED_MOE_RE = re.compile(r"^(?P<prefix>.+)\.mlp\.experts\.(?P<kind>gate_up_proj|down_proj)(?:\.(?P<key>\w+))?$")


def _is_dense_box_dtensor(spec: ShardSpec) -> bool:
    """Whether a DTensor ``ShardSpec`` yields one contiguous dense hyper-rectangle per rank.

    Scans placements right-to-left (innermost mesh dim to outermost) tracking the product
    ``inner[d]`` of shard sizes already applied to tensor dim ``d``:

    * ``Replicate`` is always valid.
    * ``Shard(d)`` is valid; uneven sharding (including empty tail ranks) is valid when ``d`` is
      sharded once, while repeated sharding on ``d`` requires even division.
    * ``_StridedShard(d, split_factor=sf)`` yields a single contiguous dense box iff
      ``sf == inner[d]`` and ``full_shape[d] % (inner[d] * mesh_size) == 0`` (the exact layout
      produced by FSDP2 + TP column parallelism). Any other ``split_factor`` fractures a rank's
      elements into strided segments and must fall back to gather.
    * ``Partial`` or unknown placement types are not dense boxes and fall back to gather.
    """
    if spec.mesh is None:
        return True
    mesh = spec.mesh
    placements = spec.placements
    if placements is None:
        return True
    full_shape = spec.full_shape
    inner: dict[int, int] = {}
    for mesh_dim in range(len(placements) - 1, -1, -1):
        pl = placements[mesh_dim]
        size = int(mesh.size(mesh_dim))
        if isinstance(pl, Replicate):
            continue
        if type(pl) is Shard:
            tdim = int(pl.dim)
            prev = inner.get(tdim, 1)
            if prev > 1 and full_shape[tdim] % (prev * size) != 0:
                return False
            inner[tdim] = prev * size
        elif type(pl).__name__ == "_StridedShard":
            tdim = int(pl.dim)
            sf = int(getattr(pl, "split_factor", 1))
            prev = inner.get(tdim, 1)
            if sf != prev or full_shape[tdim] % (prev * size) != 0:
                return False
            inner[tdim] = prev * size
        else:
            return False
    return True


def _is_dim0_only_sharded(spec: ShardSpec, place: Optional[int | BlockPlacement]) -> bool:
    """Whether ``spec`` cuts at most dim 0 (every trailing dim is whole on every rank).

    Checked rank-identically from ``spec.placements`` when available so fallback decisions never
    diverge across ranks on size-1 trailing dims.
    """
    if spec.place is None and spec.mesh is not None and spec.placements is not None:
        for mesh_dim, pl in enumerate(spec.placements):
            tdim = _shard_dim(pl)
            if tdim is not None and tdim != 0 and int(spec.mesh.size(mesh_dim)) > 1:
                return False
        return True
    if place is None:
        return False
    if isinstance(place, int):
        return place == 0
    return place.is_flat_contiguous and all(int(o) == 0 for o in place.global_offset[1:])


def _is_dense_box(spec: ShardSpec, place: Optional[int | BlockPlacement]) -> bool:
    """Whether every rank can export this parameter locally as a dense box (no collective gather)."""
    if spec.place is not None:
        if isinstance(spec.place, BlockPlacement):
            base_ok = True
        elif isinstance(spec.place, int):
            base_ok = spec.place == 0
        else:
            base_ok = False
    else:
        base_ok = _is_dense_box_dtensor(spec)
    if not base_ok:
        return False
    if spec.to_hf_chunk is not None:
        return _is_dim0_only_sharded(spec, place)
    return True


def _resolve_placement(spec: ShardSpec) -> tuple[Optional[int | BlockPlacement], bool, Optional[dist.ProcessGroup]]:
    """Derive ``(place, contributes, gather_group)`` for this rank without creating new NCCL groups.

    Unlike :func:`~verl.workers.engine.spec.derive_dtensor_placement`, this never calls
    ``dist.new_group`` for multi-dim DTensor sharding (DTensor gathers go through
    ``DTensor.from_local().full_tensor()`` over ``spec.mesh`` directly) and tolerates non-box
    placements (``Partial``, uneven or fractured ``_StridedShard``) by returning ``place=None``
    so the caller cleanly falls back to gather.
    """
    if spec.place is not None:
        return spec.place, bool(spec.contributes), spec.gather_group

    if spec.mesh is None:
        contributes = dist.get_rank() == 0 if (dist.is_available() and dist.is_initialized()) else True
        return 0, contributes, None

    placements = spec.placements or ()
    coord = spec.mesh.get_coordinate()
    contributes = True
    if coord is not None:
        for d, pl in enumerate(placements):
            if isinstance(pl, Replicate) and int(coord[d]) != 0:
                contributes = False
                break

    if not _is_dense_box_dtensor(spec):
        return None, contributes, None

    has_shard = any(_shard_dim(pl) is not None for pl in placements)
    if not has_shard:
        return 0, contributes, None

    local_shape, global_offset = compute_local_shape_and_global_offset(spec.full_shape, spec.mesh, list(placements))
    place = BlockPlacement(
        tuple(int(x) for x in local_shape),
        tuple(int(x) for x in global_offset),
        tuple(int(x) for x in spec.full_shape),
    )
    return place, contributes, None


def _box_of(place: int | BlockPlacement, full_shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(local_shape, global_offset)`` for a resolved local placement."""
    if isinstance(place, BlockPlacement):
        return tuple(int(x) for x in place.local_shape), tuple(int(x) for x in place.global_offset)
    full = tuple(int(x) for x in full_shape)
    return full, (0,) * len(full)


def _non_empty(place: Optional[int | BlockPlacement], full_shape: tuple[int, ...]) -> bool:
    if place is None:
        # Gather fallback produces the full tensor on contributing ranks.
        return 0 not in full_shape
    lshape, _ = _box_of(place, full_shape)
    return 0 not in lshape


def _is_v5_stacked_moe(name: str, spec: ShardSpec) -> bool:
    """True iff ``spec`` matches transformers-v5 stacked MoE (``gate_up_proj [E, 2I, H]`` or
    ``down_proj [E, H, I]``) whose ``to_hf_chunk`` maps straight to per-expert ``.weight`` slots.

    Checked directly against ``spec.hf_slots`` so non-v5 layouts (e.g. ``gpt_oss`` interleaved
    ``gate_up_proj`` without ``.weight``) automatically run ``to_hf_chunk`` instead of passing
    through raw.
    """
    match = _STACKED_MOE_RE.match(name)
    if match is None or len(spec.full_shape) != 3 or not spec.hf_slots:
        return False
    prefix, kind = match["prefix"], match["kind"]
    n_experts = int(spec.full_shape[0])
    if n_experts == 0:
        return False
    if kind == "gate_up_proj":
        if int(spec.full_shape[1]) % 2 != 0 or len(spec.hf_slots) != 2 * n_experts:
            return False
        expected_shape = (int(spec.full_shape[1]) // 2, int(spec.full_shape[2]))
        s0_name, s0_shape = spec.hf_slots[0]
        s1_name, s1_shape = spec.hf_slots[1]
        return (
            s0_name == f"{prefix}.mlp.experts.0.gate_proj.weight"
            and s1_name == f"{prefix}.mlp.experts.0.up_proj.weight"
            and tuple(s0_shape) == expected_shape
            and tuple(s1_shape) == expected_shape
        )
    if len(spec.hf_slots) != n_experts:
        return False
    expected_shape = (int(spec.full_shape[1]), int(spec.full_shape[2]))
    s0_name, s0_shape = spec.hf_slots[0]
    return s0_name == f"{prefix}.mlp.experts.0.down_proj.weight" and tuple(s0_shape) == expected_shape


def _normalize_bf16(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
        return tensor.to(torch.bfloat16)
    return tensor


def _gather_full(
    local_flat: torch.Tensor,
    spec: ShardSpec,
    place: Optional[int | BlockPlacement],
    pg: Optional[dist.ProcessGroup],
) -> torch.Tensor:
    """Reconstruct the full tensor collectively from ``(local_flat, spec)``."""
    full_shape = tuple(int(x) for x in spec.full_shape)
    if spec.place is None and spec.mesh is not None and spec.placements is not None:
        if place is not None:
            lshape, _ = _box_of(place, full_shape)
        elif any(_shard_dim(pl) is not None for pl in spec.placements):
            lshape, _ = compute_local_shape_and_global_offset(full_shape, spec.mesh, list(spec.placements))
            lshape = tuple(int(x) for x in lshape)
        else:
            lshape = full_shape
        local_view = local_flat.reshape(lshape)
        dt = DTensor.from_local(
            local_view,
            spec.mesh,
            spec.placements,
            run_check=False,
            shape=torch.Size(full_shape),
            stride=_row_major_strides(full_shape),
        )
        return _normalize_bf16(dt.full_tensor())

    # Explicit BlockPlacement (e.g. VeOmni EP) or unsharded parameter.
    if pg is None or not (dist.is_available() and dist.is_initialized()) or dist.get_world_size(pg) == 1:
        return _normalize_bf16(local_flat.reshape(full_shape))

    world = dist.get_world_size(pg)
    lshape, goff = _box_of(place if place is not None else 0, full_shape)
    meta_local = (bool(spec.contributes), lshape, goff)
    meta_all: list = [None] * world
    dist.all_gather_object(meta_all, meta_local, group=pg)

    max_numel = max((_prod(ls) for c, ls, _ in meta_all if c), default=0)
    pad = torch.zeros(max_numel, dtype=local_flat.dtype, device=local_flat.device)
    if spec.contributes and local_flat.numel():
        pad[: local_flat.numel()] = local_flat
    gathered = [torch.empty_like(pad) for _ in range(world)]
    dist.all_gather(gathered, pad, group=pg)

    full = torch.empty(full_shape, dtype=local_flat.dtype, device=local_flat.device)
    for (c, ls, off), buf in zip(meta_all, gathered, strict=True):
        if not c or 0 in ls:
            continue
        n = _prod(ls)
        slices = tuple(slice(o, o + s) for o, s in zip(off, ls, strict=True))
        full[slices] = buf[:n].reshape(ls)
    return _normalize_bf16(full)


def _emit_local(
    name: str,
    view: torch.Tensor,
    spec: ShardSpec,
    goff: tuple[int, ...],
    lshape: tuple[int, ...],
) -> Iterator[tuple[str, torch.Tensor, HFShardMeta]]:
    """Translate a local dense box into one or more ``(hf_name, local_view, HFShardMeta)`` pieces."""
    full_shape = tuple(int(x) for x in spec.full_shape)
    view = _normalize_bf16(view)

    # Profile 3: Dim-0 converter (VeOmni EP x FSDP expert stacks)
    if spec.to_hf_chunk is not None:
        if _is_v5_stacked_moe(name, spec):
            # Fast path: keep transformers-v5 stacked layout (2 tensors/layer).
            yield name, view, HFShardMeta(name, full_shape, view.dtype, goff, lshape)
            return
        for hf_name, hf_tensor in spec.to_hf_chunk(int(goff[0]), view):
            hf_tensor = _normalize_bf16(hf_tensor)
            shape = tuple(int(x) for x in hf_tensor.shape)
            yield hf_name, hf_tensor, HFShardMeta(hf_name, shape, hf_tensor.dtype, (0,) * len(shape), shape)
        return

    # Profile 2: Row-slot stack (TorchTitan MoE w1/w2/w3)
    if spec.hf_slots is not None:
        o0 = int(goff[0])
        row_off = tuple(int(x) for x in goff[1:])
        row_lshape = tuple(int(x) for x in lshape[1:])
        for r in range(int(lshape[0])):
            hf_name, slot_shape = spec.hf_slots[o0 + r]
            row_view = view[r]
            slot_full = tuple(int(x) for x in slot_shape)
            yield hf_name, row_view, HFShardMeta(hf_name, slot_full, row_view.dtype, row_off, row_lshape)
        return

    # Profile 1: Identity
    yield name, view, HFShardMeta(name, full_shape, view.dtype, goff, lshape)


def _emit_full(
    name: str,
    full: torch.Tensor,
    spec: ShardSpec,
) -> Iterator[tuple[str, torch.Tensor, HFShardMeta]]:
    """Translate a gathered full tensor into ``(hf_name, full_view, HFShardMeta)`` pieces."""
    full_shape = tuple(int(x) for x in spec.full_shape)
    zero_off = (0,) * len(full_shape)
    yield from _emit_local(name, full.reshape(full_shape), spec, zero_off, full_shape)


def _virtual_rank0_shape(spec: ShardSpec) -> tuple[int, ...]:
    """Local shape of virtual rank 0 for a DTensor ``ShardSpec`` (identical on every rank).

    For uneven ``Shard(d)`` (``torch.chunk`` semantics), every non-empty rank has length
    ``r0 = ceil(full[d] / S_d)`` and offset ``k * r0`` (except possibly the last non-empty rank
    ending at ``full[d]``). Hence every non-empty rank is block-aligned iff virtual rank 0's box
    ``(offset=(0,...), local_shape=r0)`` is block-aligned -- zero collective communication.
    """
    full = tuple(int(x) for x in spec.full_shape)
    if spec.mesh is None or spec.placements is None:
        return full
    cuts: dict[int, int] = {}
    for mesh_dim, pl in enumerate(spec.placements):
        tdim = _shard_dim(pl)
        if tdim is not None:
            cuts[tdim] = cuts.get(tdim, 1) * int(spec.mesh.size(mesh_dim))
    return tuple(full[d] if cuts.get(d, 1) == 1 else (full[d] + cuts[d] - 1) // cuts[d] for d in range(len(full)))


def _quant_aligned_globally(
    quant,
    name: str,
    spec: ShardSpec,
    place: Optional[int | BlockPlacement],
    pg: Optional[dist.ProcessGroup],
) -> bool:
    """Rank-identical check whether local shards of ``name`` align with quantization block boundaries."""
    if quant is None:
        return True
    # Profile 3 (to_hf_chunk) with dim-0-only sharding always keeps every expert whole on trailing dims.
    if spec.to_hf_chunk is not None:
        return True
    full_shape = tuple(int(x) for x in spec.full_shape)
    if spec.place is None and spec.mesh is not None and spec.placements is not None:
        r0 = _virtual_rank0_shape(spec)
        if spec.hf_slots is not None:
            slot_name, slot_shape = spec.hf_slots[0]
            slot_full = tuple(int(x) for x in slot_shape)
            return quant.aligned(slot_name, slot_full, (0,) * len(slot_full), r0[1:])
        return quant.aligned(name, full_shape, (0,) * len(full_shape), r0)
    if place is None or isinstance(place, int):
        return True
    lshape, goff = _box_of(place, full_shape)
    if not spec.contributes or 0 in lshape:
        local_ok = True
    elif spec.hf_slots is not None:
        slot_name, slot_shape = spec.hf_slots[0]
        slot_full = tuple(int(x) for x in slot_shape)
        local_ok = quant.aligned(slot_name, slot_full, goff[1:], lshape[1:])
    else:
        local_ok = quant.aligned(name, full_shape, goff, lshape)
    if pg is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(pg) > 1:
        flags: list = [None] * dist.get_world_size(pg)
        dist.all_gather_object(flags, local_ok, group=pg)
        return all(flags)
    return local_ok


class ShardSpecHFShardSource(HFShardSource):
    """Backend-neutral HF shard source over ``engine.get_per_tensor_param_shard()``.

    Works for FSDP2, VeOmni (FSDP2 + EP + HSDP), TorchTitan (FSDP2 + TP + EP + CP),
    and Automodel without touching backend-private module internals.
    """

    def __init__(self, engine, quantizer=None, stage: int = 0):
        from .hf_shard_quant import LocalShardQuantizer

        self.engine = engine
        self.quant = LocalShardQuantizer(quantizer) if quantizer is not None else None
        self.stage = stage
        self.sender_index: Optional[int] = None
        self._planned = False

    def _iter_raw(self, meta_only: bool):
        fn = self.engine.get_per_tensor_param_shard
        sig = inspect.signature(fn)
        accepts_meta = "meta_only" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        gen, _meta = fn(meta_only=meta_only) if accepts_meta else fn()
        return gen

    def plan(self) -> None:
        """One-time sender discovery (lightweight via ``meta_only=True`` when supported)."""
        ships = False
        for _name, _local, spec in self._iter_raw(meta_only=True):
            place, contributes, _pg = _resolve_placement(spec)
            if contributes and _non_empty(place, spec.full_shape):
                ships = True
        self.sender_index = assign_sender_index(self.stage, ships)
        self._planned = True

    def iter_shards(self) -> Iterator[tuple[str, torch.Tensor, HFShardMeta]]:
        """Yield ``(hf_name, local_view, HFShardMeta)`` in shard-export order (identical on every
        rank). Gather fallbacks are collective over each parameter's mesh / gather group.

        With a rollout quantizer the pieces are quantized here, so what the engine publishes is
        already the rollout's ``(weight, scale, ...)`` tensors at their boxes."""
        if not self._planned:
            self.plan()
        if self.quant is None:
            yield from self._iter_bf16()
        else:
            # Collective in the gathers, so every rank walks all parameters before quantizing.
            yield from self.quant(list(self._iter_bf16()))

    def _iter_bf16(self) -> Iterator[tuple[str, torch.Tensor, HFShardMeta]]:
        for name, local_flat, spec in self._iter_raw(meta_only=False):
            place, contributes, pg = _resolve_placement(spec)
            can_local = _is_dense_box(spec, place) and _quant_aligned_globally(self.quant, name, spec, place, pg)
            if can_local:
                if not contributes:
                    continue
                lshape, goff = _box_of(place, spec.full_shape)
                if 0 in lshape:
                    continue
                view = local_flat.reshape(lshape)
                yield from _emit_local(name, view, spec, goff, lshape)
            else:
                full = _gather_full(local_flat, spec, place, pg)
                if not contributes:
                    continue
                yield from _emit_full(name, full, spec)
