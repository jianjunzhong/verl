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
"""How a publisher orders its slab, and which byte ranges a reader pulls out of it. No I/O here.

Each publisher computes its layout once and stores it in the registry; readers plan their reads
directly from it.

``canonical`` (the default)
    This rank's own boxes, once each, in the order its shard source yields them -- reader
    independent, so the trainer never learns anything about rollout. A tensor that rollout cuts
    on dim 1 (``o_proj``, ``down_proj``) is stored **column-major**, as ``[C, R]``, which turns
    that cut back into one contiguous run for any TP width, including widths the trainer has
    never heard of. The transpose costs 0.7% of the pack and saves 209x the descriptors.

``raw``
    The same order without the transpose. A dim-1 cut is then one descriptor per row: 295,294 of
    them for Qwen3-8B at M=4, N=4, which is what rules it out. Kept because it is the honest
    baseline for the comparison, and it is what a model with no dim-1 cuts would use anyway.

There is deliberately no layout packed by destination (each reader's boxes back to back, one
descriptor per publisher): it makes the trainer depend on the rollout layout, and in a
heterogeneous fleet costs one slab copy per distinct reader layout -- 2.17x the pinned memory and
+92 ms of trainer-blocking D2H when a TP2 replica joins a TP4 one. So a slab is one run of
segments.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Container, Mapping, Optional, Sequence

import torch

from verl.workers.engine.hf_shard import Box, HFShardMeta

from . import moe
from .moe import SKIP, WHOLE

__all__ = [
    "Box",
    "ReadPlan",
    "Segment",
    "SlabLayout",
    "assign_duplicates",
    "box_ranges",
    "build_read_plan",
    "build_slab_layout",
    "coalesce",
    "intersect",
]

MODES = ("canonical", "raw")

DEFAULT_ALIGN = 256
"""Segments start on this boundary, so any dtype view of the slab is aligned."""

COLUMN_MAJOR_NAMES = (
    r"\.o_proj\.",
    r"\.down_proj\.",
    r"\.wo\.",
    r"\.w2\.",
    # GatedDeltaNet / Mamba mixers and CLIP-style vision attention
    r"\.out_proj\.",
    # Qwen-VL vision towers
    r"\.attn\.proj\.",
    r"\.linear_fc2\.",
    r"\.fc2\.",
    r"\.dense_4h_to_h\.",
)
"""Tensors that rollout cuts on dim 1 under tensor parallelism (vLLM ``RowParallelLinear``), by
HF name. Getting this wrong costs descriptors, never correctness: a cut that does not match the
storage order falls back to one range per row, exactly as ``raw`` does everywhere. Qwen3.5-35B-A3B
missed by the first four alone needed 128,539 descriptors per reader instead of 3,183."""


def intersect(a: Box, b: Box) -> Optional[Box]:
    """The box covered by both, or None if they do not overlap."""
    offset, shape = [], []
    for (a_off, a_len), (b_off, b_len) in zip(zip(*a, strict=True), zip(*b, strict=True), strict=True):
        start, stop = max(a_off, b_off), min(a_off + a_len, b_off + b_len)
        if stop <= start:
            return None
        offset.append(start)
        shape.append(stop - start)
    return tuple(offset), tuple(shape)


def box_ranges(container: Sequence[int], offset: Sequence[int], shape: Sequence[int], itemsize: int):
    """Byte ranges of a dense box inside a C-contiguous container, in row-major order.

    Trailing dims the box covers whole merge into one range, so a prefix cut on dim 0 is a single
    range and a column cut is one range per row.
    """
    ndim = len(container)
    split = ndim
    while split > 0 and offset[split - 1] == 0 and shape[split - 1] == container[split - 1]:
        split -= 1
    # Dims from `split` on are covered whole, so they and the partial dim just before them (whose
    # elements are then adjacent) form one range; the dims before that are walked one by one.
    run = max(split - 1, 0)
    chunk = math.prod(shape[run:]) * itemsize
    strides, stride = [0] * ndim, 1
    for d in range(ndim - 1, -1, -1):
        strides[d] = stride
        stride *= container[d]
    base = sum(offset[d] * strides[d] for d in range(ndim))
    for index in itertools.product(*[range(shape[d]) for d in range(run)]):
        start = base + sum(index[d] * strides[d] for d in range(run))
        yield start * itemsize, chunk


def coalesce(ranges: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge ranges that are adjacent at both ends, which is what makes the dim-0 case one read."""
    out: list[tuple[int, int, int]] = []
    for local, remote, nbytes in ranges:
        if out and out[-1][1] + out[-1][2] == remote and out[-1][0] + out[-1][2] == local:
            prev_local, prev_remote, prev_nbytes = out[-1]
            out[-1] = (prev_local, prev_remote, prev_nbytes + nbytes)
        else:
            out.append((local, remote, nbytes))
    return out


def is_column_major(name: str, shape: Sequence[int], patterns: Sequence[str] = COLUMN_MAJOR_NAMES) -> bool:
    """Whether this tensor is stored with its last two dims swapped in a canonical slab.

    A 2-D tensor rollout cuts on dim 1, or a stacked ``down_proj [E, H, I]``, which rollout TP cuts
    on its last dim in every expert.
    """
    if len(shape) == 3:
        kind = moe.stacked_kind(name)
        return kind is not None and kind[1] == "down_proj"
    return len(shape) == 2 and any(re.search(pattern, name) for pattern in patterns)


def _swap(dims: Sequence[int]) -> tuple[int, ...]:
    dims = tuple(dims)
    return dims[:-2] + (dims[-1], dims[-2])


@dataclass(frozen=True, slots=True)
class Segment:
    """A dense box of one tensor, lying contiguously somewhere.

    ``shape`` and ``offset`` are always in the tensor's own (row-major) coordinates; ``transposed``
    says the bytes are stored with the last two dims swapped.
    """

    name: str
    global_shape: tuple[int, ...]
    dtype: torch.dtype
    offset: tuple[int, ...]
    shape: tuple[int, ...]
    start: int
    """Byte offset of the box in the slab (publisher) or in the receive buffer (reader)."""
    transposed: bool = False

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    @property
    def stored_shape(self) -> tuple[int, ...]:
        return _swap(self.shape) if self.transposed else self.shape

    def view(self, buffer: torch.Tensor) -> torch.Tensor:
        """These bytes as they lie in `buffer`, a flat uint8 slab: the stored orientation."""
        flat = buffer[self.start : self.start + self.nbytes]
        return flat.view(self.dtype).view(self.stored_shape)

    def tensor(self, buffer: torch.Tensor) -> torch.Tensor:
        """This box in the tensor's own orientation; a strided view when it was transposed."""
        view = self.view(buffer)
        return view.transpose(-1, -2) if self.transposed else view

    def unstack(self) -> list[Segment]:
        """One segment per row of a stacked expert tensor, under the per-expert names a loader
        knows (see :mod:`.moe`); ``[self]`` for any other tensor.

        Row ``r`` lies whole at ``start + r * row_bytes`` in either orientation: dim 0 is outermost
        whether or not the last two dims were swapped, so no byte moves.
        """
        if not moe.is_stacked(self.name, self.global_shape):
            return [self]
        row_bytes = math.prod(self.shape[1:]) * self.dtype.itemsize
        return [
            Segment(
                name=name,
                global_shape=self.global_shape[1:],
                dtype=self.dtype,
                offset=offset,
                shape=shape,
                start=self.start + row * row_bytes,
                transposed=self.transposed,
            )
            for row, (name, (offset, shape)) in enumerate(moe.unstack(self.name, self.offset, self.shape))
        ]


@dataclass(frozen=True, slots=True)
class SlabLayout:
    """One publisher's slab: what it holds, and where."""

    mode: str
    total_bytes: int
    segments: tuple[Segment, ...]
    """One per local box, in the order the shard source yields them."""


def _place(meta: HFShardMeta, start: int, transposed: bool) -> Segment:
    """The segment a shard source's meta becomes once it has bytes. Past this point the module
    speaks only of segments; HFShardMeta is the boundary type the training engines share."""
    return Segment(
        name=meta.name,
        global_shape=tuple(meta.global_shape),
        dtype=meta.dtype,
        offset=tuple(meta.offset),
        shape=tuple(meta.local_shape),
        start=start,
        transposed=transposed,
    )


def _want(segment: Segment, boxes: Optional[Mapping[str, Optional[Box]]]) -> Optional[Box]:
    """The part of `segment` a reader wants, or None when it asked to skip it.

    Its box clipped to the segment; the whole segment when it asked for no box of that tensor (a
    name the receiver takes whole and slices itself); nothing when it maps the name to :data:`SKIP`.
    A stacked expert tensor is asked for through its per-expert names (see :mod:`.moe`).
    """
    if boxes is None:
        return segment.offset, segment.shape
    want = boxes.get(segment.name, WHOLE)
    if want is WHOLE:
        want = moe.stacked_box(segment.name, segment.global_shape, boxes)
    if want is WHOLE:
        return segment.offset, segment.shape
    if want is SKIP:
        return None
    return intersect((tuple(want[0]), tuple(want[1])), (segment.offset, segment.shape))


def _aligned(offset: int, align: int) -> int:
    return (offset + align - 1) // align * align


def build_slab_layout(
    metas: Sequence[HFShardMeta],
    mode: str = "canonical",
    align: int = DEFAULT_ALIGN,
    column_major_names: Sequence[str] = COLUMN_MAJOR_NAMES,
) -> SlabLayout:
    """Lay out one publisher's slab.

    Args:
        metas: this rank's local boxes, in the order its shard source yields them.
        mode: one of :data:`MODES`.
        align: start alignment of each segment.
        column_major_names: HF name patterns stored transposed under ``canonical``.

    Returns:
        The layout of this publisher's slab.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown slab mode {mode!r}, expected one of {MODES}")

    segments, offset = [], 0
    for meta in metas:
        transposed = mode == "canonical" and is_column_major(meta.name, meta.global_shape, column_major_names)
        segments.append(_place(meta, _aligned(offset, align), transposed))
        offset = segments[-1].start + segments[-1].nbytes
    return SlabLayout(mode=mode, total_bytes=offset, segments=tuple(segments))


@dataclass
class ReadPlan:
    """What one reader reads out of one publisher, and where each box lands locally."""

    publisher: int
    ranges: list[tuple[int, int, int]] = field(default_factory=list)
    """``(local_offset, remote_offset, nbytes)``, the argument of ``P2PEngine.read_ranges``."""
    segments: list[Segment] = field(default_factory=list)
    """The boxes this read brings in, with `start` relative to the reader's receive buffer."""

    @property
    def nbytes(self) -> int:
        return sum(n for _local, _remote, n in self.ranges)


def _stored(segment: Segment, want: Box) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """``(container, offset, shape)`` of `want` in the segment's stored orientation."""
    inner = tuple(w - s for w, s in zip(want[0], segment.offset, strict=True))
    if not segment.transposed:
        return segment.shape, inner, tuple(want[1])
    return _swap(segment.shape), _swap(inner), _swap(want[1])


def build_read_plan(
    layout: SlabLayout,
    publisher: int,
    boxes: Optional[Mapping[str, Box]],
    local_start: int = 0,
    align: int = DEFAULT_ALIGN,
    skip: Container[str] = (),
) -> ReadPlan:
    """The reads a reader wanting `boxes` issues against `publisher`, landing from `local_start` on.

    The layout does not depend on who reads it, which is what lets an inference worker pull for
    itself and a replica join without telling the trainer anything.

    `skip` names tensors to take from another publisher instead: a tensor some trainers hold whole
    (replicated, or gathered because it shards unevenly) is read from one of them, not all.

    Under ``canonical`` each non-empty intersection is exactly one range, because a tensor is cut
    on dim 0 or on dim 1 but never both and the dim-1 case was transposed at publish time. Under
    ``raw`` a dim-1 cut becomes one range per row. Adjacent ranges are merged either way.
    """
    plan = ReadPlan(publisher=publisher)
    cursor = _aligned(local_start, align)
    for segment in layout.segments:
        if segment.name in skip:
            continue
        want = _want(segment, boxes)
        if want is None:
            continue
        container, inner, shape = _stored(segment, want)
        local, ranges = cursor, []
        for start, nbytes in box_ranges(container, inner, shape, segment.dtype.itemsize):
            ranges.append((local, segment.start + start, nbytes))
            local += nbytes
        plan.ranges.extend(coalesce(ranges))
        plan.segments.append(
            Segment(
                name=segment.name,
                global_shape=segment.global_shape,
                dtype=segment.dtype,
                offset=tuple(want[0]),
                shape=tuple(want[1]),
                start=cursor,
                transposed=segment.transposed,
            )
        )
        cursor = _aligned(local, align)
    return plan


def assign_duplicates(layouts: Sequence[SlabLayout], reader: int = 0) -> list[set[str]]:
    """Per publisher, the names a reader should skip because another publisher has the same box.

    Readers rotate over the holders by their own index, so N readers of a tensor held by M
    trainers spread over all M instead of all landing on the first.
    """
    holders: dict[tuple, list[int]] = {}
    for index, layout in enumerate(layouts):
        for segment in layout.segments:
            holders.setdefault((segment.name, segment.offset, segment.shape), []).append(index)
    skips: list[set[str]] = [set() for _ in layouts]
    for position, ((name, _offset, _shape), owners) in enumerate(holders.items()):
        if len(owners) < 2:
            continue
        keep = owners[(reader + position) % len(owners)]
        for owner in owners:
            if owner != keep:
                skips[owner].add(name)
    return skips
