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
"""Where a vLLM rank's boxes come from: chosen per replica, once per membership epoch.

=================  ===========================================  ==========================================
source             when                                         what it tracks
=================  ===========================================  ==========================================
``plan_loads``     non-NPU (vLLM >= 0.34, direct reload) or     any view op; merges per-expert writes;
                   NPU with ``VLLM_RELOAD_MODE=direct``;        quantized checkpoints; PP/EP skips
                   no EPLB, drafter or layerwise reload
``rank_local``     NPU default (``vllm-ascend`` without direct  ``narrow`` then one ``copy_`` into a <=2-D
                   reload): BF16, no quant, LoRA or spec, PP=1  parameter view; anything else is whole
none               otherwise, and always with EPLB              every name is read whole
=================  ===========================================  ==========================================

Because the canonical layout keeps the trainer blind to rollout, this choice is the reader's
alone: it touches neither the trainer, the registry nor the transport.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Mapping, Optional, Sequence

import torch

from verl.checkpoint_engine.sharded_pull.layout import SKIP
from verl.checkpoint_engine.sharded_pull.receiver import BoxSource, RankLocalBakeSource
from verl.workers.rollout.vllm_rollout.utils import use_vllm_reload_lifecycle

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = ["BoxSource", "PlanLoadsSource", "RankLocalBakeSource", "select_box_source"]


def _half_open_to_box(vllm_box: Sequence[tuple[int, int]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Convert vLLM's half-open ``((start, stop), ...)`` box to verl's ``(offset, shape)``."""
    offset = tuple(int(start) for start, _ in vllm_box)
    shape = tuple(int(stop - start) for start, stop in vllm_box)
    return offset, shape


def _view_as_box(dst: torch.Tensor, box_shape: tuple[int, ...]) -> Optional[torch.Tensor]:
    """Return a view of ``dst`` shaped as ``box_shape``, or ``None`` if it cannot be viewed in place."""
    if tuple(dst.shape) == box_shape:
        return dst
    if dst.numel() != math.prod(box_shape):
        return None
    try:
        return dst.view(box_shape)
    except RuntimeError:
        return None


def _default_model_dtype(model: torch.nn.Module, vllm_config=None) -> torch.dtype:
    model_config = getattr(vllm_config, "model_config", None)
    dtype = getattr(model_config, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype
    first_param = next(model.parameters(), None)
    return first_param.dtype if first_param is not None else torch.bfloat16


def _default_model_device(model: torch.nn.Module, device: Optional[torch.device] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    first_param = next(model.parameters(), None)
    return first_param.device if first_param is not None else torch.device("cpu")


class PlanLoadsSource(BoxSource):
    """vLLM's own box trace (v0.34.0+ ``vllm.model_executor.model_loader.reload.plan_loads``).

    ``plan_loads`` dry-runs ``model.load_weights`` once inside a direct-reload window and answers
    per-name ``get_boxes(name)`` (what slices to read, or ``None`` when this rank does not need the
    tensor at all) and ``get_dest(name)`` (live destination views in checkpoint layout, or ``None``
    to fall back to ``model.load_weights``).

    The outer ``vLLMColocateWorkerExtension._weight_reload_context()`` brackets every install with
    ``start_reload`` / ``finish_reload`` once, so ``begin()`` and ``end()`` here are intentionally
    no-ops (avoiding double ``start_reload`` / ``process_weights_after_loading``).
    """

    name = "plan_loads"

    def __init__(
        self,
        model: torch.nn.Module,
        shapes: Mapping[str, Sequence[int]],
        *,
        vllm_config=None,
        dtypes: Optional[Mapping[str, torch.dtype]] = None,
        device: Optional[torch.device] = None,
    ):
        from vllm.distributed.weight_transfer.base import ParamMeta
        from vllm.model_executor.model_loader import reload

        super().__init__()
        # check_plannable verifies VLLM_RELOAD_MODE=direct and rejects EPLB before touching the model.
        reload.check_plannable(model)

        self.model = model
        default_dtype = _default_model_dtype(model, vllm_config)
        metas = [
            ParamMeta(name=name, dtype=(dtypes or {}).get(name, default_dtype), shape=tuple(int(d) for d in shape))
            for name, shape in shapes.items()
        ]

        # plan_loads requires an active direct-reload window so the model's parameters are in
        # checkpoint layout while tracing. Open a temporary window if the caller is not already
        # inside one (the usual case: box discovery runs during pull before the install bracket).
        if reload.weight_update_active():
            self.plan = reload.plan_loads(model, metas)
        else:
            model_config = getattr(vllm_config, "model_config", None)
            target_device = _default_model_device(model, device)
            reload.start_reload(model)
            try:
                self.plan = reload.plan_loads(model, metas)
            finally:
                reload.finish_reload(model, model_config, target_device)

        self._targets: dict[str, torch.Tensor] = {}
        for name in shapes:
            vllm_boxes = self.plan.get_boxes(name)
            if vllm_boxes is None:
                # This rank does not consume any slice of `name` (e.g. another PP stage or EP rank).
                self.boxes[name] = SKIP
                continue
            dests = self.plan.get_dest(name)
            if not dests or len(dests) != 1:
                # Fallback (`None`) or multi-destination write: omit from `boxes` so PullReceiver
                # fetches the whole tensor and routes it through `model.load_weights`.
                continue
            vllm_box, dst = dests[0]
            offset, box_shape = _half_open_to_box(vllm_box)
            target = _view_as_box(dst, box_shape)
            if target is None:
                continue
            self.boxes[name] = (offset, box_shape)
            self._targets[name] = target

    def targets(self) -> dict[str, torch.Tensor]:
        return dict(self._targets)


def _has_vllm_plan_loads() -> bool:
    try:
        from vllm.distributed.weight_transfer.base import ParamMeta  # noqa: F401
        from vllm.model_executor.model_loader.reload import (  # noqa: F401
            check_plannable,
            finish_reload,
            plan_loads,
            start_reload,
            weight_update_active,
        )
    except ImportError:
        return False
    return True


def select_box_source(
    model: torch.nn.Module,
    shapes: Mapping[str, Sequence[int]],
    vllm_config,
    prefer: Optional[str] = None,
    *,
    dtypes: Optional[Mapping[str, torch.dtype]] = None,
    device: Optional[torch.device] = None,
) -> BoxSource:
    """The best box source this replica can use; `prefer` forces one for tests and benchmarks.

    Paired with ``vllm_rollout/utils.py::_weight_reload_context`` via
    :func:`use_vllm_reload_lifecycle`:
    - Non-NPU (CUDA/ROCm, vLLM >= 0.34) or NPU with ``VLLM_RELOAD_MODE=direct``: uses
      ``PlanLoadsSource`` only, falling back cleanly to ``BoxSource()`` when unplannable
      (EPLB, speculative decoding, or layerwise reload).
    - NPU default (``vllm-ascend`` without direct reload, supporting < 0.34 and online quant):
      uses ``RankLocalBakeSource`` for plain BF16 PP=1 and falls back to ``BoxSource()`` for
      online quantization / PP > 1 / EPLB.

    A source that fails to set up is not fatal: the replica falls back to the next one, and in
    the end to reading every name whole, which is always correct.
    """
    pc = vllm_config.parallel_config
    eplb = bool(getattr(pc, "enable_eplb", False))
    spec = getattr(vllm_config, "speculative_config", None) is not None
    plain = (
        getattr(vllm_config, "quant_config", None) is None
        and getattr(vllm_config, "lora_config", None) is None
        and not spec
    )
    if prefer is not None:
        candidates = [c for c in (PlanLoadsSource, RankLocalBakeSource) if c.name == prefer]
    elif use_vllm_reload_lifecycle():
        candidates = [PlanLoadsSource] if (not eplb and not spec and _has_vllm_plan_loads()) else []
    else:
        candidates = [RankLocalBakeSource] if (not eplb and plain and pc.pipeline_parallel_size == 1) else []
    for cls in candidates:
        try:
            if cls is PlanLoadsSource:
                source = cls(model, shapes, vllm_config=vllm_config, dtypes=dtypes, device=device)
            else:
                source = cls(model, shapes)
        except Exception as e:
            logger.warning(f"Box source {cls.name} is unavailable, trying the next one: {type(e).__name__}: {e}")
            continue
        boxed = sum(1 for box in source.boxes.values() if box is not SKIP)
        skipped = sum(1 for box in source.boxes.values() if box is SKIP)
        logger.info(
            f"Box source {source.name}: {boxed} boxed, {skipped} skipped, "
            f"{len(shapes) - len(source.boxes)} whole of {len(shapes)} names"
        )
        return source
    return BoxSource()
