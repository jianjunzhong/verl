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
"""The in-worker receiver on CPU: a toy TP rank traces its boxes, pulls them and writes in place."""

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine.sharded_pull import (
    BoxSource,
    LeaseError,
    PullReceiver,
    RankLocalBakeSource,
    SnapshotPublisher,
    SnapshotPuller,
    TornReadError,
    WeightSnapshotRegistry,
    receiver as pull_receiver,
)
from verl.checkpoint_engine.sharded_pull.layout import SKIP
from verl.plugin.platform.p2p.loopback import LoopbackEngine
from verl.workers.engine.hf_shard import HFShardMeta
from verl.workers.rollout import rank_local_bake
from verl.workers.rollout.rank_local_bake import Scatter, bake

Q_PROJ = "model.layers.0.self_attn.q_proj.weight"
K_PROJ = "model.layers.0.self_attn.k_proj.weight"
O_PROJ = "model.layers.0.self_attn.o_proj.weight"
NORM = "model.layers.0.input_layernorm.weight"
SHAPES = {Q_PROJ: (8, 4), K_PROJ: (4, 4), O_PROJ: (4, 8), NORM: (4,)}


class _Rank1(torch.nn.Module):
    """TP rank 1 of 2: q and k row-split into one fused qkv, o column-split, the norm whole."""

    def __init__(self, bad=(), read_ahead=False):
        super().__init__()
        self.qkv = torch.nn.Parameter(torch.zeros(6, 4), requires_grad=False)
        self.o = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
        self.norm = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        self.bad, self.read_ahead, self.calls = set(bad), read_ahead, 0

    def load_weights(self, weights):
        self.calls += 1
        if self.read_ahead:
            weights = list(weights)
        for name, w in weights:
            if name in self.bad:
                w = w.t()
            if name == Q_PROJ:
                self.qkv.data.narrow(0, 0, 4).copy_(w.narrow(0, 4, 4))
            elif name == K_PROJ:
                self.qkv.data.narrow(0, 4, 2).copy_(w.narrow(0, 2, 2))
            elif name == O_PROJ:
                self.o.data.copy_(w.narrow(1, 4, 4))
            elif name == NORM:
                self.norm.data.copy_(w)


def _model(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=g).to(torch.bfloat16) for name, shape in SHAPES.items()}


def _expect(weights):
    return {
        "qkv": torch.cat([weights[Q_PROJ][4:8], weights[K_PROJ][2:4]]),
        "o": weights[O_PROJ][:, 4:8],
        "norm": weights[NORM],
    }


# -- the bake ----------------------------------------------------------------------------------


def test_bake_traces_boxes_and_targets_in_one_call():
    model = _Rank1()
    plan = bake(model, SHAPES)
    assert model.calls == 1
    assert plan.boxes == {Q_PROJ: ((4, 0), (4, 4)), K_PROJ: ((2, 0), (2, 4)), O_PROJ: ((0, 4), (4, 4))}
    assert plan.scatters[Q_PROJ] == Scatter("qkv", 0, (4, 4), (4, 1))
    assert plan.scatters[K_PROJ] == Scatter("qkv", 16, (2, 4), (4, 1))
    targets = rank_local_bake.targets(model, plan)
    assert targets[K_PROJ].data_ptr() == model.qkv.data[4:6].data_ptr()


@pytest.mark.parametrize("read_ahead", [False, True])
def test_bake_drops_only_the_name_the_loader_raises_on(read_ahead):
    model = _Rank1(bad={K_PROJ}, read_ahead=read_ahead)
    plan = bake(model, SHAPES)
    assert set(plan.boxes) == {Q_PROJ, O_PROJ}
    assert set(plan.errors) == {K_PROJ}
    # resumed after K_PROJ in a second call; a loader reading ahead is retried one call per name
    assert model.calls == (1 + len(SHAPES) if read_ahead else 2)


def test_box_source_falls_back_to_nothing_when_the_bake_cannot_run():
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout.box_source import select_box_source

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, enable_eplb=False),
        quant_config=None,
        lora_config=None,
        speculative_config=None,
    )
    source = select_box_source(_Rank1(), SHAPES, config)
    assert source.name == "none" and source.boxes == {}


# -- pull and install --------------------------------------------------------------------------


def _loopback(role, **_):
    return LoopbackEngine(role=role)


def _shards(weights, rank, world):
    out = []
    for name, tensor in weights.items():
        step = tensor.shape[0] // world
        offset = (rank * step,) + (0,) * (tensor.dim() - 1)
        local = tensor[rank * step : (rank + 1) * step]
        out.append((name, local, HFShardMeta(name, tuple(tensor.shape), tensor.dtype, offset, tuple(local.shape))))
    return out


@pytest.mark.parametrize("box_source", ["rank_local_bake", None])
def test_receiver_pulls_its_boxes_and_writes_them_in_place(box_source):
    registry = WeightSnapshotRegistry()
    publishers = [
        SnapshotPublisher(registry, rank=r, world_size=2, engine_factory=_loopback, rollout_dtype=None)
        for r in range(2)
    ]
    model = _Rank1()
    loaded = []

    def load_weights(batch):
        loaded.extend(name for name, _ in batch)
        model.load_weights(batch)

    puller = SnapshotPuller(registry, engine_factory=_loopback)
    make_box_source = (lambda shapes, _: RankLocalBakeSource(model, shapes)) if box_source == "rank_local_bake" else None
    receiver = PullReceiver(
        {"box_source": box_source, "wait_timeout": 10},
        "cpu",
        load_weights=load_weights,
        make_box_source=make_box_source,
        puller=puller,
    )

    brackets = []

    @contextmanager
    def reload(source):
        # The read is already done; nothing is written before the bracket opens.
        assert all(not param.any() for param in model.parameters())
        brackets.append(source)
        yield

    async def publish(weights, version):
        await asyncio.gather(*[p.publish(_shards(weights, r, 2), version) for r, p in enumerate(publishers)])

    try:
        for version in (1, 2):
            weights = _model(seed=version)
            asyncio.run(publish(weights, version))
            loaded.clear()
            for param in model.parameters():
                param.data.zero_()
            if version == 2:
                assert receiver.prefetch(2)
            brackets.clear()
            metrics = receiver.update(version, reload=reload)
            assert brackets == [metrics["box_source"]]
            expect = _expect(weights)
            for name, param in model.named_parameters():
                assert torch.equal(param, expect[name]), (version, name)
            assert metrics["version"] == version
            if box_source is None:
                assert metrics["box_source"] == "none"
                assert set(loaded) == set(SHAPES)
                continue
            assert metrics["box_source"] == "rank_local_bake"
            # o_proj's column box was stored column-major and untransposed on the way in.
            assert metrics["transposed_boxes"] == 2
            assert set(loaded) == {NORM}
            # This rank reads a quarter of q, half of k, half of o, and the whole norm.
            nbytes = 2 * (4 * 4 + 2 * 4 + 4 * 4 + 4)
            assert sum(plan.nbytes for plan in puller.plans) == nbytes
    finally:
        receiver.close()
        for publisher in publishers:
            publisher.close()


@pytest.mark.parametrize("error_cls", [TornReadError, LeaseError])
def test_receiver_retries_past_torn_read_and_lease_error(error_cls):
    registry = WeightSnapshotRegistry()
    publishers = [
        SnapshotPublisher(registry, rank=r, world_size=2, engine_factory=_loopback, rollout_dtype=None)
        for r in range(2)
    ]
    model = _Rank1()
    puller = SnapshotPuller(registry, engine_factory=_loopback, poll_interval=0.01)
    fetch, calls = puller.fetch, []

    async def flaky(manifest):
        calls.append(manifest.version)
        if len(calls) == 1:
            raise error_cls("injected")
        return await fetch(manifest)

    puller.fetch = flaky
    receiver = PullReceiver(
        {"wait_timeout": 10},
        "cpu",
        load_weights=model.load_weights,
        make_box_source=lambda shapes, _: RankLocalBakeSource(model, shapes),
        puller=puller,
    )
    async def publish(weights):
        await asyncio.gather(*[p.publish(_shards(weights, r, 2), 1) for r, p in enumerate(publishers)])

    try:
        weights = _model(seed=7)
        asyncio.run(publish(weights))
        receiver.update(1)
        assert calls == [1, 1]
        expect = _expect(weights)
        for name, param in model.named_parameters():
            assert torch.equal(param, expect[name]), name
    finally:
        receiver.close()
        for publisher in publishers:
            publisher.close()


def test_a_prefetch_in_flight_is_not_replaced():
    registry = WeightSnapshotRegistry()
    receiver = PullReceiver(
        {"wait_timeout": 10},
        "cpu",
        load_weights=None,
        puller=SnapshotPuller(registry, engine_factory=_loopback),
    )
    gate, started = threading.Event(), []

    async def pull(min_version):
        started.append(min_version)
        await asyncio.get_running_loop().run_in_executor(None, gate.wait)
        return min_version

    receiver._pull = pull
    receiver.source = BoxSource()
    try:
        assert receiver.prefetch(1) and receiver.prefetch(2)
        assert receiver.prefetch_done() is None
        gate.set()
        receiver._prefetch[1].result(timeout=10)
        # The newer version waited for the read in flight instead of racing it into the mirror.
        assert started == [1]
        assert receiver.prefetch(2) and receiver._prefetch[1].result(timeout=10) == 2
        assert started == [1, 2]
    finally:
        receiver.close()


@pytest.mark.parametrize(
    "visible, device_str, expect",
    [
        ("4,5,6", "cuda:1", 5),
        ("", "cuda:3", 3),
        ("GPU-uuid-a,GPU-uuid-b", "cuda:1", 1),
        ("2", "cuda", 2),
        ("4,5,6", "cpu", 0),
    ],
)
def test_a_worker_binds_the_nic_of_its_physical_gpu(monkeypatch, visible, device_str, expect):
    monkeypatch.setattr(pull_receiver, "get_visible_devices_keyword", lambda: "CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert pull_receiver._node_index(torch.device(device_str)) == expect


def test_plan_loads_source_matches_vllm_034_contract(monkeypatch):
    """Verify PlanLoadsSource against vLLM 0.34's exact ParamMeta / direct_reload / LoadPlan API."""
    pytest.importorskip("vllm")
    import sys
    import types
    from dataclasses import dataclass

    from verl.workers.rollout.vllm_rollout.box_source import PlanLoadsSource

    @dataclass(frozen=True)
    class FakeParamMeta:
        name: str
        dtype: torch.dtype
        shape: tuple[int, ...]

    model = _Rank1()
    events: list[str] = []
    active = [False]
    received_metas: list[FakeParamMeta] = []

    class FakeLoadPlan:
        def get_boxes(self, name: str):
            if name == "other_pp.weight":
                return None
            if name == Q_PROJ:
                return (((4, 8), (0, 4)),)
            if name == K_PROJ:
                return (((2, 4), (0, 4)),)
            if name == O_PROJ:
                return (((0, 4), (4, 8)),)
            if name == NORM:
                return (((0, 4),),)
            return None

        def get_dest(self, name: str):
            if name == Q_PROJ:
                return [(((4, 8), (0, 4)), model.qkv.data.narrow(0, 0, 4))]
            if name == K_PROJ:
                # 1-D flat contiguous view of the (2, 4) slice -> PlanLoadsSource reshapes via .view()
                return [(((2, 4), (0, 4)), model.qkv.data.narrow(0, 4, 2).reshape(-1))]
            if name == O_PROJ:
                # Multi-dest write -> falls back to load_weights (omitted from boxes)
                return [
                    (((0, 2), (4, 8)), model.o.data[:2]),
                    (((2, 4), (4, 8)), model.o.data[2:]),
                ]
            if name == NORM:
                # Explicit fallback
                return None
            return None

    fake_reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    fake_reload.check_plannable = lambda m: None
    fake_reload.weight_update_active = lambda: active[0]

    def fake_start_reload(m):
        events.append("start")
        active[0] = True

    def fake_finish_reload(m, model_config, device):
        events.append(f"finish:{model_config}:{device}")
        active[0] = False

    def fake_plan_loads(m, metas):
        assert active[0], "plan_loads must run inside start_reload/finish_reload"
        received_metas.extend(metas)
        return FakeLoadPlan()

    fake_reload.start_reload = fake_start_reload
    fake_reload.finish_reload = fake_finish_reload
    fake_reload.plan_loads = fake_plan_loads

    fake_wt_base = types.ModuleType("vllm.distributed.weight_transfer.base")
    fake_wt_base.ParamMeta = FakeParamMeta

    for mod_name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.weight_transfer",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
    ):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer.base", fake_wt_base)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload", fake_reload)
    monkeypatch.setattr(sys.modules["vllm.model_executor.model_loader"], "reload", fake_reload, raising=False)

    shapes = {**SHAPES, "other_pp.weight": (4, 4)}
    dtypes = {name: torch.bfloat16 for name in shapes}
    vllm_config = SimpleNamespace(model_config="mc")

    source = PlanLoadsSource(model, shapes, vllm_config=vllm_config, dtypes=dtypes, device=torch.device("cpu"))

    assert events == ["start", "finish:mc:cpu"]
    assert [(m.name, m.dtype, m.shape) for m in received_metas] == [
        (name, torch.bfloat16, shape) for name, shape in shapes.items()
    ]
    assert source.boxes == {
        Q_PROJ: ((4, 0), (4, 4)),
        K_PROJ: ((2, 0), (2, 4)),
        "other_pp.weight": SKIP,
    }
    targets = source.targets()
    assert set(targets) == {Q_PROJ, K_PROJ}
    assert targets[K_PROJ].shape == (2, 4)
    assert targets[K_PROJ].data_ptr() == model.qkv.data[4:6].data_ptr()

    # begin()/end() must be no-ops so the outer _weight_reload_context owns start_reload/finish_reload.
    source.begin()
    source.end()
    assert events == ["start", "finish:mc:cpu"]


def test_select_box_source_aligns_with_8780_and_npu_policy(monkeypatch):
    """Non-NPU auto-selects PlanLoadsSource only; NPU defaults to RankLocalBakeSource and
    auto-switches to PlanLoadsSource once VLLM_RELOAD_MODE=direct is set.
    """
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm_rollout import box_source as bs
    from verl.workers.rollout.vllm_rollout import utils as vllm_utils

    assert bs.use_vllm_reload_lifecycle is vllm_utils.use_vllm_reload_lifecycle

    class _FakePlanLoads(BoxSource):
        name = "plan_loads"

        def __init__(self, model, shapes, **_):
            super().__init__()
            self.boxes = {Q_PROJ: ((4, 0), (4, 4))}

    plain_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, enable_eplb=False),
        quant_config=None,
        lora_config=None,
        speculative_config=None,
    )
    quant_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, enable_eplb=False),
        quant_config=object(),
        lora_config=None,
        speculative_config=None,
    )
    monkeypatch.delenv("VLLM_RELOAD_MODE", raising=False)
    monkeypatch.setattr(bs, "PlanLoadsSource", _FakePlanLoads)

    # 1. Non-NPU without plan_loads falls back to BoxSource() rather than rank_local_bake.
    monkeypatch.setattr(vllm_utils, "is_npu_available", False)
    monkeypatch.setattr(bs, "_has_vllm_plan_loads", lambda: False)
    assert bs.select_box_source(_Rank1(), SHAPES, plain_cfg).name == "none"

    # 2. Non-NPU with plan_loads picks PlanLoadsSource (for both BF16 and quantized models).
    monkeypatch.setattr(bs, "_has_vllm_plan_loads", lambda: True)
    assert bs.select_box_source(_Rank1(), SHAPES, plain_cfg).name == "plan_loads"
    assert bs.select_box_source(_Rank1(), SHAPES, quant_cfg).name == "plan_loads"

    # 3. NPU default (no VLLM_RELOAD_MODE=direct) stays on RankLocalBakeSource even if plan_loads
    #    exists (paired with process_weights_after_loading), and uses BoxSource() for online quant.
    monkeypatch.setattr(vllm_utils, "is_npu_available", True)
    assert bs.select_box_source(_Rank1(), SHAPES, plain_cfg).name == "rank_local_bake"
    assert bs.select_box_source(_Rank1(), SHAPES, quant_cfg).name == "none"

    # 4. NPU with VLLM_RELOAD_MODE=direct auto-switches to PlanLoadsSource (paired with start_reload).
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    assert bs.select_box_source(_Rank1(), SHAPES, plain_cfg).name == "plan_loads"
    assert bs.select_box_source(_Rank1(), SHAPES, quant_cfg).name == "plan_loads"
