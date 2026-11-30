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
"""What the manager owes a publish/commit backend: prefetch early, and do not finalize per step.

These are properties of ``CheckpointEngineManager``, not of any one engine -- the existing
``test_d2h`` double is a publish/commit backend too -- so they are tested against fake worker
groups rather than a real transport.
"""

import asyncio

import pytest

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineManager


class _Fake(CheckpointEngine):
    """A backend the manager can drive: no transport, no topology."""

    def prepare(self):
        return {}

    @classmethod
    def build_topology(cls, actor_wg_world_size, rollout_world_size, metadata):
        return {}, {}

    def init_process_group(self, **kwargs): ...

    def finalize(self): ...

    async def send_weights(self, weights, global_steps=None): ...

    async def receive_weights(self, global_steps=None): ...


class _Persistent(_Fake):
    support_publish_weights = True
    persistent_process_group = True


class _PerStep(_Fake):
    support_publish_weights = True
    persistent_process_group = False


class _Coupled(_Fake):
    support_publish_weights = False
    persistent_process_group = False


class _FakeWorkerGroup:
    """Enough of RayWorkerGroup for the manager: a worker list and recorded RPCs."""

    def __init__(self, workers, calls, name, prefetch=None):
        self.workers = workers
        self.world_size = len(workers)
        self._calls = calls
        self._name = name
        self._prefetch = prefetch

    def execute_checkpoint_engine(self, method=None, **kwargs):
        self._calls.append(f"{self._name}:{method[0]}")
        return [_done(None) for _ in self.workers]

    def fetch_rollout_layout(self):
        self._calls.append(f"{self._name}:fetch_rollout_layout")
        return [_done(None) for _ in self.workers]

    def update_weights(self, global_steps=None, mode=None):
        self._calls.append(f"{self._name}:update_weights")
        return [_done({"metric": 1.0}) for _ in self.workers]

    def prefetch_weights(self, global_steps=None):
        self._calls.append(f"{self._name}:prefetch")
        if self._prefetch is None:
            return [_done(True) for _ in self.workers]
        return [self._prefetch(worker) for worker in self.workers]


def _done(value):
    future = asyncio.get_event_loop().create_future()
    future.set_result(value)
    return future


class _FakeReplica:
    def __init__(self, replica_rank, workers):
        self.replica_rank = replica_rank
        self.workers = workers


def _manager(backend_cls, replicas, calls, prefetch=None):
    manager = object.__new__(CheckpointEngineManager)
    manager.config = type("Config", (), {})()
    manager.backend = "fake"
    manager.backend_cls = backend_cls
    manager.actor_wg = _FakeWorkerGroup(["trainer0"], calls, "trainer")
    manager.replicas = list(replicas)
    manager._weights_dirty = False
    manager._applied_global_steps = None
    manager._update_ticket = None
    manager._rollout = _FakeWorkerGroup(
        [w for replica in replicas for w in replica.workers], calls, "rollout", prefetch
    )

    async def noop(name):
        calls.append(name)

    manager.abort_replicas = lambda: noop("abort")
    manager.release_kv_cache_replicas = lambda: noop("release_kv")
    manager.resume_kv_cache_replicas = lambda: noop("resume_kv")
    manager.resume_generation_replicas = lambda: noop("resume_generation")
    return manager


# ---------------------------------------------------------------- setup


@pytest.fixture
def no_ray(monkeypatch):
    """build_process_group goes through ray.get; the fake groups hand back plain futures."""
    from verl.checkpoint_engine import base

    monkeypatch.setattr(base.ray, "get", lambda refs: [ref.result() for ref in refs])


@pytest.mark.parametrize("backend_cls", [_Persistent, _PerStep])
def test_the_topology_is_built_on_every_update(no_ray, backend_cls):
    """Even a persistent backend rebuilds: keying this on the membership bought 3 ms/step for
    sharded_pull, whose prepare/build_topology/init_process_group are all empty, and it would have
    silently stranded a persistent engine on a stale topology after remove_replicas."""
    calls = []
    manager = _manager(backend_cls, [_FakeReplica(0, ["w0", "w1"])], calls)
    for _ in range(3):
        manager.build_process_group(manager._rollout)
    assert calls.count("rollout:prepare") == 3


# ---------------------------------------------------------------- commit path


def _commit(manager, global_steps=7):
    return asyncio.get_event_loop().run_until_complete(
        manager._commit_update(manager._rollout, [_done({"publish": 1.0})], global_steps)
    )


@pytest.fixture(autouse=True)
def event_loop():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()


def test_prefetch_happens_before_generation_is_paused():
    calls = []
    manager = _manager(_Persistent, [_FakeReplica(0, ["w0"])], calls)
    _commit(manager)
    assert calls.index("rollout:prefetch") < calls.index("abort") < calls.index("release_kv")
    assert calls.index("release_kv") < calls.index("rollout:update_weights")


def test_only_the_trainer_half_of_the_gather_becomes_sync_metrics():
    """Publish and commit are awaited as one gather, so the rollout results have to be sliced off."""
    calls = []
    manager = _manager(_Persistent, [_FakeReplica(0, ["w0"]), _FakeReplica(1, ["w1"])], calls)
    assert _commit(manager) == {"publish": 1.0}


def test_a_persistent_engine_is_not_finalized_every_step():
    calls = []
    manager = _manager(_Persistent, [_FakeReplica(0, ["w0"])], calls)
    _commit(manager)
    assert "trainer:finalize" not in calls and "rollout:finalize" not in calls
    assert calls[-1] == "resume_generation"


def test_a_per_step_engine_is_still_finalized():
    calls = []
    manager = _manager(_PerStep, [_FakeReplica(0, ["w0"])], calls)
    _commit(manager)
    assert "trainer:finalize" in calls and "rollout:finalize" in calls


def test_a_coupled_backend_neither_prefetches_nor_pauses_here():
    calls = []
    manager = _manager(_Coupled, [_FakeReplica(0, ["w0"])], calls)
    _commit(manager)
    # submit_update already quiesced rollout for a coupled transport
    assert "rollout:prefetch" not in calls and "abort" not in calls


def test_a_failed_prefetch_falls_back_to_reading_during_the_pause():
    calls = []

    def prefetch(worker):
        future = asyncio.get_event_loop().create_future()
        future.set_exception(RuntimeError("no version published yet"))
        return future

    manager = _manager(_Persistent, [_FakeReplica(0, ["w0"])], calls, prefetch=prefetch)
    _commit(manager)
    assert "rollout:update_weights" in calls and calls[-1] == "resume_generation"


def test_the_default_engine_prefetches_nothing():
    class _Engine(CheckpointEngine):
        def prepare(self): ...
        @classmethod
        def build_topology(cls, *args): ...
        def init_process_group(self, **kwargs): ...
        def finalize(self): ...
        async def send_weights(self, weights, global_steps=None): ...
        async def receive_weights(self, global_steps=None): ...

    assert _Engine().pull_descriptor(1) is None


def test_worker_fails_fast_when_rollout_does_not_support_wire_format(monkeypatch):
    from types import SimpleNamespace

    from verl.checkpoint_engine import base

    class _DeltaEngine(_Fake):
        wire_format = "delta_flush"

        def __init__(self, bucket_size=0, **kwargs): ...

    class _NamedOnlyAdapter:
        wire_formats = ("named_tensors",)

    class _DeltaAdapter:
        wire_formats = ("named_tensors", "delta_flush")

    monkeypatch.setattr(base.Worker, "__init__", lambda self: None)
    monkeypatch.setattr(base, "initialize_global_process_group_ray", lambda **kwargs: None)
    monkeypatch.setattr(
        base.CheckpointEngineRegistry, "new", classmethod(lambda cls, backend, **kwargs: _DeltaEngine())
    )

    rollout_config = SimpleNamespace(
        name="trtllm",
        mode="async",
        checkpoint_engine=SimpleNamespace(
            backend="delta_sharded",
            update_weights_bucket_megabytes=512,
            engine_kwargs={},
            custom_backend_module=None,
        ),
    )

    with pytest.raises(NotImplementedError, match="wire_format='delta_flush'"):
        base.CheckpointEngineWorker(rollout_config, None, server_adapter=_NamedOnlyAdapter())

    worker = base.CheckpointEngineWorker(rollout_config, None, server_adapter=_DeltaAdapter())
    assert worker.checkpoint_engine.wire_format == "delta_flush"
    assert asyncio.get_event_loop().run_until_complete(worker.prefetch_weights(global_steps=1)) is False


# ---------------------------------------------------------------- teardown / close


def test_close_is_idempotent_and_uses_bounded_wait(monkeypatch):
    from verl.checkpoint_engine import base

    calls, waited, fetched = [], [], []
    manager = _manager(_Persistent, [_FakeReplica(0, ["w0"])], calls)
    monkeypatch.setattr(
        base,
        "RayWorkerGroup",
        lambda worker_handles, ray_cls_with_init: _FakeWorkerGroup(worker_handles, calls, "rollout"),
    )

    def fake_wait(refs, num_returns, timeout):
        waited.append((len(refs), num_returns, timeout))
        return refs, []

    monkeypatch.setattr(base.ray, "wait", fake_wait)
    monkeypatch.setattr(base.ray, "get", lambda ref: fetched.append(ref))

    manager.close()
    manager.close()

    assert calls == ["trainer:close", "rollout:close"]
    assert waited == [(2, 2, base.CLOSE_TIMEOUT_S)]
    assert len(fetched) == 2


def test_close_still_closes_actor_wg_when_no_rollout_replicas_remain(monkeypatch):
    from verl.checkpoint_engine import base

    calls, waited = [], []
    manager = _manager(_Persistent, [], calls)
    monkeypatch.setattr(
        base,
        "RayWorkerGroup",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not build empty rollout group")),
    )
    monkeypatch.setattr(base.ray, "wait", lambda refs, num_returns, timeout: (waited.append(len(refs)) or refs, []))
    monkeypatch.setattr(base.ray, "get", lambda ref: None)

    manager.close()

    assert calls == ["trainer:close"]
    assert waited == [1]


def test_close_logs_worker_errors_without_aborting_other_ready_refs(monkeypatch, caplog):
    from verl.checkpoint_engine import base

    calls, fetched = [], []
    manager = _manager(_Persistent, [_FakeReplica(0, ["w0"])], calls)
    monkeypatch.setattr(
        base,
        "RayWorkerGroup",
        lambda worker_handles, ray_cls_with_init: _FakeWorkerGroup(worker_handles, calls, "rollout"),
    )
    monkeypatch.setattr(base.ray, "wait", lambda refs, num_returns, timeout: (refs, []))

    def fake_get(ref):
        fetched.append(ref)
        if len(fetched) == 1:
            raise RuntimeError("worker close exploded")

    monkeypatch.setattr(base.ray, "get", fake_get)

    with caplog.at_level("WARNING", logger=base.__name__):
        manager.close()

    assert len(fetched) == 2
    assert any("worker close exploded" in rec.message for rec in caplog.records)
