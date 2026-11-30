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
"""Job-scoped, non-detached registry ownership and isolation tests for ``sharded_pull``.

Verifies four invariants against a real local Ray cluster:
1. Two concurrent jobs sharing a fixed Ray namespace never share a registry actor.
2. Trainer rank 0 (``is_master=True``) owns the non-detached registry in ``prepare()``, so a dead
   or closing rollout replica never takes the registry down with it.
3. If the training job is killed abruptly (``SIGKILL``, ``close()`` never runs), Ray automatically
   reclaims the non-detached registry actor with zero zombie actors left behind.
4. A plain subprocess connecting via ``ray.init(address=...)`` (like a vLLM worker) can still look
   up and use trainer rank 0's non-detached registry by its job-scoped actor name.
"""

import os
import signal
import subprocess
import sys

import pytest
import ray

FIXED_NS = "test_sharded_pull_scope_ns"
PREFIX = "test_sharded_pull_scope_reg"


@pytest.fixture
def ray_cluster():
    ctx = ray.init(namespace="test_sharded_pull_scope_admin", include_dashboard=False, ignore_reinit_error=True)
    yield ctx.address_info["gcs_address"]
    ray.shutdown()


def _wait_until_gone(gcs_address: str, actor_name: str, namespace: str, timeout: float = 15.0) -> None:
    code = f"""
import time, ray
ray.init(address={gcs_address!r}, namespace={namespace!r})
deadline = time.monotonic() + {timeout!r}
while time.monotonic() < deadline:
    try:
        ray.get_actor({actor_name!r}, namespace={namespace!r})
    except ValueError:
        print("GONE", flush=True)
        ray.shutdown()
        raise SystemExit(0)
    time.sleep(0.2)
ray.shutdown()
raise SystemExit(1)
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"{actor_name} still alive after {timeout}s:\n{res.stdout}\n{res.stderr}"


def test_concurrent_jobs_in_fixed_namespace_are_isolated_and_subproc_can_read(ray_cluster):
    """Two jobs running concurrently in the same fixed namespace get distinct registries, and a
    plain subprocess (different job id, like a vLLM worker) can connect to job A's non-detached
    registry using the job-scoped actor name."""
    job_a_code = f"""
import asyncio, time, ray
from verl.checkpoint_engine.sharded_pull import ShardedPullCheckpointEngine
from verl.checkpoint_engine.sharded_pull.registry import ShardManifest

ray.init(address={ray_cluster!r}, namespace={FIXED_NS!r})
engine = ShardedPullCheckpointEngine(is_master=True, registry_name={PREFIX!r}, p2p_backend="loopback")
engine.prepare()
desc = engine.pull_descriptor(10)
assert desc["registry_name"] == engine._registry_actor_name(), desc
asyncio.run(engine.registry.publish_shard(ShardManifest(0, b"job-a", None, 1), version=10, num_shards=1))
print("READY " + desc["registry_name"], flush=True)
time.sleep(60)
"""
    job_a = subprocess.Popen(
        [sys.executable, "-c", job_a_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    actor_a = None
    try:
        for line in job_a.stdout:
            if line.startswith("READY "):
                actor_a = line.strip().split(" ", 1)[1]
                break
        assert actor_a is not None, job_a.stderr.read()

        # Job B runs concurrently in the exact same fixed namespace with the exact same registry_name prefix.
        job_b_code = f"""
import asyncio, ray
from verl.checkpoint_engine.sharded_pull import RaySnapshotRegistry, ShardedPullCheckpointEngine

ray.init(address={ray_cluster!r}, namespace={FIXED_NS!r})
engine_b = ShardedPullCheckpointEngine(is_master=True, registry_name={PREFIX!r}, p2p_backend="loopback")
engine_b.prepare()
actor_b = engine_b._registry_actor_name()
assert actor_b != {actor_a!r}, (actor_b, {actor_a!r})
assert asyncio.run(engine_b.registry.latest_ready()) is None

# Also verify a separate job/subprocess (like vLLM worker) can reach job A's non-detached actor
# without ever creating a new one (create=False).
remote_a = RaySnapshotRegistry(name={actor_a!r}, namespace={FIXED_NS!r}, create=False)
manifest_a = asyncio.run(remote_a.latest_ready())
assert manifest_a is not None and manifest_a.version == 10 and manifest_a.shards[0].connect_info == b"job-a"

# A non-owner (create=False) must raise ValueError instead of silently creating a rogue actor.
try:
    RaySnapshotRegistry(name="missing_registry_actor", namespace={FIXED_NS!r}, create=False, connect_timeout=0.1)
except ValueError:
    pass
else:
    raise AssertionError("create=False should have raised ValueError for missing registry")

engine_b.close()
ray.shutdown()
print("OK", flush=True)
"""
        res_b = subprocess.run([sys.executable, "-c", job_b_code], capture_output=True, text=True, check=False)
        assert res_b.returncode == 0 and "OK" in res_b.stdout, f"stdout={res_b.stdout}\nstderr={res_b.stderr}"

        # Abruptly SIGKILL job A (no close() / finally): Ray must reclaim its non-detached registry.
        os.kill(job_a.pid, signal.SIGKILL)
        job_a.wait()
        _wait_until_gone(ray_cluster, actor_a, FIXED_NS)
    finally:
        if job_a.poll() is None:
            os.kill(job_a.pid, signal.SIGKILL)
            job_a.wait()


def test_rollout_death_does_not_kill_trainer_owned_registry(ray_cluster):
    """Trainer rank 0 (is_master=True) creates and holds the non-detached registry in prepare().
    Killing or closing a rollout actor leaves the registry alive; closing trainer rank 0 ends it."""
    driver_code = f"""
import asyncio, time, ray
from verl.checkpoint_engine.sharded_pull import ShardedPullCheckpointEngine
from verl.checkpoint_engine.sharded_pull.registry import ShardManifest

ray.init(address={ray_cluster!r}, namespace={FIXED_NS!r})

@ray.remote(num_cpus=0)
class _TrainerMaster:
    def __init__(self):
        self.engine = ShardedPullCheckpointEngine(is_master=True, registry_name={PREFIX!r}, p2p_backend="loopback")

    def prepare(self):
        self.engine.prepare()
        return self.engine._registry_actor_name()

    async def publish_dummy(self):
        await self.engine.registry.publish_shard(ShardManifest(0, b"t0", None, 1), version=1, num_shards=1)

    def close(self):
        self.engine.close()

@ray.remote(num_cpus=0)
class _RolloutReader:
    def __init__(self):
        self.engine = ShardedPullCheckpointEngine(is_master=False, registry_name={PREFIX!r}, p2p_backend="loopback")

    def prepare(self):
        self.engine.prepare()

    async def latest_version(self):
        m = await self.engine.registry.latest_ready()
        return None if m is None else m.version

    def close(self):
        self.engine.close()

trainer = _TrainerMaster.remote()
rollout_a = _RolloutReader.remote()
rollout_b = _RolloutReader.remote()

actor_name = ray.get(trainer.prepare.remote())
ray.get([rollout_a.prepare.remote(), rollout_b.prepare.remote()])
ray.get(trainer.publish_dummy.remote())
assert ray.get(rollout_a.latest_version.remote()) == 1

# Rollout A closes cleanly, Rollout B is killed hard: the registry owned by trainer must survive.
ray.get(rollout_a.close.remote())
assert ray.get(rollout_b.latest_version.remote()) == 1
ray.kill(rollout_b)
time.sleep(1.0)
assert ray.get_actor(actor_name, namespace={FIXED_NS!r}) is not None

# Closing trainer rank 0 shuts the registry down immediately.
ray.get(trainer.close.remote())
deadline = time.monotonic() + 10.0
gone = False
while time.monotonic() < deadline:
    try:
        ray.get_actor(actor_name, namespace={FIXED_NS!r})
    except ValueError:
        gone = True
        break
    time.sleep(0.1)
assert gone, f"{{actor_name}} survived trainer master close()"
ray.shutdown()
print("OK", flush=True)
"""
    res = subprocess.run([sys.executable, "-c", driver_code], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "OK" in res.stdout, f"stdout={res.stdout}\nstderr={res.stderr}"
