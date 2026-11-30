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
"""sharded_pull over real NIXL: trainer ranks on GPUs publish, rollout ranks pull.

Trainers hold a row band of every tensor, as FSDP does. Readers want what vLLM TP wants: a row
band of a column-parallel tensor and a column band of a row-parallel one (``o_proj``,
``down_proj``), so every reader takes a box out of every publisher. The column bands are the case
the canonical layout's transpose exists for.
"""

import importlib.util
import os

import pytest
import ray
import torch

TRAINERS = 4
READERS = 2
LAYERS = 4
HIDDEN, INTERMEDIATE = 1024, 2048
REGISTRY = "test_sharded_pull_registry"


def _shapes() -> dict[str, tuple[int, int]]:
    shapes = {}
    for i in range(LAYERS):
        shapes[f"model.layers.{i}.self_attn.q_proj.weight"] = (HIDDEN, HIDDEN)
        shapes[f"model.layers.{i}.self_attn.o_proj.weight"] = (HIDDEN, HIDDEN)
        shapes[f"model.layers.{i}.mlp.up_proj.weight"] = (INTERMEDIATE, HIDDEN)
        shapes[f"model.layers.{i}.mlp.down_proj.weight"] = (HIDDEN, INTERMEDIATE)
    return shapes


def _full(name: str, step: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(sorted(_shapes()).index(name))
    return (torch.randn(_shapes()[name], generator=generator) + step).to(torch.bfloat16)


def _dim(name: str) -> int:
    return 1 if ("o_proj" in name or "down_proj" in name) else 0


def _reader_boxes(reader: int) -> dict:
    boxes = {}
    for name, shape in _shapes().items():
        dim = _dim(name)
        offset, size = [0, 0], list(shape)
        size[dim] = shape[dim] // READERS
        offset[dim] = reader * size[dim]
        boxes[name] = (tuple(offset), tuple(size))
    return boxes


@ray.remote(num_gpus=1)
class _Trainer:
    def __init__(self, rank, mode):
        from verl.checkpoint_engine.sharded_pull import RaySnapshotRegistry, SnapshotPublisher

        self.rank = rank
        self.publisher = SnapshotPublisher(
            RaySnapshotRegistry(name=REGISTRY),
            rank=rank,
            world_size=TRAINERS,
            slab_mode=mode,
            rollout_dtype=None,
        )

    def _shards(self, step):
        from verl.workers.engine.hf_shard import HFShardMeta

        for name, shape in _shapes().items():
            rows = shape[0] // TRAINERS
            band = _full(name, step)[self.rank * rows : (self.rank + 1) * rows].cuda()
            yield name, band, HFShardMeta(name, shape, torch.bfloat16, (self.rank * rows, 0), tuple(band.shape))

    async def publish(self, step):
        await self.publisher.publish(self._shards(step), version=step)
        return self.publisher.pack_seconds


@ray.remote(num_gpus=1)
class _Rollout:
    def __init__(self, reader, device):
        from verl.checkpoint_engine.sharded_pull import RaySnapshotRegistry, SnapshotPuller

        self.reader = reader
        self.puller = SnapshotPuller(
            RaySnapshotRegistry(name=REGISTRY), reader=reader, boxes=_reader_boxes(reader), device=device
        )

    async def pull(self, step):
        pulled = await self.puller.fetch(await self.puller.wait_for_version(step, timeout=300))
        boxes, mismatched = _reader_boxes(self.reader), 0
        for name, tensor in pulled.assemble(boxes):
            (o0, o1), (s0, s1) = boxes[name]
            want = _full(name, step)[o0 : o0 + s0, o1 : o1 + s1]
            mismatched += int((tensor.cpu() != want).sum())
        return mismatched, self.puller.descriptors


def _nixl() -> bool:
    return importlib.util.find_spec("nixl") is not None


def test_pack_waits_for_work_still_queued_on_the_compute_stream():
    """send_weights can start while the optimizer step is still queued on the compute stream.
    The D2H runs on its own stream, so it has to wait for that work, or it copies stale bytes."""
    import asyncio

    from verl.checkpoint_engine.sharded_pull import SnapshotPublisher, WeightSnapshotRegistry
    from verl.plugin.platform.p2p.loopback import LoopbackEngine
    from verl.workers.engine.hf_shard import HFShardMeta

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    shape = (4096, 4096)
    meta = HFShardMeta("model.layers.0.mlp.down_proj.weight", shape, torch.float32, (0, 0), shape)

    def shards(tensor):
        yield meta.name, tensor, meta

    async def run():
        publisher = SnapshotPublisher(
            WeightSnapshotRegistry(), rank=0, world_size=1, engine_factory=lambda role, **_: LoopbackEngine(role=role)
        )
        try:
            await publisher.publish(shards(torch.ones(shape, device="cuda")), version=1)
            # Load the transpose kernel now: loading it lazily inside pack takes longer than the
            # delay below, and would hide the race this test is about.
            torch.zeros(shape, device="cuda").t().contiguous()
            torch.cuda.synchronize()
            weight = torch.zeros(shape, device="cuda")
            torch.cuda._sleep(int(2e9))  # the optimizer step, still queued when send_weights starts
            weight.fill_(2.0)
            await publisher.publish(shards(weight), version=2)
            slot = next(slot for slot in publisher.slots if slot.version == 2)
            (segment,) = publisher.layout.segments
            assert bool((segment.tensor(slot.buffer) == 2.0).all())
        finally:
            publisher.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode, device",
    [("canonical", "cpu"), ("canonical", "cuda"), ("raw", "cpu")],
)
def test_pull_over_nixl_is_bit_exact(mode, device):
    if not _nixl():
        pytest.skip("nixl is not installed")
    if torch.cuda.device_count() < TRAINERS + READERS:
        pytest.skip(f"needs {TRAINERS + READERS} GPUs")

    ray.init(namespace=REGISTRY, ignore_reinit_error=True)
    try:
        from verl.checkpoint_engine.sharded_pull import RaySnapshotRegistry

        # Hold the non-detached registry in the test driver so rollout/trainer order never matters.
        registry = RaySnapshotRegistry(name=REGISTRY)
        rollouts = [_Rollout.remote(reader, device) for reader in range(READERS)]
        trainers = [_Trainer.remote(rank, mode) for rank in range(TRAINERS)]
        for step in (1, 2, 3):
            ray.get([t.publish.remote(step) for t in trainers])
            for reader, (mismatched, descriptors) in enumerate(ray.get([r.pull.remote(step) for r in rollouts])):
                assert mismatched == 0, f"{mode} reader {reader} step {step}: {mismatched} elements differ"
                # A column band meets every publisher's row band; a row band meets half of them.
                intersections = LAYERS * 2 * (TRAINERS + TRAINERS // READERS)
                if mode == "canonical":
                    # At most one range per intersection, the column bands included.
                    assert descriptors <= intersections, descriptors
                else:
                    # Every row of a column band is its own range.
                    assert descriptors >= LAYERS * 2 * TRAINERS * (HIDDEN // TRAINERS), descriptors
        registry.shutdown()
    finally:
        ray.shutdown()


@pytest.mark.asyncio
async def test_separate_async_through_the_generic_worker():
    """Two FSDP trainers publish, three TP2 rollout replicas pull via the shared PullReceiver."""
    from tests.checkpoint_engine.test_utils import (
        CheckpointEngineWorkerTest,
        MockServerAdapter,
        PullMockServerAdapter,
        create_rollout_worker_group,
        create_trainer_worker_group,
    )
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.single_controller.ray.base import RayResourcePool, split_resource_pool
    from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig

    model_path = os.path.expanduser(os.getenv("VERL_TEST_MODEL", "~/models/Qwen/Qwen3-0.6B"))
    if not _nixl():
        pytest.skip("nixl is not installed")
    if torch.cuda.device_count() < 8 or not os.path.isdir(model_path):
        pytest.skip(f"needs 8 GPUs and {model_path}")

    ray.init(runtime_env={"env_vars": {"VERL_LOGGING_LEVEL": "INFO"}})
    try:
        checkpoint_engine_config = CheckpointEngineConfig(
            backend="sharded_pull", engine_kwargs={"sharded_pull": {"registry_name": "test_sharded_pull_manager"}}
        )
        model_config = HFModelConfig(path=model_path, use_remove_padding=True)
        rollout_config = RolloutConfig(
            name="vllm", tensor_model_parallel_size=2, checkpoint_engine=checkpoint_engine_config
        )

        # An adapter that does not declare "pull_descriptor" in wire_formats must fail fast at worker init.
        bad_actor = (
            ray.remote(num_cpus=1)(CheckpointEngineWorkerTest)
            .options(
                runtime_env={
                    "env_vars": {"RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29599"}
                }
            )
            .remote(
                rollout_config=rollout_config,
                model_config=model_config,
                check_allclose=False,
                server_adapter_cls=MockServerAdapter,
            )
        )
        with pytest.raises(ray.exceptions.RayActorError) as exc_info:
            ray.get(bad_actor.is_leader_rank.remote())
        assert "NotImplementedError" in str(exc_info.value) and "pull_descriptor" in str(exc_info.value)

        resource_pool = RayResourcePool(process_on_nodes=[8], max_colocate_count=3)
        trainer_pool, rollout_pool = split_resource_pool(resource_pool, [2, 6])
        actor_wg = create_trainer_worker_group(trainer_pool, model_config, checkpoint_engine_config, "fsdp2")
        actor_wg.reset()
        rollout, replicas = await create_rollout_worker_group(
            rollout_pool, model_config, rollout_config, True, server_adapter_cls=PullMockServerAdapter
        )

        manager = CheckpointEngineManager(config=checkpoint_engine_config, actor_wg=actor_wg, replicas=replicas)
        job_id = ray.get_runtime_context().get_job_id()
        actor_name = f"test_sharded_pull_manager_{job_id}"
        for step in (1, 2, 3):
            metrics = await manager.update_weights(global_steps=step)
            # The trainer is back as soon as it has published; rollout installs in the background.
            assert any(key.startswith("sharded_pull/") for key in metrics), metrics
            await manager.wait_for_weight_update()
            rollout.check_weights()
        assert ray.get_actor(actor_name) is not None
        manager.close()
        with pytest.raises(ValueError):
            ray.get_actor(actor_name)
    finally:
        ray.shutdown()
