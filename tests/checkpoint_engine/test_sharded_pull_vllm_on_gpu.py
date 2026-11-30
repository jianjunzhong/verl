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
"""``sharded_pull`` into real vLLM workers: FSDP2 trainers publish, the workers pull for themselves.

Every vLLM parameter is zeroed before a sync and must be bit-exact again afterwards, so nothing
may be left to a stale value: boxed names are written in place out of the pull buffer (the dim-1
ones untransposed on the way), the rest go through ``load_weights``.

MODEL_PATH=~/models/Qwen/Qwen3-0.6B pytest -s tests/checkpoint_engine/test_sharded_pull_vllm_on_gpu.py
"""

import os

import pytest
import ray

from tests.checkpoint_engine.test_utils import create_trainer_worker_group
from verl.utils.device import get_torch_device

pytest.importorskip("vllm")

_ngpus = get_torch_device().device_count()


def _snapshot_and_zero(self):
    model = self.model_runner.model
    self._test_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        p.data.zero_()


def _mismatches(self):
    import torch

    model = self.model_runner.model
    return [n for n, p in model.named_parameters() if not torch.equal(p, self._test_before[n])]


def _receiver_metrics(self):
    receiver = getattr(self, "_pull_receiver", None)
    return None if receiver is None else receiver.last_metrics


@pytest.mark.asyncio
@pytest.mark.parametrize("box_source", ["plan_loads", None])
async def test_sharded_pull_into_vllm_server(box_source, num_trainer=2, rollout_tp=2, num_replicas=2):
    """CheckpointEngineManager -> CheckpointEngineWorker -> vLLM ServerAdapter ->
    ``update_weights_from_pull`` in every vLLM worker, then generation."""
    from hydra import compose, initialize_config_dir

    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.single_controller.ray import RayResourcePool
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.tokenizer import normalize_token_ids
    from verl.workers.rollout.llm_server import LLMServerManager

    if num_trainer + rollout_tp * num_replicas > _ngpus:
        pytest.skip("not enough GPUs")
    with initialize_config_dir(config_dir=os.path.abspath("verl/trainer/config")):
        config = compose(config_name="ppo_trainer")
    config.actor_rollout_ref.model.path = os.path.expanduser(os.environ.get("MODEL_PATH", "~/models/Qwen/Qwen3-0.6B"))
    rollout = config.actor_rollout_ref.rollout
    rollout.name = "vllm"
    rollout.tensor_model_parallel_size = rollout_tp
    rollout.nnodes, rollout.n_gpus_per_node = 1, rollout_tp * num_replicas
    rollout.gpu_memory_utilization = 0.3
    rollout.enforce_eager = True
    rollout.load_format = "auto"  # the snapshot to compare against must be the real weights
    rollout.free_cache_engine = False  # the test reads parameters between syncs, so keep them resident
    rollout.checkpoint_engine.backend = "sharded_pull"
    rollout.checkpoint_engine.engine_kwargs = {"sharded_pull": {"box_source": box_source}}
    config.trainer.n_gpus_per_node, config.trainer.nnodes = num_trainer, 1

    ray.init(
        runtime_env={
            "env_vars": {
                "VERL_LOGGING_LEVEL": "INFO",
                "NCCL_NVLS_ENABLE": "0",
                "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",  # collective_rpc with test functions
            }
        }
    )
    try:
        model_config = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        ckpt_config = omega_conf_to_dataclass(rollout.checkpoint_engine)
        trainer_pool = RayResourcePool(process_on_nodes=[num_trainer], max_colocate_count=3)
        actor_wg = create_trainer_worker_group(trainer_pool, model_config, ckpt_config, strategy="fsdp2")
        actor_wg.reset()
        llm_server_manager = await LLMServerManager.create(config=config)
        replicas = llm_server_manager.get_replicas()
        manager = CheckpointEngineManager(config=ckpt_config, actor_wg=actor_wg, replicas=replicas)

        servers = [s for r in replicas for s in r.servers]
        prompt = [{"role": "user", "content": "How to make a sandwich?"}]
        prompt_ids = normalize_token_ids(
            model_config.tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True)
        )
        client = llm_server_manager.get_client()
        for step in range(1, 4):
            ray.get([s.collective_rpc.remote(_snapshot_and_zero) for s in servers])
            await manager.update_weights(global_steps=step)
            await manager.wait_for_weight_update()
            mismatches = ray.get([s.collective_rpc.remote(_mismatches) for s in servers])
            assert mismatches == [[[]] * rollout_tp] * len(servers), mismatches
            metrics = ray.get(servers[0].collective_rpc.remote(_receiver_metrics))[0]
            print(f"step {step}: {metrics}")
            assert metrics["box_source"] == "plan_loads" and metrics["boxed_names"] > 0
            output = await client.generate(
                request_id=f"test_{step}", prompt_ids=prompt_ids, sampling_params={"temperature": 0.0, "max_tokens": 32}
            )
            assert output.extra_fields["global_steps"] == step
            assert len(output.token_ids) > 0
        manager.close()
    finally:
        ray.shutdown()
