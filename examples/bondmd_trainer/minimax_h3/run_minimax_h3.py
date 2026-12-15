"""Launch H3 BoNDMD from a single Hydra configuration."""

import json
import urllib.request
from pathlib import Path

import hydra
from omegaconf import OmegaConf


def model_sampling(manifest_path, steps, key):
    from verl_omni.pipelines.minimax_h3_bondmd.pika_schedule import load_pika_schedule

    value = load_pika_schedule(manifest_path, steps)[key]
    return OmegaConf.create(value) if isinstance(value, list) else value


def model_lora(manifest_path, key):
    from verl_omni.pipelines.minimax_h3_bondmd.pika_schedule import load_pika_lora_config

    value = load_pika_lora_config(manifest_path)[key]
    return OmegaConf.create(value) if isinstance(value, list) else value


def policy_adapters():
    from verl_omni.workers.config.diffusion.bondmd import POLICY_STATE_ADAPTERS

    return OmegaConf.create(list(POLICY_STATE_ADAPTERS))


def register_model_resolver():
    OmegaConf.register_new_resolver("pika_schedule", model_sampling, replace=True)
    OmegaConf.register_new_resolver("pika_lora", model_lora, replace=True)
    OmegaConf.register_new_resolver("bondmd_adapters", policy_adapters, replace=True)


def check_reward_service(endpoint, group_size):
    with urllib.request.urlopen(
        endpoint.rstrip("/") + "/health", timeout=5
    ) as response:
        health = json.load(response)
    expected = {
        "status": "healthy",
        "group_size": group_size,
        "bidirectional": True,
        "pairs_per_group": group_size * (group_size - 1),
        "reward_protocol": "va_judger_bi033_avfix_v1",
    }
    if any(health.get(key) != value for key, value in expected.items()):
        raise RuntimeError(
            f"Training requires the updated bidirectional VA-Judger service: {health}"
        )


def main():
    register_model_resolver()
    config_dir = str(Path(__file__).resolve().parents[3] / "verl_omni/trainer/config")

    @hydra.main(config_path=config_dir, config_name="bondmd_h3", version_base=None)
    def launch(config):
        OmegaConf.resolve(config)
        reward = config.reward.reward_functions.get("va_judger")
        if reward is not None and reward.weight:
            if config.actor_rollout_ref.model.bondmd.online_reward:
                raise ValueError("VA-Judger requires comparison groups; singleton online_reward must be false")
            check_reward_service(reward.endpoint, reward.group_size)
        from verl_omni.trainer.main_diffusion import main as train

        train(config)

    launch()


if __name__ == "__main__":
    main()
