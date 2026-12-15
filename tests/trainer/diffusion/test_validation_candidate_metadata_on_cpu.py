"""Grouped validation rewards retain candidate identity across worker splits."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("diffusers")

from verl_omni.trainer.diffusion.ray_diffusion_trainer import BaseRayDiffusionTrainer  # noqa: E402


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("existing_uids", [False, True])
def test_validation_provides_grouped_reward_candidate_identity(workers, existing_uids):
    data = {
        "prompts": torch.ones(2, 3, dtype=torch.long),
        "reward_model": np.array([{"ground_truth": "first"}, {"ground_truth": "second"}], dtype=object),
    }
    if existing_uids:
        data["uid"] = np.array(["first-prompt", "second-prompt"], dtype=object)

    class StopBeforeInference(Exception):
        pass

    def check_reward_groups(batch):
        groups = {}
        for chunk in batch.chunk(workers):
            uids = chunk.non_tensor_batch["uid"]
            indices = chunk.non_tensor_batch["_rollout_seed_global_idx"]
            for uid, index in zip(uids, indices, strict=True):
                groups.setdefault(uid, set()).add(int(index))
        assert len(groups) == 2
        assert all(len(indices) == 4 for indices in groups.values())
        assert len(set.union(*groups.values())) == 8
        if existing_uids:
            assert set(groups) == {"first-prompt", "second-prompt"}
        assert batch.meta_info["validate"] and batch.meta_info["global_steps"] == 0
        raise StopBeforeInference

    trainer = SimpleNamespace(
        config=OmegaConf.create({"actor_rollout_ref": {"rollout": {
            "val_kwargs": {"n": 4}, "agent": {"num_workers": workers}
        }}}),
        val_dataloader=[data],
        global_steps=0,
        _get_gen_batch=lambda batch: batch,
        async_rollout_manager=SimpleNamespace(generate_sequences=check_reward_groups),
    )
    with pytest.raises(StopBeforeInference):
        BaseRayDiffusionTrainer._validate(trainer)
