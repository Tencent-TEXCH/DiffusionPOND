from types import SimpleNamespace

import numpy as np
import pytest
import torch
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker


def outputs(score=0.75):
    return [
        SimpleNamespace(
            prompt_ids=torch.tensor([[1, 2]]),
            response_diffusion_output=torch.full((1, 3, 4, 4), i, dtype=torch.uint8),
            response_logprobs=None,
            reward_score=score,
            num_turns=2,
            metrics=AgentLoopMetrics(),
            extra_fields={
                "latents_clean": torch.full((1, 8), float(i)),
                "prompt_embeds": torch.ones(1, 2, 4),
                "reward_extra_info": {"reward/quality": 0.75},
            },
        )
        for i in range(2)
    ]


def test_omitting_response_preserves_training_fields_and_rewards():
    worker = object.__new__(DiffusionAgentLoopWorker)
    uids = {"uid": np.array(["p", "p"])}
    full = worker._postprocess(outputs(), uids)
    compact = worker._postprocess(outputs(), uids, return_responses=False)
    assert "responses" in full.batch
    assert "responses" not in compact.batch
    assert len(compact) == len(full) == 2
    assert set(compact.batch.keys()) == set(full.batch.keys()) - {"responses"}
    for key in compact.batch.keys():
        torch.testing.assert_close(compact.batch[key], full.batch[key], rtol=0, atol=0)
    assert compact.meta_info == full.meta_info
    for key in full.non_tensor_batch:
        np.testing.assert_equal(compact.non_tensor_batch[key], full.non_tensor_batch[key])


def test_omitting_response_requires_completed_reward():
    worker = object.__new__(DiffusionAgentLoopWorker)
    with pytest.raises(ValueError, match="before reward scoring"):
        worker._postprocess(outputs(score=None), return_responses=False)


def test_default_output_preserves_pixels_without_reward():
    worker = object.__new__(DiffusionAgentLoopWorker)
    result = worker._postprocess(outputs(score=None))
    assert result.batch["responses"].dtype == torch.uint8
    assert result.batch["responses"].shape == (2, 3, 4, 4)
    assert "rm_scores" not in result.batch


@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
async def test_validation_keeps_responses_even_when_training_omits_them(validate):
    from unittest.mock import AsyncMock

    from omegaconf import OmegaConf
    from verl import DataProto

    worker = object.__new__(DiffusionAgentLoopWorker)
    worker.rollout_config = OmegaConf.create({
        "pipeline": {}, "algo": {}, "calculate_log_probs": False,
        "agent": {"default_agent_loop": "diffusion_single_turn"},
        "val_kwargs": {"pipeline": {}, "algo": {}, "seed": 42},
    })
    worker._run_agent_loop = AsyncMock(side_effect=outputs())
    batch = DataProto.from_dict(
        non_tensors={"uid": np.array(["p", "p"])},
        meta_info={"validate": validate, "global_steps": 1, "return_responses": False},
    )
    result = await worker.generate_sequences(batch)
    assert ("responses" in result.batch) is validate
    assert torch.equal(result.batch["rm_scores"], torch.full((2, 1), 0.75))
