"""Regression tests for silent reward, checkpoint, export and optimizer failures."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model
from verl import DataProto

from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker
from verl_omni.trainer.diffusion.bondmd import prepare_buffer
from verl_omni.utils.fsdp_utils import collect_lora_params
from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine
from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine

ADAPTERS = ("default", "old", "fake_score", "bon_fake_score")


def tiny_adapters():
    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False)), LoraConfig(r=2, lora_alpha=2, target_modules=["0"])
    )
    for adapter in ADAPTERS[1:]:
        model.add_adapter(adapter, LoraConfig(r=2, lora_alpha=2, target_modules=["0"]))
    return model


def test_reward_error_survives_samples_and_worker_concat():
    from tests.reward_loop.test_multi_reward_manager_on_cpu import (
        DUMMY_REWARDS_PATH,
        _build_manager,
        _make_single_data,
        reward_fixed_score,
        reward_raises,
    )

    manager = _build_manager(
        {
            "clap": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score"},
            "imagebind": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score"},
        }
    )
    results = []
    for fn in (reward_fixed_score, reward_raises):
        manager._sub_rewards[0]["fn"] = fn
        results.append(manager.loop.run_until_complete(manager.run_single(_make_single_data())))
    assert [r["reward_extra_info"]["reward/clap/errors"] for r in results] == [0, 1]

    def postprocess(indices):
        outputs = [
            NS(
                prompt_ids=torch.ones(1, 3, dtype=torch.long),
                response_diffusion_output=torch.zeros(1, 3, 4, 4, dtype=torch.uint8),
                response_logprobs=None,
                reward_score=results[i]["reward_score"],
                num_turns=1,
                metrics=NS(model_dump=lambda: {}),
                extra_fields={"reward_extra_info": results[i]["reward_extra_info"], "latents_clean": torch.ones(1, 8)},
            )
            for i in indices
        ]
        return DiffusionAgentLoopWorker._postprocess(
            NS(), outputs, {"uid": np.array(["same"] * len(indices), dtype=object)}
        )

    cfg = NS(
        actor_rollout_ref=NS(
            model=NS(bondmd=NS(buffer_size=2, reward_group_normalization=False, rollout_early_exit=False)),
            rollout=NS(n=2),
        ),
        reward=NS(reward_functions={}),
    )
    for batch in (postprocess([0, 1]), DataProto.concat([postprocess([0]), postprocess([1])])):
        assert batch.non_tensor_batch["reward/clap/errors"].tolist() == [0, 1]
        with pytest.raises(RuntimeError, match="reward/clap/errors"):
            prepare_buffer(batch, batch.batch["rm_scores"].squeeze(-1), cfg)
    valid = postprocess([0, 0])
    assert prepare_buffer(valid, valid.batch["rm_scores"].squeeze(-1), cfg).batch["candidate_rewards"].shape == (1, 2)


@pytest.mark.parametrize("missing_adapter", [None, *ADAPTERS])
@pytest.mark.parametrize("matrix", ["lora_A", "lora_B"])
def test_resume_requires_every_adapter_key(tmp_path, monkeypatch, missing_adapter, matrix):
    import verl.utils.checkpoint.fsdp_checkpoint_manager as checkpoint

    model = tiny_adapters()
    state = {k: torch.full_like(v, 5.0) for k, v in model.state_dict().items() if "lora_" in k}
    if missing_adapter is not None:
        deleted = next(k for k in state if f"{matrix}.{missing_adapter}." in k)
        del state[deleted]
    torch.save(state, tmp_path / "model_world_size_1_rank_0.pt")
    monkeypatch.setattr(checkpoint, "get_fsdp_state_ctx", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(checkpoint, "copy_to_local", lambda path: path)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    manager = NS(
        model=model,
        rank=0,
        world_size=1,
        should_load_model=True,
        should_load_optimizer=False,
        should_load_extra=False,
        is_lora_only_state_dict=checkpoint.FSDPCheckpointManager.is_lora_only_state_dict,
    )
    manager.load_checkpoint = lambda **kw: checkpoint.FSDPCheckpointManager.load_checkpoint(manager, **kw)
    engine = NS(module=model, checkpoint_manager=manager, _is_offload_param=False, _is_offload_optimizer=False)
    if missing_adapter is not None:
        with pytest.raises(ValueError, match="Incomplete LoRA checkpoint") as error:
            DiffusersFSDPEngine.load_checkpoint(engine, str(tmp_path), del_local_after_load=False)
        assert deleted in str(error.value)
    else:
        DiffusersFSDPEngine.load_checkpoint(engine, str(tmp_path), del_local_after_load=False)
        assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items())
    assert not model._load_state_dict_post_hooks


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_export_rejects_partial_nonempty_adapter(monkeypatch, adapter):
    import verl_omni.utils.fsdp_utils as fsdp_utils

    model = tiny_adapters()
    full = {
        k.replace(f".{adapter}.", "."): v for k, v in model.named_parameters() if "lora_" in k and f".{adapter}." in k
    }
    monkeypatch.setattr(fsdp_utils, "fsdp_version", lambda _: 2)
    monkeypatch.setattr(fsdp_utils, "_layered_summon_lora_params_diffusers", lambda *a, **kw: full.copy())
    exported = collect_lora_params(model, True, True, is_diffusers=True, adapter_name=adapter)
    assert set(exported) == set(full)
    del full[next(iter(full))]
    with pytest.raises(RuntimeError, match="Incomplete LoRA export"):
        collect_lora_params(model, True, True, is_diffusers=True, adapter_name=adapter)


def test_missing_active_gradients_never_step_optimizer(monkeypatch):
    import verl_omni.workers.engine.fsdp.bondmd_impl as impl

    monkeypatch.setattr(impl, "fsdp2_clip_grad_norm_", torch.nn.utils.clip_grad_norm_)
    parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(3)]
    names = ("default", "fake_score", "bon_fake_score")
    optimizer = torch.optim.AdamW([{"name": n, "params": [p]} for n, p in zip(names, parameters, strict=True)], lr=0.01)
    engine = NS(optimizer=optimizer, optimizer_config=NS(clip_grad=1.0))
    parameters[1].grad = torch.ones(2)
    with pytest.raises(RuntimeError, match="bon_fake_score"):
        BoNDMDDiffusersFSDPEngine._checked_step(engine, {"fake_score", "bon_fake_score"})
    assert not optimizer.state
    assert all(torch.equal(p, torch.ones(2)) for p in parameters)
    # A real zero gradient is valid. Inactive groups must not acquire Adam state.
    parameters[0].grad = torch.zeros(2)
    assert BoNDMDDiffusersFSDPEngine._checked_step(engine, {"default"}) == 0
    assert set(optimizer.state) == {parameters[0]}
    assert all(p.grad is None for p in parameters)
