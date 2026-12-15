"""Online FM targets must be fresh, prompt-aligned, and separate from EMA."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from verl import DataProto

from verl_omni.trainer.diffusion.bondmd import attach_online_targets
from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig
from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine


def batches():
    cfg = BoNDMDConfig(buffer_size=4, score_updates=5, online_samples_per_prompt=2, fake_worst_mix_ratio=0.5)
    config = NS(actor_rollout_ref=NS(model=NS(bondmd=cfg, pipeline=NS(num_inference_steps=6))))
    candidate = DataProto.from_dict(
        tensors={"candidate_latents": torch.full((2, 4, 8), -99.0), "latent_meta": torch.ones(2, 6, dtype=torch.long)},
        non_tensors={"uid": np.array(["a", "b"], dtype=object)},
    )
    online = DataProto.from_dict(
        tensors={
            "latents_clean": torch.arange(32).float().reshape(4, 8),
            "bondmd_online_replay": torch.arange(32).float().reshape(4, 8) + 100,
            "latent_meta": torch.ones(4, 6, dtype=torch.long),
        },
        non_tensors={"uid": np.array(["a", "a", "b", "b"], dtype=object), "global_steps": np.array([9] * 4)},
        meta_info={"bondmd_policy": "default", "bondmd_step": 9},
    )
    return candidate, online, config


def test_online_targets_not_ema_and_replay_aligned():
    candidate, online, config = batches()
    attach_online_targets(candidate, online, config, 9)
    assert torch.equal(candidate.batch["score_online_latents"], online.batch["latents_clean"].reshape(2, 2, 8))
    assert torch.equal(candidate.batch["score_online_replay"], online.batch["bondmd_online_replay"].reshape(2, 2, 8))
    assert torch.all(candidate.batch["candidate_latents"] == -99)


@pytest.mark.parametrize("fault", ["ema", "stale", "version", "uid", "nonfinite", "geometry"])
def test_bad_online_targets_rejected(fault):
    candidate, online, config = batches()
    if fault == "ema":
        online.meta_info["bondmd_policy"] = "old"
    if fault == "stale":
        online.meta_info["bondmd_step"] = 8
    if fault == "version":
        online.non_tensor_batch["global_steps"][0] = 8
    if fault == "uid":
        online.non_tensor_batch["uid"] = online.non_tensor_batch["uid"][::-1]
    if fault == "nonfinite":
        online.batch["latents_clean"][0, 0] = float("nan")
    if fault == "geometry":
        online.batch["latent_meta"][0, 0] = 2
    with pytest.raises(ValueError):
        attach_online_targets(candidate, online, config, 9)


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.5, 1.0])
def test_score_uses_corresponding_online_sample_without_generate(rho):
    candidate, online, config = batches()
    attach_online_targets(candidate, online, config, 9)
    config.actor_rollout_ref.model.bondmd = replace(
        config.actor_rollout_ref.model.bondmd, fake_worst_mix_ratio=rho, bottom_k=2
    )
    batch = candidate.batch
    batch["candidate_rewards"] = torch.tensor([[1.0, 2.0, 3.0, 4.0]]).repeat(2, 1)

    class Engine:
        model_config = config.actor_rollout_ref.model
        _backward_scores = BoNDMDDiffusersFSDPEngine._backward_scores

        def use_adapter(self, adapter):
            from contextlib import nullcontext

            return nullcontext()

        def _generate(self, *args, **kwargs):
            raise AssertionError("Online sampling must not run on the actor")

        def _backward_fm_set(self, batch, samples, weights, n_micro):
            self.calls.append((samples, weights))
            return torch.zeros(3), torch.zeros(len(samples), len(batch))

        def _log_fm_losses(self, *args):
            pass

    engine = Engine()
    engine.calls = []
    for inner in range(5):
        engine._backward_scores(batch, 1, lambda *args: None, online_index=inner)
        samples, weights = engine.calls[inner * 2]
        expected = []
        if rho < 1:
            assert torch.equal(samples[0], batch["score_online_latents"][:, inner % 2])
            expected.append(1 - rho)
        if rho > 0:
            assert all(torch.all(x == -99) for x in samples[-2:])
            expected.extend([rho / 2] * 2)
        torch.testing.assert_close(weights, torch.tensor(expected)[:, None].expand(-1, 2))
        # Check the actual training weights, including their backward contribution.
        losses = torch.ones_like(weights, requires_grad=True)
        (losses * weights).sum().backward()
        torch.testing.assert_close(losses.grad, weights)



@pytest.mark.parametrize("fail", [False, True])
def test_policy_export_restored_even_on_sync_failure(monkeypatch, fail):
    import asyncio

    from verl.checkpoint_engine import CheckpointEngineManager

    from verl_omni.workers.checkpoint_engine import OmniCheckpointEngineManager

    class Workers:
        policy = "old"

        def set_rollout_adapter(self, policy):
            previous = self.policy
            self.policy = policy
            return [previous] * 8

    workers = Workers()
    manager = object.__new__(OmniCheckpointEngineManager)
    manager.backend, manager.actor_wg = "naive", workers

    async def sync(self, global_steps):
        assert workers.policy == "default"
        if fail:
            raise RuntimeError("test transfer failure")

    monkeypatch.setattr(CheckpointEngineManager, "update_weights", sync)

    async def run():
        await OmniCheckpointEngineManager.update_weights(manager, 9, adapter_name="default")

    if fail:
        with pytest.raises(RuntimeError, match="test transfer failure"):
            asyncio.run(run())
    else:
        asyncio.run(run())
    assert workers.policy == "old"


def test_latent_only_online_requests_never_call_reward():
    import asyncio

    from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker

    worker = NS(config=NS(actor_rollout_ref=NS(model=NS(algorithm="bondmd"))))
    # No reward worker/output attributes: touching them would fail this test.
    asyncio.run(
        DiffusionAgentLoopWorker._compute_score(worker, None, None, None, {"bondmd_score_online": True}, validate=False)
    )
    with pytest.raises(ValueError):
        asyncio.run(
            DiffusionAgentLoopWorker._compute_score(
                worker, None, None, None, {"bondmd_score_online": True}, validate=True
            )
        )


@pytest.mark.parametrize("enabled,rho,replay", [(False, 0.5, True), (True, 1.0, False)])
def test_unneeded_online_rollout_is_noop(enabled, rho, replay):
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer

    cfg = BoNDMDConfig(score_online_rollout=enabled, fake_worst_mix_ratio=rho, clean_trajectory_replay=replay)
    trainer = NS(config=NS(actor_rollout_ref=NS(model=NS(bondmd=cfg))))
    # No manager or actor is needed: sleeping can overlap rewards even without online targets.
    assert DirectPreferenceRayTrainer._bondmd_online_rollout(trainer, None) is None

@pytest.mark.parametrize('name', ['online_samples_per_prompt', 'generator_replay_samples', 'score_updates'])
@pytest.mark.parametrize('value', [0, -1, 1.5, True])
def test_independent_counts_require_positive_integers(name, value):
    with pytest.raises(ValueError, match=name):
        BoNDMDConfig(**{name: value})


@pytest.mark.parametrize('chunk', [None, 1, 2, 3])
@pytest.mark.parametrize('n_micro', [1, 2])
@pytest.mark.parametrize('requested,expected', [(1, 1), (2, 2), (8, 4)])
def test_generator_replays_average_gradients_and_use_actual_pool(requested, expected, n_micro, chunk):
    engine = object.__new__(BoNDMDDiffusersFSDPEngine)
    engine.model_config = NS(bondmd=BoNDMDConfig(generator_replay_samples=requested, score_updates=1, generator_replay_chunk_size=chunk))
    weight = torch.nn.Parameter(torch.tensor(2.0))
    seen = []
    def backward(batch, n_micro, log, *, replay, depth, replay_batch_size, indices):
        assert indices is None
        seen.extend(replay.split(replay_batch_size))
        loss = (weight * replay).mean()
        (loss / n_micro).backward()
        return loss.detach() / n_micro, replay
    engine._backward_generator_sample = backward
    cache = [torch.full((2, 3), float(i + 1)) for i in range(4)]
    from tensordict import TensorDict
    batch = TensorDict({"latent_meta": torch.ones(2, 1)}, batch_size=[2])
    logs = {}
    loss, preview = engine._backward_generator(batch, n_micro, lambda k,v: logs.update({k:v}), cache=cache)
    assert len(seen) == expected
    assert logs['bondmd/generator_replay_samples'] == expected
    torch.testing.assert_close(weight.grad, torch.stack(seen).mean() / n_micro)
    torch.testing.assert_close(loss, 2 * torch.stack(seen).mean() / n_micro)
    torch.testing.assert_close(preview, seen[0])
    if expected > 1:
        assert all(len(set(x)) == expected for x in torch.stack(seen)[:, :, 0].T.tolist())


def test_rollout_request_count_is_independent_of_score_updates():
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer

    cfg = BoNDMDConfig(online_samples_per_prompt=2, score_updates=7, generator_replay_samples=8)
    requests, exports = [], []
    def generate(batch):
        requests.append(batch)
        return DataProto()
    trainer = NS(
        config=NS(actor_rollout_ref=NS(model=NS(bondmd=cfg, pipeline=NS(num_inference_steps=2)), rollout=NS(seed=42))), global_steps=9,
        checkpoint_manager=NS(update_weights=lambda step, **kw: exports.append((step, kw))),
        async_rollout_manager=NS(generate_sequences=generate),
    )
    prompts = DataProto(non_tensor_batch={'uid': np.array(['a', 'b'], dtype=object)})
    output = DirectPreferenceRayTrainer._bondmd_online_rollout(trainer, prompts)
    assert len(requests[0]) == 4
    assert requests[0].non_tensor_batch['uid'].tolist() == ['a', 'a', 'b', 'b']
    assert exports == [(9, {'adapter_name': 'default'})]
    assert output.meta_info == {'bondmd_policy': 'default', 'bondmd_step': 9}


@pytest.mark.parametrize("replay_count", [1, 2])
def test_actor_receives_corresponding_input_and_node_for_each_online_seed(replay_count):
    candidate, online, config = batches()
    cfg = replace(config.actor_rollout_ref.model.bondmd, generator_renoise_time_strategy="random",
                  generator_replay_noise_strategy="exact", generator_replay_samples=replay_count)
    config.actor_rollout_ref.model.bondmd = cfg
    with pytest.raises(ValueError, match="did not return"):
        attach_online_targets(candidate, online, config, 9)
    online.batch["bondmd_replay_node"] = torch.tensor([0,1,1,0])
    attach_online_targets(candidate, online, config, 9)
    from tensordict import TensorDict
    batch = TensorDict({"latent_meta": torch.ones(2,1)}, batch_size=[2])
    engine = object.__new__(BoNDMDDiffusersFSDPEngine)
    engine.model_config = config.actor_rollout_ref.model
    consumed = []
    def consume(batch, n_micro, log, *, replay, depth, replay_batch_size, indices):
        for row in range(len(batch)):
            idx = int((replay[row, 0].item() - 100) // 8)
            assert indices[row] == online.batch["bondmd_replay_node"][idx]
            consumed.append(idx)
        return 0., replay
    engine._backward_generator_sample = consume
    engine._backward_generator(batch,1,lambda *_:None,
                               cache=candidate.batch["score_online_replay"].unbind(1),
                               node_pool=candidate.batch["score_online_nodes"])
    if replay_count == 2:
        assert sorted(consumed) == list(range(len(online)))
