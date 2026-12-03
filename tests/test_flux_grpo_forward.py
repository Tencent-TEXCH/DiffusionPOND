"""Offline real-asset FLUX GRPO/DPPO forward, rounding, and replay contracts."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml
from fixtures.flux import (  # noqa: F401 -- shared offline asset fixtures
    assert_evaluations,
    assert_tree_equal,
    local_flux_config,
    offline_cpu,
    precision,
    real_flux_pipeline,
    records,
)
from fixtures.sd3 import grpo_config
from fixtures.sd3 import payload

from visual_rl.backends import sd3
from visual_rl.config import ConfigError, load_config
from visual_rl.models import FluxAdapter
from visual_rl.registry import get_backend
from visual_rl.train import main
from visual_rl.training import grpo_sampling, objectives, rollout
from visual_rl.training.image import ConditionedImagePolicy


@pytest.fixture(params=["flow_grpo", "flow_grpo_fast", "flow_dppo"])
def algorithm(request):
    return request.param


@pytest.fixture
def local_flux_grpo_config(local_flux_config, tmp_path, algorithm):  # noqa: F811
    path = local_flux_config
    config = yaml.safe_load(path.read_text())
    recipe_dir = tmp_path / "grpo-recipe"
    recipe_dir.mkdir()
    recipe = grpo_config(recipe_dir, algorithm)
    config["name"] = f"flux-{algorithm}-native-test"
    config["algorithm"] = asdict(recipe.algorithm)
    config["algorithm"]["options"]["updates_per_rollout"] = 1
    config["sampling"]["samples_per_prompt"] = recipe.sampling.samples_per_prompt
    config["sampling"]["options"] = dict(recipe.sampling.options)
    config["sampling"]["options"].pop("shift")
    if algorithm == "flow_dppo":
        config["sampling"]["options"].update(transition_kind="sde", likelihood="gaussian",
                                            selection="fixed", count=2, noise_level=.7)
    config["training"]["max_updates"] = 2
    config["evaluation"]["every_updates"] = 1
    config["runtime"]["checkpoint_every"] = 1
    path.write_text(yaml.safe_dump(config))
    return path


def test_flux_grpo_real_forward_rollout_rounding_replay_inputs_and_times(
        local_flux_grpo_config, precision, algorithm, monkeypatch):  # noqa: F811
    diffusers = pytest.importorskip("diffusers")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    phase = None
    seen = {"rollout": [], "replay": []}
    counts = {"logical_rollouts": 0, "replay": 0, "rounded": 0, "cps_zero_noise": 0,
              "evaluation_batches": 0, "vae": 0, "affine_rounded": 0}
    policy_predict = ConditionedImagePolicy._predict
    forward = diffusers.FluxTransformer2DModel.forward
    collect = grpo_sampling.collect_rollout
    transition = rollout.flow_transition
    replay = objectives.replay_transition
    evaluation_collect = sd3.collect_rollout
    decode = FluxAdapter.decode

    def record_phase(self, state, sigma, rows, *, rollout):
        nonlocal phase
        phase = ("rollout" if rollout else "replay", sigma.detach().clone())
        try:
            return policy_predict(self, state, sigma, rows, rollout=rollout)
        finally:
            phase = None

    def checked_forward(self, *args, **kwargs):
        assert phase is not None
        name, sigma = phase
        state, timestep = kwargs["hidden_states"], kwargs["timestep"]
        assert state.dtype == dtype and state.device.type == "cpu"
        expected_time_dtype = dtype if name == "rollout" else torch.float32
        assert timestep.dtype == expected_time_dtype
        expected_time = (sigma.float() * 1000).to(expected_time_dtype) / 1000
        torch.testing.assert_close(timestep, expected_time, rtol=0, atol=0)
        assert torch.isfinite(state).all()
        seen[name].append(timestep.detach().clone())
        return forward(self, *args, **kwargs)

    def checked_collect(predict, noise, sigmas, **kwargs):
        counts["logical_rollouts"] += 1
        assert noise.dtype == dtype and kwargs["preserve_state_dtype"] is True
        assert kwargs["transition_kind"] == ("cps" if algorithm == "flow_grpo_fast" else "sde")
        assert kwargs["likelihood"] == ("mse" if algorithm == "flow_grpo_fast" else "gaussian")
        assert kwargs["unselected_kind"] == ("ode" if algorithm != "flow_grpo_fast"
                                             else "cps_zero_noise")
        assert kwargs["stochastic"] == (tuple(range(len(sigmas) - 1))
                                         if algorithm == "flow_grpo" else kwargs["selected"])
        observations = []

        def checked_predict(state, sigma, rows):
            # Observe the collector too: an adapter cast must not hide an FP32 trajectory.
            assert state.dtype == dtype
            return predict(state, sigma, rows)

        def capture_transition(*args, **options):
            result = transition(*args, **options)
            assert result.sample.dtype == torch.float32
            observations.append((args[0].detach().clone(), result))
            if options["kind"] == "cps_zero_noise":
                counts["cps_zero_noise"] += 1
                assert options.get("innovation") is None
            return result

        cache = collect(checked_predict, noise, sigmas, transition_fn=capture_transition, **kwargs)
        steps = len(sigmas) - 1
        assert len(observations) == math.ceil(len(noise) / kwargs["microbatch"]) * steps
        for index, (state, result) in enumerate(observations):
            start = (index // steps) * kwargs["microbatch"]
            rows = slice(start, start + len(state))
            step = index % steps
            rounded = result.sample.to(dtype).float()
            if step < steps - 1:
                torch.testing.assert_close(observations[index + 1][0].float(), rounded,
                                           rtol=0, atol=0)
            else:
                torch.testing.assert_close(cache.endpoints[rows], rounded, rtol=0, atol=0)
            if step in cache.selected:
                slot = cache.selected.index(step)
                torch.testing.assert_close(cache.states[rows, slot], state.float(), rtol=0, atol=0)
                torch.testing.assert_close(cache.next_states[rows, slot], rounded, rtol=0, atol=0)
                # Historical old logp belongs to the FP32 sample, before latent rounding.
                torch.testing.assert_close(cache.old_log_probs[rows, slot], result.log_prob,
                                           rtol=0, atol=0)
                counts["rounded"] += int(not torch.equal(result.sample, rounded))
        return cache

    def checked_replay(cache, velocity, rows, slots):
        counts["replay"] += 1
        assert velocity.requires_grad

        def checked_observation(*args, **kwargs):
            observed = kwargs["observed"]
            torch.testing.assert_close(observed, cache.next_states[rows, slots], rtol=0, atol=0)
            assert observed.dtype == torch.float32
            if dtype == torch.bfloat16:
                assert torch.equal(observed, observed.bfloat16().float())
            return transition(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(rollout, "flow_transition", checked_observation)
            result = replay(cache, velocity, rows, slots)
        # Neither rounding nor different forward time precision guarantees ratio == 1.
        assert result.log_prob.requires_grad and torch.isfinite(result.log_prob).all()
        return result

    def checked_evaluation(*args, **kwargs):
        counts["evaluation_batches"] += 1
        assert kwargs["preserve_state_dtype"] is True
        expected_kind = "cps_zero_noise" if algorithm == "flow_grpo_fast" else "ode"
        assert kwargs["unselected_kind"] == expected_kind

        def checked_transition(*a, **options):
            assert options["kind"] == expected_kind
            assert options.get("innovation") is None
            return transition(*a, **options)

        return evaluation_collect(*args, transition_fn=checked_transition, **kwargs)

    def checked_decode(self, endpoints):
        assert self.config.vae_affine_dtype == dtype
        scale, shift = self.config.scaling_factor, self.config.shift_factor
        expected = (endpoints.to(dtype) / scale + shift).float()
        counts["affine_rounded"] += int(not torch.equal(
            expected, endpoints.float() / scale + shift))
        vae_decode = self.vae.decode

        def checked_vae(raw, *args, **kwargs):
            counts["vae"] += 1
            assert raw.dtype == torch.float32
            torch.testing.assert_close(raw, expected, rtol=0, atol=0)
            return vae_decode(raw, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(self.vae, "decode", checked_vae)
            return decode(self, endpoints)

    monkeypatch.setattr(ConditionedImagePolicy, "_predict", record_phase)
    monkeypatch.setattr(diffusers.FluxTransformer2DModel, "forward", checked_forward)
    monkeypatch.setattr(grpo_sampling, "collect_rollout", checked_collect)
    monkeypatch.setattr(objectives, "replay_transition", checked_replay)
    monkeypatch.setattr(sd3, "collect_rollout", checked_evaluation)
    monkeypatch.setattr(FluxAdapter, "decode", checked_decode)
    assert main(["--config", str(local_flux_grpo_config)]) == 0
    assert counts["logical_rollouts"] == 4 and counts["replay"] > 0
    assert counts["evaluation_batches"] == 6 and counts["vae"] == 28
    assert seen["rollout"] and seen["replay"]
    if dtype == torch.bfloat16:
        assert counts["rounded"] > 0
        assert counts["affine_rounded"] > 0
        assert any(not torch.equal(t, t.bfloat16().float()) for t in seen["replay"])
    else:
        assert counts["rounded"] == 0
        assert counts["affine_rounded"] == 0
    assert (counts["cps_zero_noise"] > 0) == (algorithm == "flow_grpo_fast")


@pytest.mark.parametrize("algorithm", ["flow_dppo"])
def test_flux_dppo_actual_objective_and_two_windows_without_ema(
        local_flux_grpo_config, tmp_path, monkeypatch):
    path = local_flux_grpo_config
    config = yaml.safe_load(path.read_text())
    config["algorithm"]["options"]["updates_per_rollout"] = 2
    config["algorithm"]["options"]["evaluation_ema"]["enabled"] = False
    config["training"]["max_updates"] = 4
    config["evaluation"]["every_updates"] = 2
    config["runtime"]["checkpoint_every"] = 2
    path.write_text(yaml.safe_dump(config))
    original = objectives.flowdppo_loss
    calls = []

    def checked_loss(logp, old_logp, mean, old_mean, std, advantage, **kwargs):
        result = original(logp, old_logp, mean, old_mean, std, advantage, **kwargs)
        # Independent transcription of flowdppo_loss.py at research 3ca2a36f.
        # std is the full transition std, not the pre-sqrt(-dt) noise coefficient.
        variance = std.float().reshape((-1,) + (1,) * (mean.ndim - 1)).square()
        kl = ((mean.float() - old_mean.float()).square() / (2 * variance)).flatten(1).mean(1)
        ratio = (logp - old_logp).exp()
        outward = ((ratio > 1) & (advantage > 0)) | ((ratio < 1) & (advantage < 0))
        keep = ~((kl >= kwargs["kl_mask_threshold"]) & outward)
        expected = torch.where(keep, -advantage * ratio, 0.)
        torch.testing.assert_close(result["kl"], kl.detach(), rtol=0, atol=0)
        torch.testing.assert_close(result["per_item_loss"], expected, rtol=0, atol=0)
        gradient, = torch.autograd.grad(result["per_item_loss"].sum(), logp, retain_graph=True)
        torch.testing.assert_close(gradient, torch.where(keep, -advantage * ratio, 0.), rtol=0, atol=0)
        assert advantage.abs().max() <= 5
        calls.append(len(logp))
        return result

    monkeypatch.setattr(objectives, "flowdppo_loss", checked_loss)
    assert main(["--config", str(path)]) == 0
    assert calls
    state = payload(tmp_path / "run")
    assert set(state["stateful"]) == {"prompts"}
    assert state["progress"]["completed_rollouts"] == 2
    assert state["progress"]["optimizer_steps"] == 4
    assert_evaluations(tmp_path / "run", steps=(0, 2, 4))


def test_flux_dppo_example_uses_sde_first_three_actual_kl_and_no_ema():
    directory = Path(__file__).resolve().parents[1] / "configs/examples"
    c = load_config(directory / "flux_dppo_pickscore.yaml")
    assert get_backend(c).name == "flux"
    assert c.algorithm.name == "flow_dppo"
    assert c.sampling.options["transition_kind"] == "sde"
    assert c.sampling.options["likelihood"] == "gaussian"
    assert c.sampling.options["unselected_noise"] == "ode"
    assert c.sampling.options["selection"] == "fixed"
    assert c.sampling.options["pool"] == [0, 1, 2]
    assert c.sampling.options["count"] == 3 and c.sampling.options["noise_level"] == .7
    assert c.algorithm.options["updates_per_rollout"] == 2
    assert c.algorithm.options["loss"] == {"kl_mask_threshold": 1e-5, "advantage_clip": 5.}
    assert c.algorithm.options["evaluation_ema"]["enabled"] is False
    ddp = load_config(directory / "flux_dppo_ddp.yaml")
    assert ddp.runtime.distributed == "ddp"
    assert ddp.algorithm == c.algorithm and ddp.sampling == c.sampling
