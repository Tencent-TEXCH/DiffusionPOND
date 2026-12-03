"""Stochastic step, terminal transition, pre-drawn innovation, and validation contracts."""

import math
from dataclasses import fields

import pytest
import torch

from visual_rl.training import grpo_sampling, rollout
from visual_rl.training.grpo_sampling import collect_grpo_rollout
from visual_rl.training.rollout import replay_transition


def _predict(state, sigma, rows):
    shape = (-1,) + (1,) * (state.ndim - 1)
    return state.sin() * 0.13 + sigma.reshape(shape) * 0.21 + rows.reshape(shape) * 0.037


def _arguments(**overrides):
    arguments = dict(
        predict=_predict,
        noise=torch.linspace(-1, 1, 72).reshape(12, 2, 3),
        sigmas=torch.tensor([1, 0.9, 0.7, 0.5, 0.3, 0.1, 0]),
        pool=(0, 1, 2, 3, 4),
        count=2,
        selection="random_subset",
        logical_batch_size=4,
        microbatch=3,
        transition_kind="sde",
        likelihood="gaussian",
        noise_level=0.7,
        unselected_noise="ode",
        generator=torch.Generator().manual_seed(17),
    )
    arguments.update(overrides)
    return arguments


@pytest.mark.parametrize("kind", ["sde", "cps"])
@pytest.mark.parametrize("unselected", ["ode", "all"])
@pytest.mark.parametrize("terminal", [0.0, 0.05])
def test_exact_stochastic_steps_and_endpoint_noise(monkeypatch, kind, unselected, terminal):
    real_transition = rollout.flow_transition
    seen = []

    def transition(*args, **kwargs):
        result = real_transition(*args, **kwargs)
        seen.append(
            (kwargs["kind"], result.sample.clone(), result.mean.clone(), result.std.clone())
        )
        return result

    real_collect = grpo_sampling.collect_rollout

    def collect(*args, **kwargs):
        return real_collect(*args, **kwargs, transition_fn=transition)

    monkeypatch.setattr(grpo_sampling, "collect_rollout", collect)
    cache = collect_grpo_rollout(
        **_arguments(
            noise=torch.ones(4, 2),
            microbatch=4,
            selection="fixed",
            pool=(1,),
            count=1,
            sigmas=torch.tensor([1, 0.8, 0.5, terminal]),
            transition_kind=kind,
            unselected_noise=unselected,
        )
    )
    expected = ["ode", kind, "ode"] if unselected == "ode" else [kind] * 3
    if kind == "cps" and terminal == 0:
        expected[-1] = "ode"
    assert [item[0] for item in seen] == expected
    assert cache.stochastic == tuple(i for i, mode in enumerate(expected) if mode != "ode")
    for mode, sample, mean, std in seen:
        if mode == "ode":
            assert torch.equal(sample, mean) and (std == 0).all()
        else:
            assert not torch.equal(sample, mean) and (std > 0).all()
    assert torch.equal(cache.endpoints, seen[-1][1])


def test_sde_terminal_selected_and_cps_positive_terminal_selected():
    for kind, terminal in (("sde", 0.0), ("cps", 0.05)):
        cache = collect_grpo_rollout(
            **_arguments(
                sigmas=torch.tensor([1, 0.8, 0.5, terminal]),
                selection="fixed",
                pool=(2,),
                count=1,
                transition_kind=kind,
            )
        )
        assert (cache.transition_stds > 0).all()
        assert torch.equal(cache.endpoints, cache.next_states[:, 0])
        result = replay_transition(
            cache, cache.old_velocities[:, 0], torch.arange(12), torch.zeros(12).long()
        )
        assert torch.equal(result.log_prob, cache.old_log_probs[:, 0])


def test_innovations_predrawn_fp32_and_cache_storage_independent(monkeypatch):
    real_collect = grpo_sampling.collect_rollout
    args = _arguments(selection="fixed", pool=(1, 3), count=2)
    noise_before, sigmas_before = args["noise"].clone(), args["sigmas"].clone()
    expected_rng = torch.Generator().manual_seed(17)
    captured = []

    def collect(predict, noise, sigmas, **kwargs):
        for step in (1, 3):
            innovation = kwargs["innovations"][step]
            expected = torch.randn((4, 2, 3), generator=expected_rng, dtype=torch.float32)
            assert innovation.dtype == torch.float32
            assert torch.equal(innovation, expected)
        assert torch.equal(args["generator"].get_state(), expected_rng.get_state())
        cache = real_collect(predict, noise, sigmas, **kwargs)
        captured.append((cache, kwargs["innovations"]))
        return cache

    monkeypatch.setattr(grpo_sampling, "collect_rollout", collect)
    result = collect_grpo_rollout(**args)
    snapshots = {
        field.name: getattr(result, field.name).clone()
        for field in fields(result)
        if isinstance(getattr(result, field.name), torch.Tensor)
    }
    assert torch.equal(args["noise"], noise_before) and torch.equal(args["sigmas"], sigmas_before)
    args["noise"].fill_(100)
    args["sigmas"].fill_(100)
    for cache, innovations in captured:
        for name in snapshots:
            value = getattr(cache, name)
            if isinstance(value, torch.Tensor) and name != "sigmas":
                value.fill_(100)
        for innovation in innovations.values():
            innovation.fill_(100)
    for name, snapshot in snapshots.items():
        assert torch.equal(getattr(result, name), snapshot)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"predict": None}, "predict"),
        ({"noise": None}, "noise"),
        ({"noise": torch.ones(12)}, "noise"),
        ({"noise": torch.empty(0, 2)}, "noise"),
        ({"noise": torch.empty(12, 0)}, "noise"),
        ({"noise": torch.ones(12, 2, dtype=torch.long)}, "noise"),
        ({"noise": torch.ones(12, 2, dtype=torch.complex64)}, "noise"),
        ({"noise": torch.full((12, 2), float("nan"))}, "noise"),
        ({"noise": torch.full((12, 2), 1e100, dtype=torch.float64)}, "noise"),
        ({"logical_batch_size": 5}, "divisible"),
        ({"logical_batch_size": 0}, "logical_batch_size"),
        ({"logical_batch_size": True}, "logical_batch_size"),
        ({"logical_batch_size": 4.0}, "logical_batch_size"),
        ({"microbatch": 0}, "microbatch"),
        ({"microbatch": True}, "microbatch"),
        ({"microbatch": 1.5}, "microbatch"),
        ({"sigmas": [1, 0]}, "sigmas"),
        ({"sigmas": torch.tensor([1, 0])}, "sigmas"),
        ({"sigmas": torch.tensor([[1.0, 0.0]])}, "sigmas"),
        ({"sigmas": torch.tensor([1.0, 0.5, 0.5, 0.0])}, "sigmas"),
        ({"sigmas": torch.tensor([1.0, float("nan"), 0.0])}, "sigmas"),
        ({"sigmas": torch.tensor([1.0, 1.0 - 1e-10, 0], dtype=torch.float64)}, "sigmas"),
        ({"selection": "prefix"}, "selection"),
        ({"transition_kind": "ode"}, "transition_kind"),
        ({"likelihood": "ode_mse"}, "likelihood"),
        ({"unselected_noise": "after_window"}, "unselected_noise"),
        ({"noise_level": 0}, "noise_level"),
        ({"noise_level": -0.1}, "noise_level"),
        ({"noise_level": 1.1}, "noise_level"),
        ({"noise_level": float("nan")}, "noise_level"),
        ({"noise_level": float("inf")}, "noise_level"),
        ({"noise_level": True}, "noise_level"),
        ({"noise_level": "0.7"}, "noise_level"),
        ({"generator": None}, "generator"),
        ({"pool": [0, 1]}, "pool"),
        ({"pool": ()}, "pool"),
        ({"pool": (1, 1)}, "pool"),
        ({"pool": (True,)}, "pool"),
        ({"pool": (1.0,)}, "pool"),
        ({"pool": (-1,)}, "pool"),
        ({"pool": (6,)}, "pool"),
        ({"pool": ([],)}, "pool"),
        ({"count": 0}, "count"),
        ({"count": True}, "count"),
        ({"count": 1.5}, "count"),
        ({"count": 6}, "count"),
        ({"selection": "fixed", "count": 1}, "count"),
        ({"selection": "contiguous", "pool": (0, 2, 3)}, "consecutive"),
        ({"selection": "contiguous", "pool": (2, 1, 0)}, "consecutive"),
        ({"transition_kind": "cps", "pool": (1, 5)}, "zero-variance CPS"),
        ({"sigmas": torch.tensor([1.0, 0.0]), "pool": (0,), "count": 1}, "sigma_max"),
    ],
)
def test_invalid_inputs_fail_before_prediction_or_rng(overrides, match):
    def forbidden(*args):
        pytest.fail("prediction called before validation")

    args = _arguments(predict=forbidden)
    generator = args["generator"]
    rng = generator.get_state().clone()
    args.update(overrides)
    with pytest.raises(ValueError, match=match):
        collect_grpo_rollout(**args)
    assert torch.equal(generator.get_state(), rng)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        torch.ones(3),
        torch.ones(3, 2, 3, dtype=torch.long),
        torch.ones(3, 2, 3, dtype=torch.complex64),
        torch.ones(3, 2, 3, device="meta"),
        torch.full((3, 2, 3), float("nan")),
    ],
)
def test_invalid_predict_output(bad):
    with pytest.raises(ValueError, match="predict"):
        collect_grpo_rollout(**_arguments(predict=lambda *args: bad))


def test_underflowed_stochastic_transition_never_falls_back_to_ode():
    with pytest.raises(ValueError, match="zero-variance"):
        collect_grpo_rollout(**_arguments(noise_level=1e-100))
