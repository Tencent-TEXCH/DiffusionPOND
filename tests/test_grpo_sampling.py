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


@pytest.mark.parametrize("selection", ["fixed", "contiguous", "random_subset"])
@pytest.mark.parametrize("kind", ["sde", "cps"])
@pytest.mark.parametrize("likelihood", ["gaussian", "mse"])
@pytest.mark.parametrize("unselected", ["ode", "all"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_physical_microbatch_invariance_and_replay(selection, kind, likelihood, unselected, dtype):
    arguments = _arguments(
        selection=selection,
        count=5 if selection == "fixed" else 2,
        transition_kind=kind,
        likelihood=likelihood,
        unselected_noise=unselected,
    )
    arguments["noise"] = arguments["noise"].to(dtype).requires_grad_()
    arguments["sigmas"].requires_grad_()
    noise_before = arguments["noise"].detach().clone()
    sigmas_before = arguments["sigmas"].detach().clone()
    global_rng = torch.get_rng_state().clone()
    baseline = None
    for microbatch in (1, 3, 4, 99):
        generator = torch.Generator().manual_seed(17)
        calls = []

        def predict(state, sigma, rows):
            assert not torch.is_grad_enabled()
            assert not state.requires_grad and not sigma.requires_grad
            assert sigma.dtype == torch.float32
            assert state.dtype == (
                dtype if bool((sigma == arguments["sigmas"][0]).all()) else torch.float32
            )
            assert len(state) <= min(microbatch, arguments["logical_batch_size"])
            assert rows.dtype == torch.long and rows.device == state.device
            calls.append(rows.clone())
            return _predict(state, sigma, rows)

        cache = collect_grpo_rollout(
            **dict(arguments, microbatch=microbatch, generator=generator, predict=predict)
        )
        assert len(calls) == 3 * math.ceil(4 / microbatch) * 6
        assert set(torch.cat(calls).tolist()) == set(range(12))
        for field in fields(cache):
            value = getattr(cache, field.name)
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cpu" and not value.requires_grad
                assert value.dtype == (
                    torch.long if field.name == "step_indices" else torch.float32
                )
        if baseline is None:
            baseline, rng = cache, generator.get_state().clone()
        else:
            assert torch.equal(generator.get_state(), rng)
            for field in fields(cache):
                actual, expected = getattr(cache, field.name), getattr(baseline, field.name)
                if isinstance(actual, torch.Tensor):
                    assert torch.equal(actual, expected), field.name
                else:
                    assert actual == expected
        rows = torch.arange(12).repeat_interleave(arguments["count"])
        slots = torch.arange(arguments["count"]).repeat(12)
        velocity = cache.old_velocities[rows, slots].clone().requires_grad_()
        result = replay_transition(cache, velocity, rows, slots)
        torch.testing.assert_close(
            result.log_prob, cache.old_log_probs[rows, slots], rtol=0, atol=0
        )
        torch.testing.assert_close(result.mean, cache.old_means[rows, slots], rtol=0, atol=0)
        result.log_prob.sum().backward()
        assert velocity.grad is not None and torch.isfinite(velocity.grad).all()
    assert torch.equal(global_rng, torch.get_rng_state())
    assert torch.equal(arguments["noise"], noise_before)
    assert torch.equal(arguments["sigmas"], sigmas_before)
    assert arguments["noise"].grad is arguments["sigmas"].grad is None
    for start in range(0, 12, 4):
        assert torch.equal(
            baseline.step_indices[start : start + 4],
            baseline.step_indices[start].expand(4, -1),
        )
    assert baseline.selected == tuple(baseline.step_indices[0].tolist())


@pytest.mark.parametrize("kind", ["sde", "cps"])
@pytest.mark.parametrize("likelihood", ["gaussian", "mse"])
@pytest.mark.parametrize("unselected", ["ode", "all"])
@pytest.mark.parametrize("selection", ["contiguous", "random_subset"])
def test_independent_reference_trajectory(kind, likelihood, unselected, selection):
    """Canonical constant-noise SDE/CPS formulas, without production helpers."""
    args = _arguments(
        transition_kind=kind,
        likelihood=likelihood,
        unselected_noise=unselected,
        selection=selection,
    )
    reference_rng = torch.Generator().manual_seed(17)
    actual = collect_grpo_rollout(**args)
    expected_indices = []
    union = set()
    for start in range(0, 12, 4):
        if selection == "contiguous":
            offset = int(torch.randint(len(args["pool"]) - 1, (), generator=reference_rng))
            selected = args["pool"][offset : offset + 2]
        else:
            selected = tuple(
                sorted(
                    args["pool"][i]
                    for i in torch.randperm(len(args["pool"]), generator=reference_rng)[:2].tolist()
                )
            )
        expected_indices.extend([selected] * 4)
        stochastic = set(range(5 if kind == "cps" else 6)) if unselected == "all" else set(selected)
        union.update(stochastic)
        innovations = {
            i: torch.randn((4, 2, 3), generator=reference_rng, dtype=torch.float32)
            for i in sorted(stochastic)
        }
        state = args["noise"][start : start + 4].clone()
        for i in range(6):
            s, t = args["sigmas"][i : i + 2].tolist()
            dt = t - s
            velocity = _predict(state, torch.full((4,), s), torch.arange(start, start + 4))
            if i not in stochastic:
                following = state + dt * velocity
            else:
                if kind == "sde":
                    guard = float(args["sigmas"][1]) if s == 1 else s
                    diffusion = math.sqrt(s / (1 - guard)) * args["noise_level"]
                    mean = state * (1 + diffusion**2 / (2 * s) * dt)
                    mean += velocity * (1 + diffusion**2 * (1 - s) / (2 * s)) * dt
                    std = diffusion * math.sqrt(-dt)
                else:
                    std = t * math.sin(args["noise_level"] * math.pi / 2)
                    clean = state - s * velocity
                    noise_estimate = state + (1 - s) * velocity
                    mean = clean * (1 - t) + noise_estimate * math.sqrt(max(t * t - std * std, 0))
                following = mean + std * innovations[i]
                if i in selected:
                    slot = selected.index(i)
                    rows = slice(start, start + 4)
                    torch.testing.assert_close(
                        actual.states[rows, slot], state, atol=5e-7, rtol=2e-6
                    )
                    torch.testing.assert_close(actual.next_states[rows, slot], following)
                    torch.testing.assert_close(actual.old_means[rows, slot], mean)
                    torch.testing.assert_close(
                        actual.transition_stds[rows, slot], torch.full((4,), std)
                    )
                    logp = -(following - mean).square()
                    if likelihood == "gaussian":
                        logp = logp / (2 * std * std) - math.log(std) - math.log(2 * math.pi) / 2
                    torch.testing.assert_close(
                        actual.old_log_probs[rows, slot],
                        logp.flatten(1).mean(1),
                        atol=3e-6,
                        rtol=2e-5,
                    )
            state = following
        torch.testing.assert_close(actual.endpoints[start : start + 4], state)
    assert torch.equal(actual.step_indices, torch.tensor(expected_indices))
    assert actual.stochastic == tuple(sorted(union))
    assert torch.equal(args["generator"].get_state(), reference_rng.get_state())


def test_contiguous_draws_include_every_valid_window(monkeypatch):
    real_randint = torch.randint
    bounds = []

    def randint(high, *args, **kwargs):
        bounds.append(high)
        return real_randint(high, *args, **kwargs)

    monkeypatch.setattr(torch, "randint", randint)
    cache = collect_grpo_rollout(
        **_arguments(
            noise=torch.zeros(64, 2),
            logical_batch_size=1,
            selection="contiguous",
            pool=(1, 2, 3, 4),
            count=2,
        )
    )
    assert bounds == [3] * 64
    assert set(map(tuple, cache.step_indices.tolist())) == {(1, 2), (2, 3), (3, 4)}


def test_each_logical_batch_draws_its_own_window(monkeypatch):
    offsets = iter((0, 2, 1))
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor(next(offsets)))
    cache = collect_grpo_rollout(**_arguments(selection="contiguous", pool=(1, 2, 3, 4)))
    expected = torch.tensor([[1, 2]] * 4 + [[3, 4]] * 4 + [[2, 3]] * 4)
    assert torch.equal(cache.step_indices, expected)
    rows = torch.tensor([0, 4, 8, 5, 10])
    slots = torch.tensor([0, 0, 0, 1, 1])
    assert torch.equal(cache.indices(rows, slots), expected[rows, slots])
    velocity = _predict(cache.states[rows, slots], cache.sigmas[expected[rows, slots]], rows)
    assert torch.equal(velocity, cache.old_velocities[rows, slots])
    replay = replay_transition(cache, velocity, rows, slots)
    assert torch.equal(replay.log_prob, cache.old_log_probs[rows, slots])


def test_fixed_order_single_window_and_full_subset():
    fixed = collect_grpo_rollout(**_arguments(selection="fixed", pool=(4, 1, 0), count=3))
    assert fixed.selected == (4, 1, 0)
    assert torch.equal(fixed.step_indices, torch.tensor([4, 1, 0]).repeat(12, 1))
    contiguous = collect_grpo_rollout(**_arguments(selection="contiguous", count=5))
    subset = collect_grpo_rollout(**_arguments(selection="random_subset", count=5))
    assert torch.equal(contiguous.step_indices, subset.step_indices)
    with pytest.raises(ValueError, match="row-specific"):
        fixed.slot(4)


