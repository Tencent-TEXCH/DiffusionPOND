"""POND kernels, rollout, score adapters and config contract (CPU)."""


import pytest
import torch

from visual_rl.algorithms.pond import (
    batch_std,
    bon_fm_samples,
    dmd_target,
    fake_fm_samples,
    flow_pair,
    optimality_weights,
    ranked,
    subset_scores,
)
from visual_rl.training.pond import euler_rollout


def test_dmd_target_moves_towards_real_score():
    generated = torch.randn(2, 4, 3, 3)
    noisy, time, _ = flow_pair(generated, shift=3.0, generator=torch.Generator().manual_seed(0))
    real = torch.randn_like(generated)
    target, gap = dmd_target(generated, noisy, time, real, real)
    torch.testing.assert_close(target, generated)
    assert gap == 0
    fake = real + 1
    target, _ = dmd_target(generated, noisy, time, fake, real)
    t = time.view(-1, 1, 1, 1)
    real_x0, fake_x0 = noisy - t * real, noisy - t * fake
    # Gradient of 0.5||x - target||^2 is x - target, parallel to fake_x0 - real_x0.
    step = generated - target
    assert (step * (fake_x0 - real_x0)).sum() > 0
    assert not target.requires_grad


def test_sample_weights_sum_to_one_per_prompt():
    x = [torch.zeros(1)] * 3
    for rho in (0.0, 0.5, 1.0):
        assert sum(w for _, w in fake_fm_samples(x[0], x[:2], rho)) == pytest.approx(1)
    for k in (1, 2, 3):
        samples = bon_fm_samples(x[:k])
        assert len(samples) == k
        assert sum(w for _, w in samples) == pytest.approx(1)
        assert all(w == pytest.approx(1 / k) for _, w in samples)


def test_optimality_weights_use_existing_scale_and_selected_sets():
    scores = torch.tensor([-1.5, -0.5, 0.5, 1.5], requires_grad=True)
    top, bottom = ranked(scores, 2, 2)
    positive, negative = optimality_weights(scores, top, bottom)
    assert positive == pytest.approx([4 / 7, 3 / 7])
    assert negative == pytest.approx([4 / 7, 3 / 7])
    x = list(range(5))
    for rho in (0., 0.5, 1.):
        fake = fake_fm_samples(x[0], x[1:3], rho, negative)
        assert sum(w for _, w in fake) == pytest.approx(1)
        if rho > 0:
            assert [w for _, w in fake[-2:]] == pytest.approx([rho * w for w in negative])
    assert bon_fm_samples(x[3:], positive) == list(zip(x[3:], positive))


@pytest.mark.parametrize("scores", [[5., 5., 5., 5.], [-1., 0., 0., 1.]])
def test_optimality_ties_and_single_selection(scores):
    scores = torch.tensor(scores)
    top, bottom = ranked(scores, 1, 1)
    assert optimality_weights(scores, top, bottom) == ([1.0], [1.0])
    if scores.min() == scores.max():
        top, bottom = ranked(scores, 2, 2)
        assert optimality_weights(scores, top, bottom) == ([0.5, 0.5], [0.5, 0.5])


def test_optimality_reuses_multireward_subset_scores():
    raw = {"a": torch.tensor([0., 1., 2., 3.]), "b": torch.tensor([3., 2., 0., 1.])}
    weights = {"a": 1., "b": 3.}
    scores = subset_scores(raw, weights, {"a": 2., "b": 4.})
    expected = ((raw["a"] - 1.5) / 2 + 3 * (raw["b"] - 1.5) / 4) / 4
    torch.testing.assert_close(scores, expected)
    top, bottom = ranked(scores, 2, 2)
    positive, negative = optimality_weights(scores, top, bottom)
    q = 0.5 + 0.5 * expected.double().clamp(-1, 1)
    assert positive == pytest.approx((q[top] / q[top].sum()).tolist())
    assert negative == pytest.approx(((1 - q[bottom]) / (1 - q[bottom]).sum()).tolist())


def test_ranked_is_stable_on_ties_and_disjoint():
    top, bottom = ranked(torch.tensor([1.0, 3.0, 3.0, 0.0]), 1, 1)
    assert top == [1] and bottom == [3]
    top, bottom = ranked(torch.tensor([2.0, 2.0, 2.0]), 1, 1)
    assert top == [0] and bottom == [0]  # all tied: config forbids overlap only via k


def test_subset_scores_center_in_subset_and_use_batch_std():
    raw = {"a": torch.tensor([0.0, 2.0, 4.0, 6.0]), "b": torch.tensor([1.0, 1.0, 1.0, 5.0])}
    weights = {"a": 1.0, "b": 3.0, "c": 0.0}
    std = batch_std({**raw, "c": torch.zeros(4)}, weights)
    assert set(std) == {"a", "b"}
    subset = {name: value[:3] for name, value in raw.items()}
    scores = subset_scores(subset, weights, std)
    expected = ((subset["a"] - 2) / std["a"] + 3 * (subset["b"] - 1) / std["b"]) / 4
    torch.testing.assert_close(scores, expected.float())


def test_euler_rollout_matches_ode_and_differentiates_last_step_only():
    weight = torch.nn.Parameter(torch.tensor(0.5))
    calls = []

    def predict(state, sigma, rows):
        calls.append(torch.is_grad_enabled())
        return state * weight

    sigmas = torch.tensor([1.0, 0.75, 0.4, 0.0])
    noise = torch.randn(3, 2)
    cleans = []
    clean = euler_rollout(predict, noise, sigmas, torch.arange(3), steps=3, grad=True, history=cleans)
    state = noise.clone()
    for s, n in zip(sigmas[:-1], sigmas[1:]):
        state = state + (n - s) * state * 0.5
    torch.testing.assert_close(clean.detach(), state)
    assert calls == [False, False, True] and len(cleans) == 3
    clean.sum().backward()
    assert weight.grad is not None
    early = euler_rollout(predict, noise, sigmas, torch.arange(3), steps=2)
    torch.testing.assert_close(early, cleans[1])


def test_renoise_per_video_rng_matches_individual_sampling():
    from visual_rl.training.pond import renoise_rollout

    seeds = [3, 7, 11, 19, 23]
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    noise = torch.cat([torch.randn(1, 2, 3, generator=g) for g in generators])
    sigmas = torch.tensor([1., .8, .5, .2, 0.])

    def predict(state, times, rows):
        return state.float() * .2 + rows[:, None, None] * .01

    actual = renoise_rollout(predict, noise, sigmas, torch.arange(5), steps=4,
                             generator=generators)
    for row, seed in enumerate(seeds):
        generator = torch.Generator().manual_seed(seed)
        expected = renoise_rollout(predict, torch.randn(1, 2, 3, generator=generator), sigmas,
                                   torch.tensor([row]), steps=4, generator=generator)
        assert torch.equal(actual[row:row + 1], expected)
        assert torch.equal(generators[row].get_state(), generator.get_state())


def test_renoise_rollout_state_dtype_is_selectable():
    from visual_rl.training.pond import renoise_rollout

    sigmas = torch.tensor([1., .8, .5, .2, 0.])

    def predict(state, times, rows):
        return state.float() * .2

    def run(dtype):
        noise = torch.randn(3, 2, 3, generator=torch.Generator().manual_seed(0))
        return renoise_rollout(predict, noise, sigmas, torch.arange(3), steps=4,
                               generator=torch.Generator().manual_seed(1), dtype=dtype)

    narrow, wide = run(torch.float32), run(torch.float64)
    assert narrow.dtype == torch.float32 and wide.dtype == torch.float64
    # Only the state widens; the same noise draws feed both rollouts.
    torch.testing.assert_close(wide.float(), narrow, atol=1e-6, rtol=0)


def test_batched_fm_update_matches_per_sample_loss():
    from visual_rl.training.pond import fm_update

    weight = torch.nn.Parameter(torch.randn(4, 4))

    class Scores:
        def activate(self, name):
            pass

        def step(self, name):
            grad = weight.grad.clone()
            weight.grad = None
            return grad

    def predict(noisy, time, rows):
        return torch.einsum("bchw,cd->bdhw", noisy, weight) * (1 + rows.view(-1, 1, 1, 1))

    x = torch.randn(5, 4, 3, 3)
    sets = [[(x[0], 0.5), (x[1], 0.5)], [(x[2], 1.0)], [(x[3], 0.25), (x[4], 0.75)]]
    results = [fm_update(Scores(), "s", predict, sets, shift=3.0, microbatch=m,
                         generator=torch.Generator().manual_seed(0)) for m in (1, 2, 8)]
    noisy, time, velocity = flow_pair(x, shift=3.0, generator=torch.Generator().manual_seed(0))
    rows, w = torch.tensor([0, 0, 1, 2, 2]), torch.tensor([0.5, 0.5, 1.0, 0.25, 0.75]) / 3
    expected = sum(w[i] * torch.nn.functional.mse_loss(predict(noisy[i:i + 1], time[i:i + 1], rows[i:i + 1]),
                                                       velocity[i:i + 1]) for i in range(5))
    expected.backward()
    for loss, grad in results:
        assert loss == pytest.approx(float(expected), rel=1e-5)
        torch.testing.assert_close(grad, weight.grad)


