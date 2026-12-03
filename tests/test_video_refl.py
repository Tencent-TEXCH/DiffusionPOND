import pytest
import torch

from visual_rl.training.rollout import collect_rollout
from visual_rl.training.update import accumulated_step
from visual_rl.training.video_refl import ReFLObjective


def test_final_step_stopped_vjp_equals_direct_policy_gradient():
    model = torch.nn.Linear(3, 3, bias=False)
    torch.manual_seed(9)
    noise = torch.randn(2, 3)
    sigmas = torch.tensor([1., .8, .3, 0.])

    def predict(state, time, rows):
        return model(state)

    cache = collect_rollout(predict, noise, sigmas, selected=(2,), microbatch=2)
    endpoint = cache.endpoints.detach().requires_grad_()
    losses = endpoint.square().mean(1)
    gradient, = torch.autograd.grad(losses.sum(), endpoint)
    objective = ReFLObjective(cache, predict, gradient, losses.detach(), torch.device("cpu"))
    actual = objective([0, 1])
    states = cache.states[:, 0]
    direct_endpoint = states - .3 * model(states)
    expected = direct_endpoint.square().mean(1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.mean(), model.weight)[0],
                              torch.autograd.grad(expected.mean(), model.weight)[0], atol=1e-7, rtol=1e-6)
    # No unrequested normalization of either the endpoint cotangent or pixels.
    scaled = ReFLObjective(cache, predict, 3 * gradient, 3 * losses.detach(), torch.device("cpu"))
    expected_gradient = torch.autograd.grad(objective([0, 1]).mean(), model.weight)[0]
    torch.testing.assert_close(torch.autograd.grad(scaled([0, 1]).mean(), model.weight)[0], 3 * expected_gradient)
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        objective([0, 1])


def test_zero_global_refl_gradient_rejected_before_optimizer_update():
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.1, weight_decay=.1)
    initial = model.weight.detach().clone()
    with pytest.raises(RuntimeError, match="nonzero policy gradient"):
        accumulated_step(model, optimizer, [0], lambda items: model.weight.flatten() * 0,
                         microbatch=1, denominator=1, max_grad_norm=1, require_nonzero_grad=True)
    assert torch.equal(model.weight, initial)
    assert not optimizer.state


def test_renoise_replay_matches_canonical_sampler_gradient_and_microbatch():
    from visual_rl.sampling import trigflow_to_rf_schedule
    from visual_rl.training.pond import renoise_rollout
    from visual_rl.training.video_refl import collect_renoise

    torch.manual_seed(19)
    model = torch.nn.Linear(3, 3, bias=False)
    noise = torch.randn(2, 3)
    sigmas = trigflow_to_rf_schedule(1600., [1.3, 1., .6]).float()
    seeds = [31, 47]
    calls = []

    def predict(state, times, rows):
        calls.append(torch.is_grad_enabled())
        return model(state)

    cache = collect_renoise(predict, noise, sigmas, seeds=seeds, microbatch=2, device='cpu')
    assert calls == [False, False, False, False]
    single = collect_renoise(predict, noise, sigmas, seeds=seeds, microbatch=1, device='cpu')
    torch.testing.assert_close(single.endpoints, cache.endpoints)
    torch.testing.assert_close(single.states, cache.states)
    calls.clear()
    expected = renoise_rollout(predict, noise, sigmas, torch.arange(2), steps=4,
                          generator=[torch.Generator().manual_seed(s) for s in seeds], grad=True)
    assert calls == [False, False, False, True]
    torch.testing.assert_close(cache.endpoints, expected.detach(), atol=0, rtol=0)
    endpoint = cache.endpoints.detach().requires_grad_()
    losses = endpoint.square().mean(1)
    cotangent, = torch.autograd.grad(losses.sum(), endpoint)
    objective = ReFLObjective(cache, predict, cotangent, losses.detach(), torch.device('cpu'))
    actual = objective([0, 1])
    torch.testing.assert_close(torch.autograd.grad(actual.mean(), model.weight)[0],
                              torch.autograd.grad(expected.square().mean(), model.weight)[0])


def test_reward_weight_sum_only_normalizes_loss(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from visual_rl.training import refl_vjp, video_refl

    scales = []
    def staged(*args, reward_loss_scale, **kwargs):
        scales.append(reward_loss_scale)
        return torch.ones(1, 3), torch.zeros(1), {}
    monkeypatch.setattr(refl_vjp, 'staged_latent_vjp', staged)
    c = SimpleNamespace(algorithm=SimpleNamespace(options={'reward_loss_scale': 1.}),
        model=SimpleNamespace(name='hunyuan_public'), sampling=SimpleNamespace(fps=16.),
        training=SimpleNamespace(precision='bf16'), reward=SimpleNamespace(weights={'MQ': 1., 'TA': 3., 'VQ': 0.}))
    parts = SimpleNamespace(adapter=SimpleNamespace(transformer=torch.nn.Linear(3, 3)), scorer=None)
    cache = SimpleNamespace(endpoints=torch.ones(1, 3))
    video_refl.prepare_objective(c, parts, cache, None, ['prompt'], 'cpu')
    assert scales == [.25]
    assert c.reward.weights == {'MQ': 1., 'TA': 3., 'VQ': 0.}
