"""AnyFlow time conditioning, native Wan reuse and sampling contracts."""

from types import SimpleNamespace as NS

import pytest
import torch
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

from visual_rl.backends.wan_t2v import conditioned_policy
from visual_rl.models.wan_anyflow import (
    AnyFlowTransformer3DModel,
    flowmap_rollout,
    flowmap_schedule,
)


def tiny(**kwargs):
    return AnyFlowTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        text_dim=12,
        freq_dim=8,
        ffn_dim=48,
        num_layers=1,
        rope_max_seq_len=16,
        **kwargs,
    )


def test_zero_gate_is_native_wan():
    model = tiny(gate_value=0).eval()
    native = WanTransformer3DModel.from_config(model.config).eval()
    native.load_state_dict(
        {k: v for k, v in model.state_dict().items() if ".delta_embedder." not in k}
    )
    x, t, r, text = (
        torch.randn(2, 4, 3, 4, 4),
        torch.tensor([900.0, 500.0]),
        torch.tensor([400.0, 0.0]),
        torch.randn(2, 5, 12),
    )
    torch.testing.assert_close(
        model(x, t, text, r_timestep=r).sample, native(x, t, text).sample, atol=0, rtol=0
    )


def test_target_time_weights_roundtrip_and_gradients(tmp_path):
    model = tiny().eval()
    with torch.no_grad():
        model.condition_embedder.delta_embedder.linear_2.weight.add_(0.2)
    model.save_pretrained(tmp_path)
    loaded, info = AnyFlowTransformer3DModel.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, loaded.state_dict()[k], atol=0, rtol=0)
    x, t, text = torch.randn(1, 4, 3, 4, 4), torch.tensor([900.0]), torch.randn(1, 5, 12)
    a = loaded(x, t, text, r_timestep=torch.zeros_like(t)).sample
    b = loaded(x, t, text, r_timestep=t).sample
    assert not torch.allclose(a, b)
    a.square().mean().backward()
    assert loaded.condition_embedder.delta_embedder.linear_2.weight.grad.norm() > 0


def test_flowmap_passes_next_time_and_only_last_forward_has_grad():
    calls = []
    weight = torch.tensor(2.0, requires_grad=True)

    def predict(x, t, rows, *, target_sigma):
        calls.append((t.clone(), target_sigma.clone(), torch.is_grad_enabled()))
        return weight * (t + target_sigma).view(-1, 1).expand_as(x)

    sigmas = flowmap_schedule(4, 5)
    y = flowmap_rollout(predict, torch.ones(2, 3), sigmas, torch.arange(2), steps=4, grad=True)
    expected = torch.ones(2, 3)
    for t, r in zip(sigmas[:-1], sigmas[1:]):
        expected -= 2 * (t - r).float() * (t + r).float()
    torch.testing.assert_close(y, expected)
    assert [c[2] for c in calls] == [False, False, False, True]
    y.sum().backward()
    torch.testing.assert_close(weight.grad, -6 * sigmas[-2].float().square())


def test_score_policy_uses_instantaneous_time():
    class Transformer(torch.nn.Module):
        config = NS(deltatime_type="r")

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(()))
            self.times = []

        def forward(self, hidden_states, timestep, r_timestep, **kwargs):
            self.times.append((timestep, r_timestep))
            return (hidden_states + self.p,)

    model = Transformer()
    adapter = NS(transformer=model, trainable_module=model, config=NS(cfg_scale=None))
    predict = conditioned_policy(adapter, torch.zeros(1, 2, 3))
    x = torch.ones(1, 4, 1, 2, 2)
    t = torch.tensor([0.7])
    rows = torch.tensor([0])
    predict(x, t, rows)
    assert torch.equal(*model.times[-1])
    predict(x, t, rows, target_sigma=torch.tensor([0.2]))
    torch.testing.assert_close(model.times[-1][1], torch.tensor([200.0]))


@pytest.mark.parametrize("steps,shift", [(0, 5), (2, 0), (2, float("nan"))])
def test_invalid_schedule(steps, shift):
    with pytest.raises(ValueError):
        flowmap_schedule(steps, shift)


def test_flowmap_rejects_incomplete_trajectory():
    with pytest.raises(ValueError, match="complete flow-map"):
        flowmap_rollout(
            None, torch.ones(1), flowmap_schedule(4), torch.arange(1), steps=3, history=[]
        )


def test_official_bidirectional_forward_when_reference_is_available():
    reference = pytest.importorskip("far.models.transformer_far_wan_model")
    torch.manual_seed(42)
    model = tiny().eval()
    official = reference.FAR_Wan_Transformer3DModel.from_config(
        model.config, gate_value=model.config.gate_value, deltatime_type=model.config.deltatime_type
    ).eval()
    official.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 4, 3, 4, 4)
    t, r = torch.tensor([1000.0, 500.0]), torch.tensor([700.0, 0.0])
    text = torch.randn(2, 5, 12)
    with torch.no_grad():
        actual = model(x, t, text, r_timestep=r).sample
        expected = official(
            hidden_states=x.transpose(1, 2),
            timestep=t[:, None].expand(-1, 3),
            r_timestep=r[:, None].expand(-1, 3),
            encoder_hidden_states=text,
            is_causal=False,
            return_dict=False,
        )[0].transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_explicit_grid_and_default_four_step_schedule():
    expected = torch.tensor([1., .9375, 5/6, .625, 0.], dtype=torch.float64)
    torch.testing.assert_close(flowmap_schedule(4, 5), expected)
    actual = flowmap_schedule(2, sigmas=[1., .625, 0.])
    torch.testing.assert_close(actual, expected[[0, 3, 4]])


@pytest.mark.parametrize("nodes", [[1., 0.], [1., .5, .6], [1., 1., 0.],
                                  [.9, .5, 0.], [1., float("nan"), 0.]])
def test_invalid_explicit_grid(nodes):
    with pytest.raises(ValueError, match="sigmas"):
        flowmap_schedule(2, sigmas=nodes)


@pytest.mark.parametrize("nodes", [[1., .625, 0.], [1., .9375, 5/6, .625, 0.]])
def test_clean_replay_uses_final_endpoint_fresh_noise_and_zero_target(nodes):
    from visual_rl.backends.wan_t2v import AnyFlowT2VFamily
    family = AnyFlowT2VFamily()
    weight = torch.nn.Parameter(torch.tensor(.2))
    calls = []
    def predict(x, t, rows, *, target_sigma):
        calls.append((x.detach().clone(), t.clone(), target_sigma.clone(), torch.is_grad_enabled()))
        return weight * x + (t + target_sigma).float()[:, None]
    times = flowmap_schedule(len(nodes)-1, sigmas=nodes)
    rows = torch.arange(2)
    history = []
    online = family.rollout(predict, torch.ones(2, 3), times, rows,
                            steps=len(nodes)-1, history=history, generator=torch.Generator().manual_seed(42))
    cached = family.replay_clean(online, history, -1)
    torch.testing.assert_close(cached, online, rtol=0, atol=0)
    assert len(history) == len(nodes)-1 and not cached.requires_grad
    assert all(torch.equal(call[2], torch.zeros(2, dtype=call[2].dtype)) for call in calls)
    assert not any(call[3] for call in calls)
    rng = torch.Generator().manual_seed(123)
    reference_rng = torch.Generator().set_state(rng.get_state())
    t = times[-2].float()
    expected_state = (1-t)*cached + t*torch.randn(cached.shape, generator=reference_rng)
    expected = expected_state - t * (weight*expected_state + t)
    expected.square().sum().backward()
    expected_grad = weight.grad.clone()
    weight.grad = None
    calls.clear()
    replay = family.replay(predict, cached, times[-2], rows, generator=rng)
    replay.square().sum().backward()
    assert len(calls) == 1 and calls[0][3]
    torch.testing.assert_close(calls[0][0], expected_state, rtol=0, atol=0)
    assert torch.equal(calls[0][2], torch.zeros(2))
    torch.testing.assert_close(replay, expected, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, expected_grad, rtol=0, atol=0)
    assert torch.equal(rng.get_state(), reference_rng.get_state())


@pytest.mark.parametrize("step,index", [(1,0),(2,1),(-1,3),(-2,2)])
def test_clean_cache_selection_is_shared_and_configurable(step,index):
    from visual_rl.backends.wan_t2v import AnyFlowT2VFamily, WanT2VFamily
    history = [torch.full((2,3), float(i), requires_grad=True) for i in range(4)]
    for family in (AnyFlowT2VFamily(), WanT2VFamily()):
        cached = family.replay_clean(history[-1], history, step)
        torch.testing.assert_close(cached, history[index])
        assert not cached.requires_grad


def test_anyflow_rollout_matches_shared_renoise_sampler():
    from visual_rl.backends.wan_t2v import AnyFlowT2VFamily
    from visual_rl.training.pond import renoise_rollout
    family = AnyFlowT2VFamily()
    def predict(x, t, rows, *, target_sigma):
        assert not target_sigma.any()
        return .2*x + t.float()[:,None]
    noise = torch.ones(2,3)
    times = flowmap_schedule(2, sigmas=[1., .625, 0.])
    actual = family.rollout(predict, noise, times, torch.arange(2), steps=2,
                            generator=torch.Generator().manual_seed(19))
    expected = renoise_rollout(lambda x,t,rows: .2*x+t.float()[:,None], noise, times,
                              torch.arange(2), steps=2, generator=torch.Generator().manual_seed(19))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_train_and_eval_share_flowmap_with_clean_replay():
    from visual_rl.backends.wan_t2v import pond_family

    c = NS(model=NS(name="wan_t2v", options={"rollout_mode": "anyflow", "anyflow_sampler": "flowmap"}),
           sampling=NS(steps=4, options={"shift": 5.0}), evaluation=NS(sampling_steps=4, shift=None))
    family = pond_family(c)
    times = family.sigmas(c, "cpu")
    inputs, rows = torch.ones(1, 2), torch.arange(1)
    targets = []
    def predict(x, t, idx, *, target_sigma):
        targets.append(target_sigma.item())
        return torch.ones_like(x)

    rng = torch.Generator().manual_seed(19)
    history = []
    out = family.rollout(predict, inputs, times, rows, steps=4, generator=rng, history=history)
    assert targets == times[1:].tolist()
    assert len(history) == 1
    torch.testing.assert_close(family.replay_clean(out, history, -1), out)
    targets.clear()
    family.replay(predict, out, times[-2], rows, generator=rng)
    assert targets == [0.0]
    targets.clear()
    family.evaluation_sample(c, predict, inputs, generator=rng)
    assert targets == times[1:].tolist()


def test_flowmap_replay_renoises_video_batch_at_per_sample_times():
    from visual_rl.backends.wan_t2v import AnyFlowT2VFamily

    clean = torch.arange(48.).reshape(3, 2, 2, 2, 2).requires_grad_()
    times = torch.tensor([.9375, 1., .625])
    rows = torch.arange(len(clean))
    weight = torch.nn.Parameter(torch.tensor(.25))
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(12))
    expected_state = torch.stack([(1 - t) * x + t * z for t, x, z in zip(times, clean.detach(), noise)])

    def predict(x, t, prompt_rows, *, target_sigma):
        torch.testing.assert_close(x, expected_state, rtol=0, atol=0)
        assert torch.equal(t, times) and torch.equal(prompt_rows, rows)
        assert torch.equal(target_sigma, torch.zeros_like(t))
        return weight * x

    out = AnyFlowT2VFamily("flowmap").replay(predict, clean, times, rows, generator=torch.Generator().manual_seed(12))
    expected = torch.stack([x - t * (.25 * x) for x, t in zip(expected_state, times)])
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    out.sum().backward()
    torch.testing.assert_close(weight.grad, -sum(t * x.sum() for x, t in zip(expected_state, times)))
    assert clean.grad is None


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize("strategy", ["last", "random"])
def test_fresh_flowmap_gradient_budget_and_target(depth, strategy):
    from visual_rl.backends.wan_t2v import AnyFlowT2VFamily
    from visual_rl.training.pond.loop import _fresh_generator_sample

    family = AnyFlowT2VFamily("flowmap")
    sigmas = flowmap_schedule(depth, shift=5)
    rows = torch.arange(2)
    ctx = NS(c=NS(), a=NS(generator_replay_clean_step=None), family=family, sigmas=sigmas, generator=torch.Generator().manual_seed(8))
    family.noise = lambda *args: torch.ones(2, 3)
    calls = []
    weight = torch.nn.Parameter(torch.tensor(.2))

    def predict(x, t, prompt_rows, *, target_sigma):
        calls.append((t.clone(), target_sigma.clone(), torch.is_grad_enabled()))
        assert torch.equal(rows, prompt_rows)
        return weight * x

    chosen = sigmas[[0, depth - 1]] if strategy == "random" else None
    indices = torch.tensor([0, depth - 1]) if strategy == "random" else None
    out = _fresh_generator_sample(ctx, predict, rows, depth, indices)
    assert [grad for _, _, grad in calls] == [False] * (depth - 1) + [True]
    for i, (t, r, _) in enumerate(calls):
        expected_t = chosen if strategy == "random" and i == depth - 1 else sigmas[i].expand_as(t)
        clean_prefix = strategy == "random" and i == depth - 2
        expected_r = torch.zeros_like(r) if clean_prefix else sigmas[i + 1].expand_as(r)
        torch.testing.assert_close(t, expected_t.to(t))
        torch.testing.assert_close(r, expected_r.to(r))
    out.sum().backward()
    assert weight.grad is not None and weight.grad.abs() > 0
