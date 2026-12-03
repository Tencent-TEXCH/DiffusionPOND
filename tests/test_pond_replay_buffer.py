"""POND replay buffer packing, budget, and noise-toggle contracts."""
from types import SimpleNamespace as NS

import pytest
import torch

from visual_rl.training.pond import renoise_rollout, replay_last_step
from visual_rl.training.pond.loop import Family, OnlineBatch, Options


def family_stub(**kwargs):
    class Stub(NS):
        replay_cached = Family.replay_cached

    return Stub(replay_clean=Family.replay_clean, replay=Family.replay, replay_random=Family.replay,
              new_rollout_history=Family.new_rollout_history,
              replay_metrics=Family.replay_metrics, **kwargs)


def generator_update(ctx, rollout, buffer, depth, step, rng):
    from visual_rl.training.pond import loop

    replay = loop._select_replay(buffer, ctx.a.generator_replay_samples, len(rollout.prompts), rng)
    return loop._generator_update(ctx, rollout, replay, depth, step, rng)


def options(**overrides):
    return Options(**{"bon_n": 4, "fake_steps": 1, "ema_decay": 1., "fake_lr": 1e-3, "score_lora": {},
                      **overrides})


@pytest.mark.parametrize('replays', [1, 2, 4, 8])
@pytest.mark.parametrize('cache_count', [1, 3, 4])
@pytest.mark.parametrize('microbatch', [1, 2, 4, 20])
@pytest.mark.parametrize('teacher_weight', [0., .7])
def test_generator_replay_accumulates_mean_gradient_once(replays, cache_count, microbatch, teacher_weight, monkeypatch):
    check_generator_replay(replays, cache_count, microbatch, teacher_weight, monkeypatch)


@pytest.mark.parametrize('depth', [1, 2, 3, 4])
@pytest.mark.parametrize('microbatch', [1, 5, 20])
def test_random_replay_draws_one_scheduled_time_per_trajectory(depth, microbatch, monkeypatch):
    check_generator_replay(4, 4, microbatch, 0., monkeypatch, random_depth=depth)


def check_generator_replay(replays, cache_count, microbatch, teacher_weight, monkeypatch, *, random_depth=None):
    """Independent full-batch oracle, including uneven/cross-replay microbatches."""
    from visual_rl.training.pond import loop as backend
    weight = torch.nn.Parameter(torch.tensor(.2))
    states, selected, times = [], [], []
    def predict(x, t, rows):
        states.append(x.detach().clone())
        times.append(t.clone())
        return weight * x
    scores = NS(use_generator=lambda: None, expect_generator=lambda: None,
                activate=lambda name: None, expect=lambda name: None, adapter=object())
    parts = NS(adapter=object(), scores=scores, teacher=object() if teacher_weight else None)
    def policy(adapter, conditioning, **kwargs):
        return predict if adapter is parts.adapter else lambda x, t, rows: .1 * x
    def no_sampling(*args, **kwargs):
        pytest.fail('replay must reuse online caches without another rollout')
    family = family_stub(policy=policy, noise=no_sampling, rollout=no_sampling)
    cache = [torch.arange(9.).reshape(3, 3) + index * 10 for index in range(cache_count)]
    rollout = NS(prompts=['a', 'b', 'c'], conditioning=None)
    c = NS(training=NS(learning_rate=.01, microbatch=microbatch, grad_clip=1e6),
           runtime=NS(distributed='none'))
    time_options = {'generator_renoise_time_strategy': 'random'} if random_depth else {}
    a = options(fake_steps=2, generator_replay_samples=replays, teacher_loss_weight=teacher_weight, **time_options)
    replays = min(replays, cache_count)
    def replay(predict, clean, sigma, rows, *, generator):
        selected.extend((int(row), value.detach().clone()) for row, value in zip(rows, clean))
        return replay_last_step(predict, clean, sigma, rows, generator=generator)
    monkeypatch.setattr(family, 'replay_random', replay)
    monkeypatch.setattr(backend, 'generator_targets', lambda x, *args: (
        torch.zeros_like(x), torch.ones_like(x) if teacher_weight else None, torch.tensor(0.)))
    class Optimizer(torch.optim.SGD):
        steps = 0
        def step(self, *args, **kwargs):
            self.steps += 1
            self.accumulated = weight.grad.clone()
            return super().step(*args, **kwargs)
    optimizer = Optimizer([weight], lr=.01)
    sigmas = torch.tensor([1., .9375, 5/6, .625, 0.])
    if random_depth:
        # All four trajectories are used, so selecting the caches consumes no RNG.
        draws = torch.randint(random_depth, (3 * replays,), generator=torch.Generator().manual_seed(19))
        expected_times = sigmas[draws]
    else:
        expected_times = sigmas[-2].expand(3 * replays)
    ctx = NS(c=c, a=a, parts=parts, wrapped=object(), family=family,
             generator=torch.Generator().manual_seed(19), sigmas=sigmas, optimizer=optimizer)
    depth = random_depth or len(sigmas) - 1
    buffer = [OnlineBatch(depth, clean + 100, clean, draws.view(-1, 3)[i] if random_depth else None)
              for i, clean in enumerate(cache)]
    _, generated, entries = generator_update(ctx, rollout, buffer, depth, 1, torch.Generator().manual_seed(19))
    torch.testing.assert_close(torch.cat(times), expected_times, rtol=0, atol=0)
    assert optimizer.steps == 1 and weight.grad is None
    assert len(selected) == 3 * replays
    assert [row for row, _ in selected] == list(range(3)) * replays
    for row in range(3):
        ids = [next(i for i, batch in enumerate(cache) if torch.equal(value, batch[row]))
               for selected_row, value in selected if selected_row == row]
        assert len(set(ids)) == replays
        if replays == cache_count:
            assert ids == list(range(cache_count))
    reference_weight = torch.tensor(.2, requires_grad=True)
    reference = torch.cat(states) * (1 - expected_times[:, None] * reference_weight)
    loss = .5 * reference.square().mean()
    if teacher_weight:
        loss = loss + teacher_weight * .5 * (reference - 1).square().mean()
    loss.backward()
    torch.testing.assert_close(optimizer.accumulated, reference_weight.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(weight, .2 - .01 * reference_weight.grad, rtol=1e-5, atol=1e-6)
    # Only one replay per prompt is returned for reward logging.
    torch.testing.assert_close(generated, torch.stack([clean + 100 for _, clean in selected[:3]]))
    reported = [(v, n) for k, v, n in entries if k == 'train/generator_loss']
    assert sum(float(v) * n for v, n in reported) / sum(n for _, n in reported) == pytest.approx(float(loss), rel=1e-5)
    assert ('pond/generator_replay_samples', replays, 1) in entries
    reported_sigma, = [value for name, value, _ in entries if name == 'pond/replay_noise_sigma']
    torch.testing.assert_close(reported_sigma, expected_times.mean())


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize("strategy", ["last", "random"])
def test_fresh_generator_budget_and_renoise_times(monkeypatch, depth, strategy):
    from visual_rl.training.pond import loop as backend
    monkeypatch.setattr(backend, 'generator_targets', lambda x, *args: (
        torch.zeros_like(x), None, torch.tensor(0.)))
    results = []
    for count in (0, 8):
        weight = torch.nn.Parameter(torch.tensor(.2))
        scores = NS(use_generator=lambda: None, expect_generator=lambda: None,
                    activate=lambda name: None, expect=lambda name: None, adapter=object())
        parts = NS(adapter=object(), scores=scores, teacher=None)
        draws = []
        def noise(c, n, generator, device):
            draws.append(n)
            return torch.randn(n, 3, generator=generator, device=device)
        calls = []
        def predict(x, t, rows):
            calls.append((torch.is_grad_enabled(), t.detach().clone()))
            return weight * x
        family = family_stub(policy=lambda adapter, _: predict if adapter is parts.adapter else lambda x, t, rows: x,
                             noise=noise, rollout=renoise_rollout)
        c = NS(training=NS(learning_rate=.01, microbatch=2, grad_clip=1.),
               runtime=NS(distributed='none'))
        optimizer = torch.optim.SGD([weight], lr=.01)
        ctx = NS(c=c, a=options(generator_replay_samples=count, generator_renoise_time_strategy=strategy), parts=parts,
                 wrapped=object(), family=family, generator=torch.Generator().manual_seed(19),
                 sigmas=torch.tensor([.99, .8, .5, .3, 0.]), optimizer=optimizer)
        _, generated, entries = generator_update(
            ctx, NS(prompts=['a', 'b', 'c'], conditioning=None),
            [OnlineBatch(depth, torch.ones(3, 3), torch.zeros(3, 3))] if count == 0 else [],
            depth, 1, torch.Generator().manual_seed(19))
        assert [grad for grad, _ in calls] == ([False] * (depth - 1) + [True]) * 2
        actual = torch.cat([t for grad, t in calls if grad])
        expected = ctx.sigmas[depth - 1].expand(3)
        if strategy == "random":
            expected = ctx.sigmas[torch.randint(depth, (3,), generator=torch.Generator().manual_seed(19))]
        torch.testing.assert_close(actual, expected)
        assert weight.item() != pytest.approx(.2)
        metrics = {k: v for k, v, _ in entries}
        torch.testing.assert_close(metrics['pond/generator_input_sigma'], expected.mean())
        assert draws == [2, 1]  # The option must not multiply fresh rollouts.
        assert ('pond/generator_replay_samples', 0, 1) in entries
        results.append((generated, weight.detach().clone(), ctx.generator.get_state()))
    for default, larger in zip(*results):
        torch.testing.assert_close(default, larger, rtol=0, atol=0)


@pytest.mark.parametrize('prompts', [1, 3])
@pytest.mark.parametrize('microbatch', [1, 2, 5, 32])
@pytest.mark.parametrize('depths', [[4] * 4, [1, 2, 1, 4, 2]])
@pytest.mark.parametrize('replays', [0, 1])
def test_online_buffer_packs_samples_and_preserves_prompt_and_depth(prompts, microbatch, depths, replays):
    """Distinct deterministic inputs catch permutations across buffer/chunk boundaries."""
    from visual_rl.training.pond import loop as pond
    early = len(set(depths)) > 1
    calls, noise_offset = [], 0
    def noise(c, count, generator, device):
        nonlocal noise_offset
        result = torch.arange(noise_offset, noise_offset + count).float()[:, None]
        noise_offset += count
        return result
    def rollout(policy, noise, sigmas, rows, *, steps, generator, history):
        calls.append((steps, rows.tolist()))
        value = noise + 100 * rows[:, None] + 10 * steps
        if history is not None:
            history.source = value - 1
        return value
    family = family_stub(clean_replay=True, rollout=rollout, policy=lambda *args, **kwargs: None, noise=noise)
    ctx = NS(c=NS(sampling=NS(microbatch=microbatch)), a=options(rollout_early_exit=early, generator_replay_samples=replays),
             family=family, wrapped=None, parts=NS(adapter=NS(transformer=None),
             scores=NS(use_generator=lambda: None)), generator=None, sigmas=torch.tensor([1., 0.]))
    buffer = pond._online_rollout(ctx, None, prompts, depths, torch.Generator())
    expected_calls, offset = [], 0
    for depth in dict.fromkeys(depths):
        indices = [i for i, value in enumerate(depths) if value == depth]
        rows = list(range(prompts)) * len(indices)
        expected_calls.extend((depth, rows[i:i + microbatch]) for i in range(0, len(rows), microbatch))
        for position, index in enumerate(indices):
            expected = (torch.arange(prompts).float() * 101 + offset + position * prompts + 10 * depth)[:, None]
            assert buffer[index].depth == depth
            torch.testing.assert_close(buffer[index].latents, expected, rtol=0, atol=0)
            if early or not replays:
                assert buffer[index].replay_clean is None
            else:
                torch.testing.assert_close(buffer[index].replay_clean, expected - 1, rtol=0, atol=0)
        offset += len(rows)
    assert calls == expected_calls


def test_bidirectional_replay_hooks_retain_clean_renoise_contract():
    from visual_rl.backends.wan_t2v import FAMILY
    history = FAMILY.new_rollout_history()
    history.extend([torch.tensor(1.), torch.tensor(2.)])
    assert FAMILY.replay_clean(history[-1], history).item() == 1.
    assert FAMILY.replay is replay_last_step
    metrics = {key: value for key, value, _ in FAMILY.replay_metrics(-2, torch.tensor(.625))}
    assert metrics == {'pond/replay_exact_input': 0, 'pond/replay_clean_step': -2, 'pond/replay_noise_sigma': torch.tensor(.625)}


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("replays", [1, 2, 4])
def test_exact_random_buffer_keeps_node_and_endpoint_with_the_selected_sample(causal, replays, monkeypatch):
    from contextlib import nullcontext

    from visual_rl.backends import wan_causal, wan_t2v
    from visual_rl.training.pond import loop

    family = wan_causal.CausalWanFamily() if causal else wan_t2v.WanT2VFamily()
    weight = torch.nn.Parameter(torch.tensor(.2))
    def predict(state, sigma, rows, *, cache=None, block=0, append=False):
        if append:
            cache.append(state)
            return
        return weight * state + (sum(cache[:block]) if cache is not None else 0)
    predict.first_chunk_t = predict.chunk_t = 1
    predict.new_cache = lambda _: []
    predict.on_chunk = None
    scores = NS(use_generator=lambda: None, expect_generator=lambda: None,
                activate=lambda _: None, expect=lambda _: None, adapter=object())
    parts = NS(adapter=object(), scores=scores, teacher=None)
    monkeypatch.setattr(loop, "inference_policy", lambda *args: nullcontext())
    monkeypatch.setattr(family, "policy", lambda adapter, _: predict if adapter is parts.adapter
                        else lambda state, *args: torch.zeros_like(state))
    monkeypatch.setattr(family, "noise", lambda c, rows, generator, device:
                        torch.randn(rows, 1, 2, 2, 5, generator=generator))
    monkeypatch.setattr(loop, "generator_targets", lambda sample, *args:
                        (torch.zeros_like(sample), None, torch.tensor(0.)))
    c = NS(sampling=NS(microbatch=2), training=NS(learning_rate=.02, microbatch=2, grad_clip=1e6),
           runtime=NS(distributed="none"))
    ctx = NS(c=c, a=options(generator_replay_samples=replays, generator_replay_noise_strategy="exact",
                             generator_renoise_time_strategy="random"), parts=parts, family=family,
             sigmas=torch.tensor([.99,.85,.65,.4,0.]), wrapped=None,
             generator=torch.Generator().manual_seed(937), optimizer=torch.optim.SGD([weight], lr=.02))
    prompts = 3
    replay_rng = torch.Generator().manual_seed(234)
    buffer = loop._online_rollout(ctx, None, prompts, [4]*4, replay_rng)
    assert len(torch.unique(torch.cat([b.replay_indices for b in buffer]))) > 1
    seen = []
    replay = family.replay_cached

    def checked_replay(policy, cache, sigma, rows, **kwargs):
        for source, time, row in zip(cache, sigma, rows):
            matches = [b for b in buffer if torch.equal(source, b.replay_clean[row])]
            assert len(matches) == 1
            torch.testing.assert_close(time, ctx.sigmas[matches[0].replay_indices[row]])
            seen.append(matches[0].latents[row])
        return replay(policy, cache, sigma, rows, **kwargs)

    monkeypatch.setattr(family, "replay_cached", checked_replay)
    _, logged, metrics = generator_update(
        ctx, NS(prompts=["a","b","c"], conditioning=None), buffer, 4, 1, replay_rng)
    torch.testing.assert_close(logged, torch.stack(seen[:prompts]))
    assert len(seen) == replays * prompts and weight.item() != pytest.approx(.2)
    assert ("pond/replay_exact_input", 1, 1) in metrics


@pytest.mark.parametrize("time_mode", ["last", "random"])
def test_replay_noise_toggle_preserves_rollouts_reward_and_sampling_rng(time_mode, monkeypatch):
    """Exercise two updates at fixed weights, including a restart at the step boundary."""
    from contextlib import nullcontext

    from visual_rl.backends.wan_t2v import WanT2VFamily
    from visual_rl.models.wan_assets import scoped_seed
    from visual_rl.training.pond import loop

    family = WanT2VFamily()
    weight = torch.nn.Parameter(torch.tensor(.2))
    parts = NS(adapter=object(), teacher=None, scores=NS(adapter=object(), use_generator=lambda: None,
               expect_generator=lambda: None, activate=lambda _: None, expect=lambda _: None))
    monkeypatch.setattr(loop, "inference_policy", lambda *args: nullcontext())
    monkeypatch.setattr(family, "policy", lambda adapter, _: lambda x, t, rows: x * weight)
    monkeypatch.setattr(family, "noise", lambda c, n, rng, device: torch.randn(n, 3, generator=rng))
    c = NS(sampling=NS(microbatch=2), training=NS(learning_rate=0., microbatch=2, grad_clip=1.),
           runtime=NS(distributed="none"))
    rollout = NS(prompts=["a", "b", "c"], conditioning=None)

    def run_step(noise_mode, step, state):
        rng = torch.Generator().set_state(state)
        replay_rng = torch.Generator().manual_seed(scoped_seed(42, 0, step, "replay"))
        ctx = NS(c=c, parts=parts, a=options(generator_replay_noise_strategy=noise_mode,
                 generator_renoise_time_strategy=time_mode, generator_replay_samples=2),
                 sigmas=torch.tensor([.99,.85,.65,.4,0.]), generator=rng, family=family, wrapped=None,
                 optimizer=torch.optim.SGD([weight], lr=0.))
        buffer = loop._online_rollout(ctx, None, 3, [4]*4, replay_rng)
        _, logged, _ = generator_update(ctx, rollout, buffer, 4, step, replay_rng)
        return torch.cat([b.latents for b in buffer]), logged, rng.get_state()

    state = torch.Generator().manual_seed(42).get_state()
    for step in (1, 2):
        exact = run_step("exact", step, state)
        random = run_step("random", step, state)
        for a, b in zip(exact, random):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        restored = run_step("random", step, state)
        for a, b in zip(random, restored):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        state = exact[-1]


@pytest.mark.parametrize("depth", [2, 4])
@pytest.mark.parametrize("legacy", [False, True])
def test_fresh_random_inputs_and_gradients_against_rollout_history(depth, legacy):
    from visual_rl.backends.wan_t2v import WanT2VFamily
    from visual_rl.training.pond.loop import _fresh_generator_sample

    family = WanT2VFamily()
    rows = torch.arange(depth)
    indices = rows.flip(0)
    noise = torch.arange(depth * 3).reshape(depth, 3).float()
    family.noise = lambda *args: noise
    grid = torch.tensor([.99, .76, .52, .21, 0.])
    ctx = NS(c=None, a=options(generator_replay_clean_step=-2 if legacy else None),
             family=family, sigmas=grid, generator=torch.Generator().manual_seed(43))
    weight = torch.nn.Parameter(torch.tensor(.2))

    def predict(x, t, rows):
        return weight * x + t[:, None]

    rng = torch.Generator().manual_seed(43)
    history = []
    renoise_rollout(predict, noise, grid, rows, steps=depth - 1, generator=rng, history=history)
    source = history[-1] if legacy else torch.stack([
        history[node - 1][row] if node else torch.zeros_like(noise[row])
        for row, node in enumerate(indices)])
    t = grid[indices]
    state = (1 - t[:, None]) * source + t[:, None] * torch.randn(noise.shape, generator=rng)
    expected = state - t[:, None] * predict(state, t, rows)
    actual = _fresh_generator_sample(ctx, predict, rows, depth, indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), weight)[0],
                               torch.autograd.grad(expected.sum(), weight)[0], rtol=0, atol=0)
    assert torch.equal(rng.get_state(), ctx.generator.get_state())
