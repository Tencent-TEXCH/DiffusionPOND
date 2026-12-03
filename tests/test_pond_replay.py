"""Online-trajectory reuse preserves the final-step objective and skips resampling."""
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


@pytest.mark.parametrize('depth', [2, 4])
def test_replay_renoises_cached_clean_and_matches_manual_final_gradient(depth):
    weight = torch.nn.Parameter(torch.tensor(0.2))
    noise = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 10
    times = torch.tensor([.99, .8, .5, .3, 0.], dtype=torch.float64)
    rows = torch.arange(2)
    calls = []

    def predict(x, t, rows):
        calls.append(torch.is_grad_enabled())
        return weight * x + t[:, None].float() + rows[:, None] / 10

    rng = torch.Generator().manual_seed(123)
    trajectory = []
    online = renoise_rollout(predict, noise, times, rows, steps=depth, generator=rng, history=trajectory)
    cached = trajectory[-2]
    assert not cached.requires_grad and not online.requires_grad

    reference_rng = torch.Generator().set_state(rng.get_state())
    fresh = torch.randn(cached.shape, generator=reference_rng)
    sigma = times[depth - 1].to(cached)
    state = (1 - sigma) * cached + sigma * fresh
    expected = state - sigma * predict(state, sigma.expand(len(rows)), rows)
    expected.square().sum().backward()
    expected_grad = weight.grad.clone()
    weight.grad = None
    calls.clear()
    replay = replay_last_step(predict, cached, times[depth - 1], rows, generator=rng)
    replay.square().sum().backward()
    assert calls == [True]
    assert torch.equal(rng.get_state(), reference_rng.get_state())
    assert not torch.equal(replay, online)
    torch.testing.assert_close(replay, expected, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, expected_grad, rtol=0, atol=0)


def test_one_step_random_noise_restarts_at_initial_distribution():
    from visual_rl.training.pond import loop as pond
    family = family_stub(clean_replay=True, rollout=renoise_rollout, policy=lambda *args, **kwargs: lambda x, t, rows: x,
                noise=lambda c, p, generator, device: torch.zeros(p, 2))
    ctx = NS(c=NS(sampling=NS(microbatch=1)), a=options(), family=family, wrapped=None,
             parts=NS(adapter=NS(transformer=None), scores=NS(use_generator=lambda: None)),
             generator=torch.Generator(), sigmas=torch.tensor([1., 0.]))
    batch, = pond._online_rollout(ctx, None, 1, [1], torch.Generator())
    torch.testing.assert_close(batch.replay_clean, torch.zeros(1, 2))
    ctx.a = options(generator_replay_clean_step=-2)
    with pytest.raises(ValueError, match='outside the rollout history'):
        pond._online_rollout(ctx, None, 1, [1], torch.Generator())


@pytest.mark.parametrize('keep_trajectory', [False, True])
def test_score_updates_consume_detached_online_caches(monkeypatch, keep_trajectory):
    from visual_rl.training.pond import loop as backend
    times = torch.tensor([.99, .8, .5, .3, 0.])
    clean_predictions = []
    def policy(x, t, rows):
        clean_predictions.append((x - t[:, None] * .2 * x).detach().clone())
        return .2 * x
    draws = []
    def noise(c, p, generator, device):
        draws.append(p)
        return torch.randn(p, 3, generator=generator)
    family = family_stub(rollout=renoise_rollout, policy=lambda *args, **kwargs: policy, noise=noise, clean_replay=True)
    c = NS(reward=NS(weights={'r': 1.}), sampling=NS(microbatch=2))
    a = options(fake_worst_mix_ratio=.5, score_time_shift=5., fake_score_microbatch=2)
    cache = []
    rng = torch.Generator().manual_seed(123)
    scores = NS(updates=0, adapter=object(), use_generator=lambda: None,
                activate=lambda name: None, expect=lambda name: None)
    parts = NS(adapter=NS(transformer=object()), scores=scores)
    ctx = NS(c=c, a=a, parts=parts, wrapped=parts.adapter.transformer, family=family, generator=rng,
             sigmas=times)
    rollout = NS(weighted=torch.arange(8.).reshape(2, 4), trajectory=torch.randn(2, 4, 4, 3),
                 conditioning=None, std=None, raw={}, prompts=['a', 'b'])
    rollout.candidates = rollout.trajectory[:, :, -1].clone()
    if not keep_trajectory:
        rollout.trajectory = None
    fitted = []
    def fm_update(scores, name, policy, sets, **kwargs):
        if name == 'fake_score':
            fitted.append(torch.stack([row[0][0] for row in sets]))
        return 0., 0.
    monkeypatch.setattr(backend, 'fm_update', fm_update)
    for inner in range(2):
        batch = backend._online_rollout(ctx, None, 2, [4], torch.Generator())[0]
        online, clean = batch.latents, batch.replay_clean
        cache.append(clean)
        backend._score_update(ctx, rollout, online, 4, inner)
    assert len(cache) == 2 and draws == [2, 2]
    assert len(fitted) == 2
    for index, clean in enumerate(cache):
        assert not clean.requires_grad
        torch.testing.assert_close(clean, clean_predictions[4 * index + 2])
        torch.testing.assert_close(fitted[index], clean_predictions[4 * index + 3])


@pytest.mark.parametrize('microbatch', [1, 2, 3])
def test_generator_update_renoises_one_cached_clean_per_prompt(microbatch, monkeypatch):
    weight = torch.nn.Parameter(torch.tensor(.2))
    observed = []
    def predict(x, t, rows):
        observed.extend((int(row), value.detach().clone()) for row, value in zip(rows, x))
        assert torch.is_grad_enabled()
        return weight * x
    scores = NS(use_generator=lambda: None, expect_generator=lambda: None,
                activate=lambda name: None, expect=lambda name: None, adapter=object())
    parts = NS(adapter=object(), scores=scores, teacher=None)
    def policy(adapter, conditioning, **kwargs):
        return predict if adapter is parts.adapter else lambda x, t, rows: .1 * x
    def no_sampling(*args, **kwargs):
        pytest.fail('generator must not draw noise or perform a fresh rollout')
    family = family_stub(policy=policy, noise=no_sampling, rollout=no_sampling)
    cache = [torch.arange(9.).reshape(3, 3) + index * 10 for index in range(4)]
    rollout = NS(prompts=['a', 'b', 'c'], conditioning=None)
    c = NS(training=NS(learning_rate=.01, microbatch=microbatch, grad_clip=1.),
           runtime=NS(distributed='none'))
    a = options(score_time_shift=5.)
    rng = torch.Generator().manual_seed(19)
    chosen = []
    def replay(predict, clean, sigma, rows, *, generator):
        chosen.extend((int(row), value.detach().clone()) for row, value in zip(rows, clean))
        return replay_last_step(predict, clean, sigma, rows, generator=generator)
    monkeypatch.setattr(family, 'replay_random', replay)
    expected_choices = torch.randint(4, (3,), generator=torch.Generator().manual_seed(19)).tolist()
    optimizer = torch.optim.SGD([weight], lr=.01)
    ctx = NS(c=c, a=a, parts=parts, wrapped=object(), family=family, generator=rng,
             sigmas=torch.tensor([.99, .8, .5, .3, 0.]), optimizer=optimizer)
    buffer = [OnlineBatch(4, clean + 100, clean) for clean in cache]
    _, generated, _ = generator_update(ctx, rollout, buffer, 4, 1, torch.Generator().manual_seed(19))
    assert len(observed) == 3
    for row, clean in chosen:
        torch.testing.assert_close(clean, cache[expected_choices[row]][row])
    for row, state in observed:
        assert not torch.equal(state, cache[expected_choices[row]][row])
        torch.testing.assert_close(generated[row], buffer[expected_choices[row]].latents[row])


@pytest.mark.parametrize("queued", [False, True])
def test_candidate_endpoints_and_rng_match_with_optional_history(monkeypatch, queued):
    """Dropping unused history preserves candidate order, rewards and RNG."""
    from contextlib import nullcontext

    from visual_rl.training.pond import loop as backend
    monkeypatch.setattr(backend, "inference_policy", lambda *args: nullcontext())
    c = NS(sampling=NS(samples_per_prompt=4, steps=4, microbatch=3), reward=NS(weights={"r": 1.}))
    parts = NS(adapter=object(), scores=NS(updates=3, use_generator=lambda: None))
    def score(latents):
        values = latents.flatten(1).mean(1)
        return NS(raw={"r": values}, weighted=values)
    class Queue:
        def __init__(self):
            self.chunks = []
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        on_chunk = None
        def submit(self, endpoints, prompts, metadata):
            assert len(endpoints) == len(prompts) == len(metadata)
            self.chunks.append(endpoints)
        def result(self):
            return score(torch.cat(self.chunks))
    family = family_stub(
        rollout=renoise_rollout, clean_replay=False,
        encode=lambda *args: None,
        noise=lambda c, n, rng, device: torch.randn(n, 3, generator=rng, device=device),
        policy=lambda *args, **kwargs: lambda x, t, rows: .2 * x + rows[:, None],
        score=lambda c, parts, latents, *args: score(latents),
        ranking_components=lambda scores: scores.raw,
    )
    family.candidate_scoring = (lambda *args: Queue()) if queued else (
        lambda c, parts, device: backend.SyncScoring(family, c, parts))
    outputs, states = [], []
    for early in (False, True):
        rng = torch.Generator().manual_seed(123)
        ctx = NS(session=NS(device=torch.device("cpu")), c=c, parts=parts, wrapped=None, family=family,
                 a=options(rollout_early_exit=early, reward_group_normalization=False),
                 generator=rng, sigmas=torch.tensor([1., .8, .5, .2, 0.]), shadow=NS(use=nullcontext))
        outputs.append(backend._rollout(ctx, [NS(text="a", metadata={}), NS(text="b", metadata={})], [4], torch.Generator()))
        states.append(rng.get_state())
    (final, final_online), (history, history_online) = outputs
    assert final.trajectory is None
    assert history.trajectory.shape == (2, 4, 4, 3)
    torch.testing.assert_close(final.candidates, history.trajectory[:, :, -1], rtol=0, atol=0)
    torch.testing.assert_close(final.weighted, history.weighted, rtol=0, atol=0)
    assert torch.equal(states[0], states[1])
    torch.testing.assert_close(final_online[0].latents, history_online[0].latents, rtol=0, atol=0)


@pytest.mark.parametrize('early_exit', [False, True])
@pytest.mark.parametrize('microbatch', [1, 2, 5])
def test_rollout_collects_all_online_with_restored_weights_before_reward_wait(early_exit, microbatch):
    """Real EMA swaps and sampling: bound batches, row order and no training graphs."""
    from visual_rl.training.pond import loop as backend
    from visual_rl.training.state import PolicyShadow

    model = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        model.weight.fill_(.8)
    shadow = PolicyShadow(model)
    with torch.no_grad():
        model.weight.fill_(.2)
    before = model.weight.detach().clone()
    calls = []
    depths = [1, 2, 3, 4] if early_exit else [4] * 4
    c = NS(sampling=NS(samples_per_prompt=2, steps=4, microbatch=microbatch),
           reward=NS(weights={'r': 1.}))

    def policy(adapter, conditioning, **kwargs):
        def predict(x, t, rows):
            assert not torch.is_grad_enabled()
            return adapter.transformer(x) + rows[:, None].float()
        return predict

    def rollout(predict, noise, sigmas, rows, **kwargs):
        calls.append((shadow.active, rows.tolist(), kwargs['steps'], model.weight.detach().clone()))
        assert len(noise) <= microbatch
        return renoise_rollout(predict, noise, sigmas, rows, **kwargs)

    class Queue:
        def __init__(self): self.chunks = []
        def __enter__(self): return self
        def __exit__(self, *args): pass
        on_chunk = None
        def submit(self, endpoints, prompts, metadata): self.chunks.append(endpoints)
        def result(self):
            # Waiting for candidate rewards must follow ALL online sampling.
            online_calls = [entry for entry in calls if not entry[0]]
            assert len(online_calls) == sum((3 * depths.count(d) + microbatch - 1) // microbatch for d in set(depths))
            values = torch.cat(self.chunks).mean(1)
            return NS(raw={'r': values}, weighted=values)

    family = family_stub(clean_replay=True, rollout=rollout, policy=policy,
                encode=lambda *args: None, candidate_scoring=lambda *args: Queue(),
                ranking_components=lambda scores: scores.raw,
                noise=lambda c, n, rng, device: torch.randn(n, 3, generator=rng, device=device))
    ctx = NS(c=c, a=options(rollout_early_exit=early_exit, reward_group_normalization=False),
             family=family, parts=NS(adapter=NS(transformer=model), scores=NS(use_generator=lambda: None)),
             wrapped=model, session=NS(device=torch.device('cpu')),
             generator=torch.Generator().manual_seed(17), sigmas=torch.tensor([1., .8, .5, .2, 0.]),
             shadow=shadow)
    rows = [NS(text=str(i), metadata={}) for i in range(3)]
    candidates, online = backend._rollout(ctx, rows, depths, torch.Generator())
    assert candidates.candidates.shape == (3, 2, 3)
    assert [batch.depth for batch in online] == depths
    for active, _, _, weight in calls:
        torch.testing.assert_close(weight, torch.full_like(weight, .8) if active else before)
    expected_calls = []
    for depth in dict.fromkeys(depths):
        rows = list(range(3)) * depths.count(depth)
        expected_calls.extend((rows[i:i + microbatch], depth) for i in range(0, len(rows), microbatch))
    assert [(row, depth) for active, row, depth, _ in calls if not active] == expected_calls
    for batch in online:
        assert batch.latents.shape == (3, 3) and not batch.latents.requires_grad
        if early_exit:
            assert batch.replay_clean is None
        else:
            assert batch.replay_clean.shape == (3, 3) and not batch.replay_clean.requires_grad
    assert not shadow.active and model.weight.grad is None
    torch.testing.assert_close(model.weight, before, rtol=0, atol=0)


