"""Exact causal replay preserves trajectory, gradients, context and RNG."""
import pytest
import torch

from visual_rl.backends.wan_causal import FAMILY
from visual_rl.models.wan_causal import causal_replay, causal_rollout, causal_schedule


class Policy:
    first_chunk_t = chunk_t = 3
    on_chunk = None
    def __init__(self):
        self.weight = torch.nn.Parameter(torch.tensor(0.2))
        self.contexts = []
    def new_cache(self, noise):
        return []
    def __call__(self, state, sigma, rows, *, cache, block, append=False):
        if append:
            assert not torch.is_grad_enabled() and not state.requires_grad
            self.contexts.append(state.clone())
            cache.append(state[:, :1, :1, :1, :1].clone())
        return state * self.weight + sum(cache[:block])


@pytest.mark.parametrize('steps,mids', [(2,[.9375]), (4,[.9375,5/6,.625])])
def test_exact_replay_matches_full_rollout_output_gradient_and_rng(steps,mids):
    torch.manual_seed(4)
    noise = torch.randn(1, 2, 9, 2, 2)
    sigmas = causal_schedule(steps, {'sigma_max':1600., 'mid_t':mids})
    rows = torch.tensor([0])
    full, sampled, replay = Policy(), Policy(), Policy()
    expected = causal_rollout(full,noise,sigmas,rows,steps=steps,grad=True,
        generator=torch.Generator().manual_seed(9))
    history = FAMILY.new_rollout_history()
    output = causal_rollout(sampled,noise,sigmas,rows,steps=steps,history=history,
        generator=torch.Generator().manual_seed(9))
    packed = FAMILY.replay_clean(output,history)
    assert not packed.requires_grad
    rng = torch.Generator().manual_seed(77); before = rng.get_state().clone()
    actual = FAMILY.replay(replay,packed,sigmas[-2],rows,generator=rng)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert torch.equal(before,rng.get_state())
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(replay.weight.grad,full.weight.grad,rtol=0,atol=0)
    assert replay.weight.grad.isfinite() and replay.weight.grad.abs()>0
    assert sampled.weight.grad is None
    for b,context in enumerate(replay.contexts):
        torch.testing.assert_close(context,actual.detach()[:,:,b*3:b*3+3],rtol=0,atol=0)


def test_batch_four_trace_can_be_replayed_as_microbatch_one(monkeypatch):
    monkeypatch.setenv('POND_OPTIMIZE','1')
    noise=torch.randn(4,2,9,2,2);sigmas=causal_schedule(4,{'sigma_max':1600.,'mid_t':[.9375,5/6,.625]})
    history=FAMILY.new_rollout_history()
    expected=causal_rollout(Policy(),noise,sigmas,torch.zeros(4,dtype=torch.long),
        steps=4,history=history,generator=torch.Generator().manual_seed(9))
    cache=FAMILY.replay_clean(expected,history);policy=Policy();rng=torch.Generator().manual_seed(42)
    before=rng.get_state().clone();outputs=[]
    for row in cache.split(1):
        out=causal_replay(policy,row,sigmas[-2],torch.tensor([0]),generator=rng)
        (out.square().mean()/4).backward();outputs.append(out.detach())
    torch.testing.assert_close(torch.cat(outputs),expected,rtol=0,atol=0)
    assert torch.equal(before,rng.get_state()) and policy.weight.grad.isfinite()
    metrics=dict((k,v) for k,v,_ in FAMILY.replay_metrics(-2,sigmas[-2]))
    assert metrics['pond/replay_exact_input']==1
    assert 'pond/replay_clean_step' not in metrics


def test_two_step_training_four_step_evaluation(monkeypatch):
    from types import SimpleNamespace

    from visual_rl.backends.wan_causal import schedule
    c = SimpleNamespace(sampling=SimpleNamespace(steps=2, options={
        'sigma_max': 1600., 'mid_t': [.9375],
        'eval_mid_t': [.9375, 5/6, .625]}),
        evaluation=SimpleNamespace(sampling_steps=4))
    assert schedule(c).tolist() == [1600/1601, .9375, 0.]
    expected = [1600/1601, .9375, 5/6, .625, 0.]
    assert schedule(c, evaluation=True).tolist() == expected
    assert FAMILY.evaluation_sigmas(c, torch.device('cpu')).tolist() == expected
    def rollout(predict, noise, sigmas, rows, *, steps, generator, dtype):
        assert steps == 4 and sigmas.tolist() == expected
        assert dtype == torch.float64
        return noise.double()
    monkeypatch.setattr(FAMILY, 'rollout', rollout)
    noise = torch.randn(1, 2, 9, 2, 2)
    torch.testing.assert_close(FAMILY.evaluation_sample(c, None, noise,
        generator=torch.Generator()), noise)


@pytest.mark.parametrize("backend", ["bidirectional", "anyflow-renoise", "anyflow-flowmap"])
@pytest.mark.parametrize("time_mode", ["last", "random"])
@pytest.mark.parametrize("noise_mode", ["exact", "random"])
def test_replay_noise_and_time_are_independent(backend, time_mode, noise_mode):
    from visual_rl.backends.wan_t2v import AnyFlowT2VFamily, WanT2VFamily
    from visual_rl.models.replay import ReplayTrace

    if backend.startswith("anyflow-"):
        family = AnyFlowT2VFamily(backend.split("-")[1])
    else:
        family = WanT2VFamily()

    calls, cleans = {}, {}
    weight = torch.nn.Parameter(torch.tensor(.2))

    def predict(state, time, rows, *, cache=None, block=0, append=False, target_sigma=None):
        if append:
            assert not torch.is_grad_enabled()
            cache.append(state.detach().clone())
            return
        # Reveal a wrong prefix, an incorrect target time or a misaligned batch row.
        prefix = sum(cache[:block]) if cache is not None else 0
        velocity = weight * state + prefix
        if target_sigma is not None:
            velocity = velocity + target_sigma.to(state).view(-1, 1, 1, 1, 1)
        calls.setdefault(block, []).append(state.detach().clone())
        cleans.setdefault(block, []).append((state - time.to(state).view(-1, 1, 1, 1, 1) * velocity).detach())
        return velocity

    predict.first_chunk_t = predict.chunk_t = 1
    predict.on_chunk = None
    predict.new_cache = lambda _: []
    rng = torch.Generator().manual_seed(47)
    noise = torch.randn(4, 1, 3, 2, 5, generator=rng)
    schedule = torch.tensor([.99, .85, .65, .4, 0.], dtype=torch.float64)
    rows = torch.arange(len(noise))
    indices = torch.tensor([2, 0, 3, 1]) if time_mode == "random" else torch.full_like(rows, 3)
    trace = ReplayTrace(indices if time_mode == "random" else None, fresh_noise=noise_mode == "random")
    endpoint = family.rollout(predict, noise, schedule, rows, steps=4, generator=rng, history=trace)
    inputs = torch.cat([torch.stack([chunk[node][row] for row, node in enumerate(indices)])
                        for chunk in calls.values()], dim=2)
    cached = family.replay_clean(endpoint, trace)
    times = schedule[indices]
    scale = times.to(noise).view(-1, 1, 1, 1, 1)
    oracle_rng = torch.Generator().set_state(rng.get_state())
    if noise_mode == "exact":
        torch.testing.assert_close(cached, inputs, rtol=0, atol=0)
        replay = family.replay_exact
    else:
        source = endpoint if backend == "anyflow-flowmap" else torch.cat([
            torch.stack([chunk[node - 1][row] if node else torch.zeros_like(chunk[0][row])
                         for row, node in enumerate(indices)]) for chunk in cleans.values()
        ], dim=2)
        torch.testing.assert_close(cached, source, rtol=0, atol=0)
        inputs = (1 - scale) * source + scale * torch.randn(noise.shape, generator=oracle_rng)
        replay = family.replay_random

    actual = replay(predict, cached, times, rows, generator=rng)
    prefix = torch.zeros_like(inputs)
    expected = inputs - scale * (weight * inputs + prefix)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rng.get_state(), oracle_rng.get_state())
    grad = torch.autograd.grad(actual.square().mean(), weight)[0]
    ref_grad = torch.autograd.grad(expected.square().mean(), weight)[0]
    torch.testing.assert_close(grad, ref_grad)
    if time_mode == "last" and noise_mode == "exact":
        torch.testing.assert_close(actual, endpoint, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize("time_mode", ["last", "random"])
@pytest.mark.parametrize("noise_mode", ["exact", "random"])
def test_causal_replay_uses_its_own_prefix(depth, time_mode, noise_mode):
    check_causal_prefix(depth, time_mode, noise_mode)


def test_legacy_resume_replays_fixed_clean_and_original_context():
    p = Policy()
    rng = torch.Generator().manual_seed(42)
    noise = torch.randn(2, 1, 9, 2, 2, generator=rng)
    rows = torch.arange(2)
    sigmas = torch.tensor([.99, .85, .65, .4, 0.])
    nodes = torch.tensor([2, 0])
    history = []
    endpoint = FAMILY.rollout(p, noise, sigmas, rows, steps=4, generator=rng, history=history)
    cached = FAMILY.replay_clean(endpoint, history, -2)
    scale = sigmas[nodes].view(-1, 1, 1, 1, 1)
    draw_rng = torch.Generator().set_state(rng.get_state())
    inputs = (1 - scale) * history[-2] + scale * torch.randn(noise.shape, generator=draw_rng)
    chunks = []
    prefix = 0
    for start in (0, 3, 6):
        x = inputs[:, :, start:start + 3]
        chunks.append(x - scale * (x * p.weight + prefix))
        prefix = prefix + endpoint[:, :1, start:start+1, :1, :1]
    actual = FAMILY.replay_cached(p, cached, sigmas[nodes], rows, exact=False, generator=rng,
                                  sigmas=sigmas, indices=nodes, clean_step=-2)
    torch.testing.assert_close(actual, torch.cat(chunks, 2), atol=0, rtol=0)
    assert torch.equal(rng.get_state(), draw_rng.get_state())


def check_causal_prefix(depth, time_mode, noise_mode):
    # The oracle re-generates every row from its original independent noises.
    # Its first chunk is recomputed too, independently of the cache shortcut.
    from visual_rl.models.wan_causal import chunk_spans
    rows = torch.arange(depth)
    nodes = rows.flip(0) if time_mode == "random" and depth > 1 else None
    exits = nodes.tolist() if nodes is not None else [depth - 1] * depth
    sigmas = torch.tensor([.99, .85, .65, .4][:depth] + [0.])
    times = sigmas[exits]
    rng = torch.Generator().manual_seed(31)
    noise = torch.randn(depth, 1, 5, 2, 2, generator=rng)
    draw_rng = torch.Generator().set_state(rng.get_state())
    draws = [noise] + [torch.randn(noise.shape, generator=draw_rng) for _ in range(depth - 1)]
    fresh = noise_mode == "random"
    trace = FAMILY.new_rollout_history(nodes, fresh_noise=fresh)
    p = Policy()
    p.first_chunk_t, p.chunk_t = 1, 2
    spans = chunk_spans(5, 1, 2)
    endpoint = FAMILY.rollout(p, noise, sigmas, rows, steps=depth, generator=rng, history=trace)
    cached = FAMILY.replay_clean(endpoint, trace)
    if nodes is not None or fresh:
        cached[:, 0, :, 1:] = float("nan")  # Later cached inputs came from the old prefix.
    replay_rng = torch.Generator().manual_seed(81)
    expected_rng = torch.Generator().set_state(replay_rng.get_state())
    new_noise = torch.randn(noise.shape, generator=expected_rng) if fresh else None
    replay = Policy()
    replay.first_chunk_t, replay.chunk_t = 1, 2
    observed = []

    def predict(state, t, rows, *, cache, block, append=False):
        if not append:
            observed.append((block, torch.is_grad_enabled(), [x.clone() for x in cache[:block]]))
        return replay(state, t, rows, cache=cache, block=block, append=append)
    predict.first_chunk_t, predict.chunk_t = 1, 2
    predict.new_cache = replay.new_cache
    actual = FAMILY.replay_cached(predict, cached, times, rows, exact=not fresh,
                                  generator=replay_rng, sigmas=sigmas, indices=nodes, clean_step=None)
    reference_weight = replay.weight.detach().clone().requires_grad_()
    expected_rows = []
    for row, exit_node in enumerate(exits):
        prefix = 0
        chunks = []
        for start, end in spans:
            def at(draw):
                return draw[row:row+1, :, start:end]
            with torch.no_grad():
                state = sigmas[0] * at(draws[0])
                previous = torch.zeros_like(state)
                for index in range(exit_node):
                    previous = state - sigmas[index] * (reference_weight * state + prefix)
                    if index + 1 < depth:
                        following = sigmas[index + 1]
                        state = (1 - following) * previous + following * at(draws[index + 1])
                if fresh:
                    state = (1 - times[row]) * previous + times[row] * at(new_noise)
            clean = state - times[row] * (reference_weight * state + prefix)
            chunks.append(clean)
            prefix = prefix + clean.detach()[:, :1, :1, :1, :1]
        expected_rows.append(torch.cat(chunks, dim=2))
    expected = torch.cat(expected_rows)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.square().mean(), replay.weight)[0],
                               torch.autograd.grad(expected.square().mean(), reference_weight)[0])
    assert torch.equal(replay_rng.get_state(), expected_rng.get_state())
    for block, _, prefix in observed:
        assert len(prefix) == block
        for i, prior in enumerate(prefix):
            start, _ = spans[i]
            torch.testing.assert_close(prior, actual.detach()[:, :1, start:start+1, :1, :1])
    assert sum(grad for _, grad, _ in observed) == len(spans)
    assert sum(block == 0 for block, _, _ in observed) == 1
    if not fresh and nodes is None:
        torch.testing.assert_close(actual, endpoint, rtol=0, atol=0)

@pytest.mark.parametrize("time_mode", ["last", "random"])
@pytest.mark.parametrize("noise_mode", ["exact", "random"])
def test_generator_scores_the_noised_autoregressive_video(time_mode, noise_mode, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    from visual_rl.training.pond import loop

    policy = Policy()
    scores = NS(adapter=object(), use_generator=lambda: None, expect_generator=lambda: None,
                activate=lambda name: setattr(scores, "name", name), expect=lambda name: None)
    parts = NS(adapter=object(), teacher=None, scores=scores)
    queried = []
    def score(x, t, rows):
        queried.append((scores.name, x.clone()))
        return x
    monkeypatch.setattr(FAMILY, "policy", lambda adapter, _: policy if adapter is parts.adapter else score)
    monkeypatch.setattr(FAMILY, "noise", lambda c, n, rng, device: torch.randn(n, 1, 9, 2, 2, generator=rng))
    monkeypatch.setattr(loop, "inference_policy", lambda *args: nullcontext())
    flow_pair = loop.flow_pair
    def check_score_source(video, **kwargs):
        for i, clean in enumerate(policy.contexts):
            torch.testing.assert_close(clean, video.detach()[:, :, i*3:(i+1)*3])
        assert len(policy.contexts) == 2
        noisy, t, noise = flow_pair(video, **kwargs)
        check_score_source.noisy = noisy.clone()
        return noisy, t, noise
    monkeypatch.setattr(loop, "flow_pair", check_score_source)
    config = NS(sampling=NS(microbatch=1), training=NS(learning_rate=.01, grad_clip=1., microbatch=1),
                runtime=NS(distributed="none"))
    alg = loop.Options(bon_n=1, fake_steps=1, fake_lr=.01, score_lora={}, ema_decay=1.,
                       generator_replay_samples=1, generator_renoise_time_strategy=time_mode,
                       generator_replay_noise_strategy=noise_mode)
    ctx = NS(family=FAMILY, c=config, a=alg, parts=parts, wrapped=None,
             optimizer=torch.optim.SGD([policy.weight], lr=.01), sigmas=torch.tensor([.99,.85,.65,.4,0.]),
             generator=torch.Generator().manual_seed(15))
    rng = torch.Generator().manual_seed(3)
    buffer = loop._online_rollout(ctx, None, 1, [4], rng)
    policy.contexts.clear()
    replay = loop._select_replay(buffer, 1, 1, rng)
    loop._generator_update(ctx, NS(prompts=["one"], conditioning=None), replay, 4, 1, rng)
    assert [name for name, _ in queried] == ["fake_score", "bon_fake_score"]
    for _, video in queried:
        torch.testing.assert_close(video, check_score_source.noisy, rtol=0, atol=0)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_resume_selects_recorded_prefix_version(tmp_path, monkeypatch, version):
    import json
    from types import SimpleNamespace as NS

    from visual_rl.backends import wan_causal
    config = NS(runtime=NS(output_dir=tmp_path))
    (tmp_path / "run.json").write_text(json.dumps({"generator_replay_version": version}))
    monkeypatch.setattr(wan_causal.pond, "run", lambda c, family, **kwargs: family)
    assert wan_causal.run(config, resume="latest").original_prefix == (version < 3)
    assert wan_causal.run(config) is FAMILY


@pytest.mark.parametrize("fresh", [False, True])
def test_v2_resume_keeps_node_aligned_input_with_old_prefix(fresh):
    from visual_rl.backends.wan_causal import CausalWanFamily
    family = CausalWanFamily(original_prefix=True)
    p = Policy()
    rows = torch.tensor([0, 1])
    nodes = torch.tensor([1, 2])
    sigmas = torch.tensor([.99, .85, .65, .4, 0.])
    rng = torch.Generator().manual_seed(27)
    x = torch.randn(2, 1, 9, 2, 2, generator=rng)
    trace = family.new_rollout_history(nodes, fresh_noise=fresh)
    endpoint = family.rollout(p, x, sigmas, rows, steps=4, generator=rng, history=trace)
    cached = family.replay_clean(endpoint, trace)
    source, context = cached.unbind(1)
    torch.testing.assert_close(context, endpoint)
    scale = sigmas[nodes].view(-1, 1, 1, 1, 1)
    oracle_rng = torch.Generator().set_state(rng.get_state())
    if fresh:
        source = (1-scale) * source + scale * torch.randn(x.shape, generator=oracle_rng)
    expected, prefix = [], 0
    for start in (0, 3, 6):
        chunk = source[:, :, start:start+3]
        expected.append(chunk - scale * (p.weight * chunk + prefix))
        prefix = prefix + context[:, :1, start:start+1, :1, :1]
    actual = family.replay_cached(p, cached, sigmas[nodes], rows, exact=not fresh, generator=rng,
                                  sigmas=sigmas, indices=nodes, clean_step=None)
    torch.testing.assert_close(actual, torch.cat(expected, 2), atol=0, rtol=0)
    assert torch.equal(rng.get_state(), oracle_rng.get_state())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_causal_replay_fresh_noise_preserves_source_dtype(dtype):
    sigmas = torch.tensor([.99, .85, 0.], dtype=torch.float64)
    rows = torch.tensor([0])
    seen = []

    def predict(state, t, r, *, cache, block, append=False):
        if not append:
            seen.append(state.dtype)
        return state * 0.1

    predict.first_chunk_t = predict.chunk_t = 3
    predict.new_cache = lambda _: []
    cached = torch.randn(1, len(sigmas), 1, 6, 2, 2, dtype=dtype)
    out = causal_replay(predict, cached, sigmas[-2], rows,
                        generator=torch.Generator().manual_seed(5),
                        fresh_noise=True, sigmas=sigmas)
    assert out.dtype == dtype
    assert seen and all(d == dtype for d in seen)
