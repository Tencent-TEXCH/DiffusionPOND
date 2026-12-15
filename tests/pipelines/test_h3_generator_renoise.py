"""Generator input times follow the active H3 video/audio rollout grids."""
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl_omni.workers.config.diffusion.bondmd import BoNDMDConfig
from verl_omni.workers.engine.fsdp import bondmd_impl as impl


def test_strategy_and_draws():
    assert BoNDMDConfig().generator_renoise_time_strategy == "last"
    with pytest.raises(ValueError, match="generator_renoise_time_strategy"):
        BoNDMDConfig(generator_renoise_time_strategy="uniform")
    state = torch.get_rng_state()
    assert impl.generator_renoise_indices("last", 2, 16, 4, 42) is None
    assert impl.generator_renoise_indices("random", 1, 16, 4, 42) is None
    indices = impl.generator_renoise_indices("random", 2, 16, 4, 42)
    assert torch.equal(state, torch.get_rng_state())
    assert set(indices.flatten().tolist()) == {0, 1}
    assert (indices != indices[:, :1]).any()  # Independent draws within prompts.
    assert (indices == indices[:, :1]).all(1).any()  # Replacement is allowed.


@pytest.mark.parametrize("micro,chunk", [(1, 1), (2, 2), (4, 3)])
def test_microbatch_replay_mapping(micro, chunk):
    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    engine.model_config = SimpleNamespace(bondmd=BoNDMDConfig(generator_replay_samples=3, generator_replay_chunk_size=chunk))
    indices = impl.generator_renoise_indices("random", 2, 4, 3, 19)
    observed = {}
    def record(batch, *args, replay, indices, **kwargs):
        for ident, node in zip(replay.flatten().tolist(), indices.tolist(), strict=True):
            observed[ident] = node
        return 0., replay
    engine._backward_generator_sample = record
    for start in range(0, 4, micro):
        rows = torch.arange(start, start + micro)
        batch = TensorDict({"latent_meta": rows[:, None]}, [micro])
        cache = [rows[:, None] * 3 + r for r in range(3)]
        engine._backward_generator(batch, 1, lambda *args: None, cache=cache, indices=indices[start:start+micro])
    assert [observed[i] for i in range(12)] == indices.flatten().tolist()


@pytest.mark.parametrize("cached,depth", [(True, 3), (False, 3), (False, 2), (False, 1)])
@pytest.mark.parametrize("strategy", ["last", "random"])
def test_generator_inputs_and_forward_budget(monkeypatch, cached, depth, strategy):
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    schedule = [1., .75, .25, 0.]
    engine.model_config = SimpleNamespace(pipeline=SimpleNamespace(
        num_inference_steps=3, base_schedule=schedule, video_flow_shift=12., audio_flow_shift=3.))
    batch = TensorDict({"latent_meta": torch.tensor([[1, 2, 1, 2, 2, 1]] * 4)}, [4])
    replay = torch.ones(4, 160, requires_grad=True) if cached else None
    param = torch.nn.Parameter(torch.tensor(.125))
    calls = []
    def velocity(batch, x, video_t, audio_t):
        calls.append((x.detach(), video_t.expand(4), audio_t.expand(4), torch.is_grad_enabled()))
        return param * x
    engine._velocity = velocity
    indices = impl.generator_renoise_indices(strategy, depth, 4, 1, 96)
    nodes = indices.flatten() if indices is not None else torch.full((4,), depth - 1)
    torch.manual_seed(123)
    result = engine._generate(batch, True, replay=replay, depth=depth, indices=None if indices is None else nodes)
    state = torch.get_rng_state()
    result.sum().backward()
    assert param.grad.isfinite() and param.grad != 0
    if cached:
        assert replay.grad is None
    assert [c[3] for c in calls] == [False] * (len(calls) - 1) + [True]
    assert len(calls) == (1 if cached else depth)

    # Scalar trajectory oracle reproduces the legacy last-node noise stream.
    vs, aus = [impl.sigma_grid(3, shift, base_schedule=schedule) for shift in (12., 3.)]
    torch.manual_seed(123)
    seeds = torch.randint(0, 2**31 - 1, (4,)).tolist()
    for row, seed in enumerate(seeds):
        if cached:
            rng = torch.Generator().manual_seed(seed)
            v, a = impl.unpack_video_audio_rows(replay[row:row+1].detach(), 1, 2)
            v, a = v[0], a[0]
        else:
            v, a, rng = impl.initial_noise(seed=seed, latent_t=1, latent_h=2, latent_w=2, audio_t=1)
            v, a = v.reshape(1, 96), a.reshape(2, 32)
        predecessors = [(torch.zeros_like(v), torch.zeros_like(a))]
        for j, (x, video_t, audio_t, _) in enumerate(calls):
            node = nodes[row] if j == len(calls)-1 else j
            sv, sa = vs[node], aus[node]
            if not cached and indices is not None and j == len(calls) - 1:
                v, a = predecessors[node]
            if cached or j:
                v, a = impl.renoise(v, sv, rng), impl.renoise(a, sa, rng)
            expected = impl.pack_video_audio_rows(v, a)[0]
            assert torch.equal(x[row], expected)
            assert video_t[row] == sv and audio_t[row] == sa
            v, a = v - sv * (param.detach() * v), a - sa * (param.detach() * a)
            predecessors.append((v, a))
        assert torch.equal(result[row], impl.pack_video_audio_rows(v, a)[0])
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("noise", ["exact", "random"])
@pytest.mark.parametrize("policy", ["last", "random"])
def test_cached_actor_uses_selected_node(monkeypatch, noise, policy):
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    engine = object.__new__(impl.BoNDMDDiffusersFSDPEngine)
    depth = 3
    engine.model_config = SimpleNamespace(
        pipeline=SimpleNamespace(num_inference_steps=depth, base_schedule=[1., .75, .25, 0.],
                                 video_flow_shift=12., audio_flow_shift=3.),
        bondmd=BoNDMDConfig(generator_replay_noise_strategy=noise),
    )
    n = 16
    batch = TensorDict({"latent_meta": torch.tensor([[1, 2, 1, 2, 2, 1]] * n)}, [n])
    param = torch.nn.Parameter(torch.tensor(.125))
    calls = []
    def velocity(batch, x, vs, aus):
        calls.append((x.detach().clone(), vs.expand(n).clone(), aus.expand(n).clone()))
        return param * x
    engine._velocity = velocity
    nodes = impl.replay_nodes(policy, depth, (n,), 42)
    cache = []
    engine._generate(batch, False, cache=cache, capture_nodes=nodes)
    state = torch.get_rng_state()
    result = engine._generate(batch, True, replay=cache[0], indices=nodes)
    assert len(calls) == depth + 1
    if noise == "exact":
        assert torch.equal(state, torch.get_rng_state())
    else:
        assert not torch.equal(state, torch.get_rng_state())
    for i, t in enumerate(nodes):
        x, vs, aus = calls[t]
        assert torch.equal(calls[-1][0][i], x[i]) == (noise == "exact")
        assert (calls[-1][1][i], calls[-1][2][i]) == (vs[i], aus[i])
        if noise == "random" and t == 0:
            assert torch.count_nonzero(cache[0][i]) == 0
        if noise == "random" and t > 0:
            prev, sv, sa = calls[t-1]
            v, a = impl.unpack_video_audio_rows(prev[i:i+1], 1, 2)
            expected = impl.pack_video_audio_rows(v - sv[i] * (.125 * v), a - sa[i] * (.125 * a))
            torch.testing.assert_close(cache[0][i], expected[0], atol=0, rtol=0)
    result.sum().backward()
    assert param.grad.isfinite() and param.grad != 0


def test_one_step_default_and_exact_cache_contract():
    for t in ("last","random"):
        assert not impl.cache_replay_nodes(BoNDMDConfig(generator_renoise_time_strategy=t), 1)
        assert impl.cache_replay_nodes(BoNDMDConfig(generator_renoise_time_strategy=t,
                                                  generator_replay_noise_strategy="exact"), 1)
    assert impl.replay_nodes("random", 2, (2,), None).shape == (2,)
    for invalid in ({"rollout_early_exit": True},{"clean_trajectory_replay": False}):
        with pytest.raises(ValueError, match="Exact replay noise"):
            BoNDMDConfig(generator_replay_noise_strategy="exact", **invalid)


def test_resume_replay_versions():
    from verl_omni.trainer.diffusion.bondmd import check_replay_version
    rand = BoNDMDConfig(generator_renoise_time_strategy="random")
    check_replay_version(None, BoNDMDConfig(), 4)
    check_replay_version(None, rand, 1)
    check_replay_version("2", rand, 4)
    with pytest.raises(ValueError, match="frozen code"):
        check_replay_version(None, rand, 4)
    with pytest.raises(ValueError, match="Unsupported"):
        check_replay_version("3", rand, 4)
