"""Causal-rCM chunk geometry, sampler and gradient contracts."""
import pytest
import torch

from visual_rl.models.wan_causal import causal_rollout, causal_schedule, chunk_spans


class Policy:
    on_chunk = None
    def __init__(self, first=3, chunk=3):
        self.first_chunk_t, self.chunk_t = first, chunk
        self.weight = torch.nn.Parameter(torch.tensor(.2))
        self.calls = []
    def new_cache(self, noise):
        return []
    def __call__(self, state, sigma, rows, *, cache, block, append=False):
        self.calls.append((block, append, torch.is_grad_enabled()))
        if append:
            assert not state.requires_grad
            cache.append(state.detach().mean())
        return self.weight * state + sum(cache[:block])


@pytest.mark.parametrize('first,chunk,frames', [(1,1,21), (3,3,21), (1,4,21), (2,3,8)])
def test_chunks_and_gradients(first, chunk, frames):
    policy = Policy(first, chunk)
    noise = torch.randn(1, 2, frames, 2, 2)
    schedule = causal_schedule(4, {'sigma_max': 1600, 'mid_t': [.9375, 5/6, .625]})
    args = (policy, noise, schedule, torch.tensor([0]))
    output = causal_rollout(*args, steps=4, generator=torch.Generator().manual_seed(42), grad=True)
    count = len(chunk_spans(frames, first, chunk))
    assert sum(grad for _, _, grad in policy.calls) == count
    assert sum(append for _, append, _ in policy.calls) == count - 1
    assert all(not grad for _, append, grad in policy.calls if append)
    output.square().mean().backward()
    assert policy.weight.grad.isfinite() and policy.weight.grad.abs() > 0
    history = []
    other = causal_rollout(*args, steps=4, generator=torch.Generator().manual_seed(42), history=history)
    torch.testing.assert_close(output, other, rtol=0, atol=0)
    torch.testing.assert_close(other, history[-1], rtol=0, atol=0)
    assert len(history) == 4 and not any(x.requires_grad for x in history)


def test_explicit_schedule_and_geometry_rejection():
    times = causal_schedule(4, {'sigma_max': 1600, 'mid_t': [.9375, 5/6, .625]})
    assert times[0].item() == 1600/1601
    for frames, first, chunk in [(21,1,3), (21,0,3), (21,True,1), (2,3,3)]:
        with pytest.raises(ValueError):
            chunk_spans(frames, first, chunk)
    with pytest.raises(ValueError):
        causal_schedule(2, {'sigma_max': 1600, 'mid_t': [.9375, .625]})


def test_noise_draw_order_matches_native_reference():
    p = Policy(1,2)
    noise = torch.randn(1,1,5,2,2)
    times = causal_schedule(2, {'sigma_max': 1600, 'mid_t': [.625]})
    rng = torch.Generator().manual_seed(17)
    fresh = [torch.randn(noise.shape, generator=rng) for _ in range(2)]
    chunks, cache = [], []
    for block, (start,end) in enumerate(chunk_spans(5,1,2)):
        state = noise[:,:,start:end].double() * times[0]
        for i in range(2):
            v = p(state, times[i].expand(1), torch.tensor([0]), cache=cache, block=block)
            state = (1-times[i+1]) * (state-times[i]*v) + times[i+1]*fresh[i][:,:,start:end]
        chunks.append(state)
        cache.append(state.detach().mean())
    result = causal_rollout(p, noise, times, torch.tensor([0]), steps=2,
                            generator=torch.Generator().manual_seed(17), dtype=torch.float64)
    torch.testing.assert_close(result, torch.cat(chunks,2), rtol=0, atol=0)


def test_diffusers_cache_checkpoint_gradient_parity(monkeypatch):
    import builtins
    original_import = builtins.__import__
    def standalone_import(name, *args, **kwargs):
        if name.split('.')[0] in {'rcm', 'imaginaire'}:
            raise AssertionError('causal Wan must not import external model repositories')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', standalone_import)
    from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel
    kwargs = dict(num_attention_heads=2, attention_head_dim=12, in_channels=2,
                  out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=2)
    initial = CausalWanTransformer3DModel(**kwargs).state_dict()
    noise, context = torch.randn(1, 2, 9, 4, 4), torch.randn(1, 3, 16)
    results = []
    for recompute in (False, True):
        model = CausalWanTransformer3DModel(**kwargs)
        model.load_state_dict(initial)
        if recompute:
            model.enable_gradient_checkpointing()
        cache, outputs = model.new_cache(noise), []
        for offset in (0, 3, 6):
            x = noise[:, :, offset:offset+3]
            y = model(x, torch.tensor([625.]), context, cache=cache, frame_offset=offset).sample
            outputs.append(y)
            with torch.no_grad():
                model(y.detach(), torch.zeros(1), context, cache=cache, frame_offset=offset, append=True)
        output = torch.cat(outputs, 2)
        output.square().mean().backward()
        gradients = {k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
        for name in ('to_q', 'to_k', 'to_v'):
            g = gradients[f'blocks.0.attn1.{name}.weight']
            assert g.isfinite().all() and g.norm() > 0
        assert all(kv.length == 36 and not kv.key.requires_grad for kv in cache[0])
        results.append((output.detach(), gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1].keys() == results[1][1].keys()
    for key in results[0][1]:
        torch.testing.assert_close(results[0][1][key], results[1][1][key], rtol=0, atol=0)


def test_causal_cache_rejects_overwrite_and_grad_writes():
    from visual_rl.models.wan_causal_transformer import ChunkKVCache
    cache = ChunkKVCache(4)
    key = torch.randn(1, 2, 2, 4)
    with pytest.raises(RuntimeError, match='no_grad'):
        cache.append(key, key, 0)
    with torch.no_grad():
        cache.append(key, key, 0)
        with pytest.raises(ValueError, match='non-contiguous'):
            cache.append(key, key, 0)
    with pytest.raises(ValueError, match='committed'):
        cache.read(key, key, 3)


def test_config_rejects_mismatched_chunks_and_schedule(monkeypatch):
    import re
    from dataclasses import replace
    from pathlib import Path

    from visual_rl.backends.wan_causal import validate_config
    from visual_rl.config import ConfigError, load_config
    path = 'configs/pond/causal/rcm_scm_sfdmd_c3_step4_mqta13.yaml'
    for name in re.findall(r'\$\{(\w+)\}', Path(path).read_text()):
        monkeypatch.setenv(name, '0'*64 if 'SHA256' in name else '/test-assets')
    c=load_config(path)
    validate_config(c)
    with pytest.raises(ConfigError, match='Latent frames'):
        validate_config(replace(c, model=replace(c.model, options={**c.model.options,'chunk_t':4})))
    with pytest.raises(ConfigError, match='mid_t'):
        validate_config(replace(c, sampling=replace(c.sampling,steps=2),
                                evaluation=replace(c.evaluation,sampling_steps=2)))
