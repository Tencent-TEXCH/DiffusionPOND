"""CPU equivalence and lifetime contracts for rollout-owned text projections."""
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

from visual_rl.models.wan_causal import CausalWanPolicy, causal_rollout, causal_schedule
from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel


def make_model(checkpoint, dropout=0.):
    model = CausalWanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=12, in_channels=2,
        out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=2)
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=2, lora_dropout=dropout,
        target_modules=['to_q', 'to_k', 'to_v', 'linear_1', 'linear_2']))
    model.add_adapter('other', LoraConfig(r=2, lora_alpha=2, lora_dropout=dropout,
        target_modules=['to_q', 'to_k', 'to_v', 'linear_1', 'linear_2']))
    # Nonzero A and B exercise every LoRA gradient, including text projections.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'lora_' in name:
                p.uniform_(-.1, .1)
    native = model.base_model.model
    if checkpoint == 'native':
        native.enable_gradient_checkpointing()
    elif checkpoint != 'none':
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        from visual_rl.training.sharding import _selective_context
        kwargs = {} if checkpoint == 'block' else {'context_fn': partial(_selective_context, checkpoint)}
        for i, block in enumerate(native.blocks):
            native.blocks[i] = checkpoint_wrapper(block, **kwargs)
    return model


def run_sequence(monkeypatch, enabled, checkpoint, grad, dropout=0.):
    monkeypatch.setenv('POND_OPTIMIZE', '1')
    torch.manual_seed(91)
    model = make_model(checkpoint, dropout)
    native = model.base_model.model
    adapter = SimpleNamespace(transformer=model, causal_chunks=(1, 1),
                              config=SimpleNamespace(timestep_scale=1000.))
    embeds = torch.randn(3, 4, 16)
    policy = CausalWanPolicy(adapter, embeds)
    noise = torch.randn(2, 2, 3, 4, 4)
    sigmas = causal_schedule(3, {'sigma_max': 1600, 'mid_t': [.8, .4]})
    counts = {}
    handles = []
    modules = {'text': native.condition_embedder.text_embedder}
    for i, block in enumerate(native.blocks):
        for projection in ('to_q', 'to_k', 'to_v'):
            modules[f'{i}.{projection}'] = getattr(block.attn2, projection)
    for name, module in modules.items():
        def count(module, args, name=name):
            mode = 'grad' if torch.is_grad_enabled() else 'no_grad'
            counts[name, mode] = counts.get((name, mode), 0) + 1
        handles.append(module.register_forward_pre_hook(count))
    records = []
    # Reuse the original policy. No model/cache/conditioning pointer heuristic
    # may let the second rollout inherit values from the first.
    for iteration in range(3):
        if iteration:
            with torch.no_grad():
                # Simulates adapter updates and online/EMA base-weight swaps.
                for name, p in model.named_parameters():
                    if 'lora_' in name or 'base_layer.weight' in name:
                        p.add_(.007 * iteration)
                embeds.add_(.03)
        model.set_adapter('other' if iteration == 1 else 'default')
        rows = torch.tensor([0, 2] if iteration != 1 else [2, 1])
        model.zero_grad(set_to_none=True)
        history, chunks = [], []
        policy.on_chunk = lambda x, offset: chunks.append((offset, x.clone()))
        rng = torch.Generator().manual_seed(52 + iteration)
        # Hold batch noise ordering and time conditioning fixed in both runs.
        with monkeypatch.context() as patch:
            if not enabled:
                patch.setattr("visual_rl.models.wan_causal_transformer.RolloutTextCache", lambda _: None)
            output = causal_rollout(policy, noise, sigmas, rows, steps=3,
                                    generator=rng, grad=grad, history=history)
        forward_counts = counts.copy()
        if grad:
            output.square().mean().backward()
        gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
        if grad:
            assert gradients.keys() == {n for n, p in model.named_parameters() if p.requires_grad}
            assert all(torch.isfinite(g).all() for g in gradients.values())
            assert any('text_embedder' in n and g.abs().max() > 0 for n, g in gradients.items())
            assert any('attn2.to_k' in n and g.abs().max() > 0 for n, g in gradients.items())
        assert policy._text_cache is None
        records.append((output.detach(), history, chunks, gradients, rng.get_state(), torch.get_rng_state(),
                        forward_counts, counts.copy()))
        counts.clear()
    for handle in handles:
        handle.remove()
    return records


@pytest.mark.parametrize('checkpoint', ['none', 'native', 'block', 'attention', 'mm'])
@pytest.mark.parametrize('grad', [False, True])
def test_rollout_text_cache_exact(monkeypatch, checkpoint, grad):
    baseline = run_sequence(monkeypatch, False, checkpoint, grad)
    cached = run_sequence(monkeypatch, True, checkpoint, grad)
    for ref, got in zip(baseline, cached):
        # Includes each step's per-chunk clean outputs, final output, callbacks,
        # all trainable gradients, generator state and global dropout RNG state.
        torch.testing.assert_close(ref[:6], got[:6], rtol=0, atol=0)
        for name in ('text', '0.to_k', '0.to_v', '1.to_k', '1.to_v'):
            assert ref[6][name, 'no_grad'] == (8 if grad else 11)
            assert got[6][name, 'no_grad'] == 1
            if grad:
                assert ref[6][name, 'grad'] == got[6][name, 'grad'] == 3
                assert ref[7][name, 'grad'] == got[7][name, 'grad']
                if checkpoint != 'none' and name != 'text':
                    assert got[7][name, 'grad'] == 6
        for name in ('0.to_q', '1.to_q'):
            for mode in ('no_grad', 'grad'):
                assert ref[7].get((name, mode), 0) == got[7].get((name, mode), 0)


def test_training_dropout_keeps_projection_rng(monkeypatch):
    ref = run_sequence(monkeypatch, False, 'native', True, dropout=.2)
    got = run_sequence(monkeypatch, True, 'native', True, dropout=.2)
    torch.testing.assert_close(ref, got, rtol=0, atol=0)


def test_fp32_grad_call_ignores_populated_cache():
    from visual_rl.models.wan_causal_transformer import RolloutTextCache
    torch.manual_seed(73)
    model = make_model('native')
    native = model.base_model.model
    noise, context = torch.randn(1, 2, 2, 4, 4), torch.randn(1, 4, 16)
    text_cache = RolloutTextCache(2)
    results = []
    for enabled in (False, True):
        model.zero_grad(set_to_none=True)
        cache = native.new_cache(noise)
        tc = text_cache if enabled else None
        outputs = []
        for offset in (0, 1):
            with torch.no_grad():
                y = model(noise[:, :, offset:offset+1], torch.tensor([400.]), context,
                          cache=cache, frame_offset=offset, text_cache=tc).sample
                outputs.append(y)
                model(y, torch.zeros(1), context, cache=cache,
                      frame_offset=offset, append=True, text_cache=tc)
        if enabled:
            assert text_cache.context.dtype == torch.float32
            assert not text_cache.context.requires_grad
            assert all(not c.key.requires_grad and not c.value.requires_grad for c in tc.blocks)
        # Even explicitly passing a populated cache with different conditioning
        # into a grad call must recompute the text embedder and every K/V.
        y = model(noise[:, :, :1], torch.tensor([300.]), context + .5,
                  cache=cache, text_cache=tc).sample
        y.square().mean().backward()
        gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        clean_kv = [(kv.length, kv.key.clone(), kv.value.clone()) for kv in cache[0]]
        results.append((outputs, y.detach(), gradients, clean_kv))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
