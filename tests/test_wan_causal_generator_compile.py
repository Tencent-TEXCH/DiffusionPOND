"""Dynamo fullgraph contract for causal cache and checkpoint boundaries.

CPU/eager compiler backend exercises capture, not CUDA kernel performance.
"""
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("bundle", ["0", "1"])
@pytest.mark.parametrize("policy_compile", [False, True])
def test_generator_compiler_routing(monkeypatch, bundle, policy_compile):
    from visual_rl.backends.wan_causal import CausalWanFamily

    @dataclass
    class Model:
        options: dict

    @dataclass
    class Config:
        model: Model

    config = Config(Model({"compile": policy_compile}))
    family = CausalWanFamily()
    model = object()
    events = []

    def wrap(c, session, actual, block_type, compile_fn, **kwargs):
        events.append((actual, c.model.options["compile"], compile_fn.__name__))
        return actual

    monkeypatch.setenv("POND_OPTIMIZE", bundle)
    monkeypatch.setattr(family, "_wrap", wrap)
    parts = SimpleNamespace(adapter=SimpleNamespace(trainable_module=model))
    assert family.wrap_policy(config, parts, object()) is model
    assert events == [(model, policy_compile,
                       "compile_causal_blocks" if policy_compile else "compile_blocks")]
    assert config.model.options == {"compile": policy_compile}


@pytest.mark.parametrize('text_cached', [False, True])
def test_fullgraph_cache_checkpoint_forward_backward(monkeypatch, text_cached):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from visual_rl.models.wan_causal_transformer import (
        CausalWanTransformer3DModel,
        RolloutTextCache,
        compile_causal_blocks,
    )
    from visual_rl.training.sharding import _selective_context

    torch.set_num_threads(2)
    torch._dynamo.reset()
    kwargs = dict(num_attention_heads=2, attention_head_dim=12, in_channels=2,
                  out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=1)
    torch.manual_seed(271)
    initial = CausalWanTransformer3DModel(**kwargs).state_dict()
    noise = torch.randn(1, 2, 21, 4, 4)
    context = torch.randn(1, 3, 16)
    real_compile = torch.compile
    captured = []

    def counted_backend(graph, inputs):
        captured.append(graph)
        return graph.forward

    def cpu_compile(fn, **options):
        assert options["fullgraph"] is True
        options.pop("options", None)  # Inductor flags do not apply to graph.forward.
        return real_compile(fn, backend=counted_backend, **options)

    monkeypatch.setattr(torch, "compile", cpu_compile)
    results = []
    for compiled in (False, True):
        torch.manual_seed(273)
        model = CausalWanTransformer3DModel(**kwargs)
        model.load_state_dict(initial)
        if text_cached:
            from peft import LoraConfig, get_peft_model
            model = get_peft_model(model, LoraConfig(
                r=2, lora_alpha=2, target_modules=['to_q', 'to_k', 'to_v']))
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if 'lora_' in name:
                        parameter.uniform_(-.1, .1)
        for i, block in enumerate(model.blocks):
            model.blocks[i] = checkpoint_wrapper(
                block, checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                context_fn=partial(_selective_context, "attention"))
        if compiled:
            compile_causal_blocks(model, fullgraph=True)
        torch.manual_seed(314)
        cache = model.new_cache(noise)
        text_cache = RolloutTextCache(1) if compiled and text_cached else None
        outputs = []
        for offset in range(0, 21, 3):
            x = noise[:, :, offset:offset + 3]
            with torch.no_grad():
                x = model(x, torch.tensor([900.]), context, cache=cache,
                          frame_offset=offset, text_cache=text_cache).sample
            y = model(x, torch.tensor([625.]), context, cache=cache,
                      frame_offset=offset, text_cache=text_cache).sample
            outputs.append(y)
            if offset < 18:
                with torch.no_grad():
                    model(y.detach(), torch.zeros(1), context, cache=cache,
                          frame_offset=offset, append=True, text_cache=text_cache)
        output = torch.cat(outputs, dim=2)
        output.square().mean().backward()
        grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        results.append((output.detach(), grads, torch.get_rng_state(),
                        [(kv.key[:, :kv.length].clone(), kv.value[:, :kv.length].clone(),
                          kv.length) for kv in cache[0]]))
    assert captured, "fullgraph compiler did not capture any block"
    assert len(results[0][1]) == len(results[1][1])
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for a, b in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(results[0][2], results[1][2])
    for a, b in zip(results[0][3], results[1][3]):
        assert a[2] == b[2]
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
