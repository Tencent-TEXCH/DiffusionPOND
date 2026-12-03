"""CPU-only tensor-cache lifecycle and fullgraph reuse; FA3 is mocked."""
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def fake_fa3():
    monkeypatch = pytest.MonkeyPatch()
    module = ModuleType("flash_attn_interface")
    module.__spec__ = ModuleSpec("flash_attn_interface", None)

    def attention(q, k, v, *, cu_seqlens_q, cu_seqlens_k,
                  max_seqlen_q, max_seqlen_k, seqused_k, causal):
        batch = seqused_k.shape[0]
        q = q.unflatten(0, (batch, max_seqlen_q))
        k = k.unflatten(0, (batch, max_seqlen_k))
        v = v.unflatten(0, (batch, max_seqlen_k))
        valid = torch.arange(max_seqlen_k)[None, :] < seqused_k[:, None]
        # Unused allocation may contain NaNs: the real FA3 never reads it.
        k = torch.where(valid[:, :, None, None], k, 0.)
        v = torch.where(valid[:, :, None, None], v, 0.)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=valid[:, None, None, :]).transpose(1, 2).flatten(0, 1)

    module.flash_attn_varlen_func = attention
    monkeypatch.setitem(sys.modules, "flash_attn_interface", module)
    yield
    monkeypatch.undo()


def test_seven_prefixes_reuse_one_graph_and_only_clean_commit(fake_fa3):
    from visual_rl.models.wan_causal_transformer import (
        ChunkKVCache,
        _tensor_chunk_attention,
    )
    torch.set_num_threads(2)
    torch._dynamo.reset()
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(_tensor_chunk_attention, backend=backend, fullgraph=True)
    torch.manual_seed(17)
    cache = ChunkKVCache(21)
    rope = torch.zeros(1, 3, 1, 2)
    prefix_keys, prefix_values = [], []
    snapshots = []
    with torch.no_grad():
        for prefix in range(0, 21, 3):
            q, k, v = [torch.randn(1, 3, 2, 4) for _ in range(3)]
            ctx = cache.tensor_context(q, 2, 4, rope, rope, prefix, prefix + 3)
            output = compiled(q, k, v, ctx)
            keys = torch.cat(prefix_keys + [k], dim=1)
            values = torch.cat(prefix_values + [v], dim=1)
            expected = F.scaled_dot_product_attention(
                q.transpose(1, 2), keys.transpose(1, 2),
                values.transpose(1, 2)).transpose(1, 2)
            torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)
            assert cache.length == prefix  # noisy evaluations never commit
            clean_k, clean_v = k + 1, v - 1
            compiled(q, clean_k, clean_v, ctx)
            cache.length = prefix + 3  # model commits only after block success
            prefix_keys.append(clean_k.clone())
            prefix_values.append(clean_v.clone())
            snapshots.append(cache.snapshot(prefix + 3))
    assert len(graphs) == 1
    assert cache.length == 21
    for i, snapshot in enumerate(snapshots):
        torch.testing.assert_close(snapshot.key, torch.cat(prefix_keys[:i + 1], dim=1))
        torch.testing.assert_close(snapshot.value, torch.cat(prefix_values[:i + 1], dim=1))
    # No RNG operation in the compiled attention itself.
    with torch.no_grad():
        state = torch.get_rng_state().clone()
        compiled(q, clean_k, clean_v, ctx)
        assert torch.equal(state, torch.get_rng_state())


def test_gradient_snapshot_survives_later_bank_writes(fake_fa3):
    from visual_rl.models.wan_causal_transformer import ChunkKVCache, _tensor_chunk_attention
    cache = ChunkKVCache(6)
    q = torch.randn(1, 3, 2, 4)
    rope = torch.zeros(1, 3, 1, 2)
    with torch.no_grad():
        ctx = cache.tensor_context(q, 2, 4, rope, rope, 0, 3)
        _tensor_chunk_attention(q, q, q, ctx)
        cache.length = 3
        snapshot = cache.snapshot(3)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    keys, values = snapshot.read(k, v, 3)
    loss = (keys.square() + values.square()).sum()
    with torch.no_grad():
        ctx2 = cache.tensor_context(q, 2, 4, rope, rope, 3, 6)
        _tensor_chunk_attention(q, q + 2, q - 2, ctx2)
        cache.length = 6
    loss.backward()
    torch.testing.assert_close(k.grad, 2 * k)
    torch.testing.assert_close(v.grad, 2 * v)
    torch.testing.assert_close(snapshot.key, q)
    assert snapshot.key.shape[1] == 3
    with pytest.raises(RuntimeError, match="no_grad"):
        cache.tensor_context(q, 2, 4, rope, rope, 3, 6)
    with torch.no_grad(), pytest.raises(ValueError, match="non-contiguous"):
        cache.tensor_context(q, 2, 4, rope, rope, 3, 6)


def test_model_routes_compiled_calls_and_keeps_rollouts_private(fake_fa3, monkeypatch):
    monkeypatch.setenv('POND_OPTIMIZE', '1')
    from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel
    kwargs = dict(num_attention_heads=2, attention_head_dim=12, in_channels=2,
                  out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=1)
    torch.manual_seed(4)
    model = CausalWanTransformer3DModel(**kwargs)
    noise, context = torch.randn(1, 2, 6, 4, 4), torch.randn(1, 3, 16)
    cache = model.new_cache(noise)
    with torch.no_grad():
        model(noise[:, :, :3], torch.ones(1), context, cache=cache)
    assert cache[0][0].key is None  # eager denoising does not allocate storage
    model._causal_compiled_blocks = True
    model._causal_fa3 = True  # CPU fake FA3 exercises routing, not CUDA arithmetic.
    with torch.no_grad():
        model(noise[:, :, :3], torch.ones(1), context, cache=cache)
        assert cache[0][0].length == 0
        model(noise[:, :, :3], torch.zeros(1), context, cache=cache, append=True)
        assert cache[0][0].length == 12
    result = model(noise[:, :, 3:], torch.ones(1), context, cache=cache,
                   frame_offset=3).sample
    with torch.no_grad():
        model(noise[:, :, 3:], torch.zeros(1), context, cache=cache,
              frame_offset=3, append=True)
    result.square().mean().backward()
    assert model.blocks[0].attn1.to_k.weight.grad is not None
    assert cache[0][0].length == 24
    new_cache = model.new_cache(noise)
    assert new_cache[0][0].length == 0 and new_cache[0][0].key is None


def test_complete_no_grad_block_reuses_graph_across_seven_prefixes(fake_fa3, monkeypatch):
    monkeypatch.setenv('POND_OPTIMIZE', '1')
    from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel
    torch._dynamo.reset()
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    model = CausalWanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=12, in_channels=2,
        out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=1)
    model._causal_compiled_blocks = True
    model._causal_fa3 = True  # mock only; actual FA3 and rotary require CUDA.
    model.blocks[0] = torch.compile(model.blocks[0], backend=backend, fullgraph=True)
    noise, text = torch.randn(1, 2, 21, 4, 4), torch.randn(1, 3, 16)
    cache = model.new_cache(noise)
    with torch.no_grad():
        for offset in range(0, 21, 3):
            x = noise[:, :, offset:offset + 3]
            model(x, torch.ones(1), text, cache=cache, frame_offset=offset)
            assert cache[0][0].length == offset * 4
            model(x, torch.zeros(1), text, cache=cache, frame_offset=offset, append=True)
    assert len(graphs) == 1
    assert cache[0][0].length == 84


def test_tensor_cache_uncommitted_tail_starts_zero():
    from visual_rl.models.wan_causal_transformer import ChunkKVCache
    reference = torch.ones(1, 3, 2, 4, dtype=torch.bfloat16)
    rope = torch.zeros(1, 3, 1, 2)
    cache = ChunkKVCache(21)
    with torch.no_grad():
        ctx = cache.tensor_context(reference, 2, 4, rope, rope, 0, 3)
        ctx.key[:, :3].fill_(2)
        ctx.value[:, :3].fill_(3)
    assert cache.length == 0
    assert ctx.key.dtype == ctx.value.dtype == reference.dtype
    assert torch.count_nonzero(ctx.key[:, 3:]) == 0
    assert torch.count_nonzero(ctx.value[:, 3:]) == 0


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("bundle", ["0", "1"])
def test_tensor_bank_requires_bundle_and_compile(fake_fa3, monkeypatch, compiled, bundle):
    from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel, ChunkKVCache
    monkeypatch.setenv("POND_OPTIMIZE", bundle)
    calls = []
    inference, snapshot = ChunkKVCache.tensor_context, ChunkKVCache.tensor_snapshot

    def record_inference(self, *args, **kwargs):
        calls.append("inference")
        return inference(self, *args, **kwargs)

    def record_snapshot(self, *args, **kwargs):
        calls.append("snapshot")
        return snapshot(self, *args, **kwargs)

    monkeypatch.setattr(ChunkKVCache, "tensor_context", record_inference)
    monkeypatch.setattr(ChunkKVCache, "tensor_snapshot", record_snapshot)
    model = CausalWanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=12, in_channels=2,
        out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=1)
    model._causal_compiled_blocks = compiled
    model._causal_fa3 = True  # CPU fake kernel, no CUDA is loaded.
    noise, text = torch.randn(1, 2, 3, 4, 4), torch.randn(1, 3, 16)
    cache = model.new_cache(noise)
    with torch.no_grad():
        model(noise, torch.ones(1), text, cache=cache)
    model(noise, torch.ones(1), text, cache=cache).sample.mean().backward()
    assert calls == (["inference", "snapshot"] if compiled and bundle == "1" else [])
    assert cache[0][0].length == 0


def test_grad_fixed_bank_matches_prefix_path_across_seven_chunks(fake_fa3, monkeypatch):
    """Real CPU LoRA/SAC/fullgraph, fake FA3; all seven outputs backprop together."""
    from functools import partial

    from peft import LoraConfig, get_peft_model
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from visual_rl.models.wan_causal_transformer import (
        CausalWanTransformer3DModel,
        ChunkKVCache,
        compile_causal_blocks,
    )
    from visual_rl.training.sharding import _selective_context

    torch.set_num_threads(2)
    torch._dynamo.reset()
    kwargs = dict(num_attention_heads=2, attention_head_dim=12, in_channels=2,
                  out_channels=2, text_dim=16, freq_dim=8, ffn_dim=32, num_layers=1)
    torch.manual_seed(17)
    initial = CausalWanTransformer3DModel(**kwargs).state_dict()
    noise, context = torch.randn(1, 2, 21, 4, 4), torch.randn(1, 3, 16)
    real_compile = torch.compile
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def cpu_compile(fn, **options):
        options.pop("options", None)
        return real_compile(fn, backend=backend, **options)

    monkeypatch.setattr(torch, "compile", cpu_compile)
    frozen = []
    original_snapshot = ChunkKVCache.tensor_snapshot

    def audited_snapshot(self, *args, **kwargs):
        ctx = original_snapshot(self, *args, **kwargs)
        frozen.append((ctx, ctx.key.clone(), ctx.value.clone()))
        return ctx

    monkeypatch.setattr(ChunkKVCache, "tensor_snapshot", audited_snapshot)
    results = []
    graph_counts = []
    for bundle in ("0", "1"):
        monkeypatch.setenv("POND_OPTIMIZE", bundle)
        torch.manual_seed(29)
        model = CausalWanTransformer3DModel(**kwargs)
        model.load_state_dict(initial)
        model._causal_fa3 = True  # Route through fixed bank with CPU fake FA3.
        model = get_peft_model(model, LoraConfig(
            r=2, lora_alpha=2, target_modules=["to_q", "to_k", "to_v"]))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_" in name:
                    parameter.uniform_(-.1, .1)
        for i, block in enumerate(model.blocks):
            model.blocks[i] = checkpoint_wrapper(
                block, checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                context_fn=partial(_selective_context, "attention"))
        count_before = len(graphs)
        compile_causal_blocks(model)
        cache = model.new_cache(noise)
        torch.manual_seed(31)
        outputs = []
        for offset in range(0, 21, 3):
            x = noise[:, :, offset:offset + 3]
            with torch.no_grad():
                x = model(x, torch.tensor([900.]), context, cache=cache,
                          frame_offset=offset).sample
            y = model(x, torch.tensor([625.]), context, cache=cache,
                      frame_offset=offset).sample
            outputs.append(y)
            if offset < 18:
                # These writes occur before backward and must not affect saved inputs.
                with torch.no_grad():
                    model(y.detach(), torch.zeros(1), context, cache=cache,
                          frame_offset=offset, append=True)
        output = torch.cat(outputs, dim=2)
        output.square().mean().backward()
        grads = {}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                grads[name] = parameter.grad.clone()
        results.append((output.detach(), grads, torch.get_rng_state()))
        graph_counts.append(len(graphs) - count_before)

    torch.testing.assert_close(results[0][0], results[1][0], rtol=2e-5, atol=2e-6)
    assert results[0][1].keys() == results[1][1].keys()
    for name in results[0][1]:
        torch.testing.assert_close(results[0][1][name], results[1][1][name],
                                   rtol=2e-4, atol=2e-6, msg=name)
    assert torch.equal(results[0][2], results[1][2])
    assert len(frozen) == 7
    for ctx, key, value in frozen:
        torch.testing.assert_close(ctx.key, key, rtol=0, atol=0)
        torch.testing.assert_close(ctx.value, value, rtol=0, atol=0)
        prefix = int(ctx.prefix)
        assert torch.count_nonzero(ctx.key[:, prefix:]) == 0
        assert torch.count_nonzero(ctx.value[:, prefix:]) == 0
    assert all(graph_counts)
    print("CPU fullgraph counts, prefix/fixed:", graph_counts)

@pytest.mark.parametrize('checkpointed', [False, True])
def test_frozen_replay_history_matches_interleaved_gradients(fake_fa3, monkeypatch, checkpointed):
    """21 c1 chunks share one bank; checkpoint recomputation cannot mutate it."""
    from torch.utils.checkpoint import checkpoint

    from visual_rl.models.wan_causal_transformer import ChunkKVCache, _tensor_chunk_attention
    torch.manual_seed(42)
    torch.set_num_threads(2)
    clean_k, clean_v, noisy = [torch.randn(1, 21, 2, 4) for _ in range(3)]
    rope = torch.zeros(1, 1, 1, 2)
    results = []
    for prefill in (False, True):
        weight = torch.nn.Parameter(torch.tensor(.7))
        cache = ChunkKVCache(21)
        if prefill:
            with torch.no_grad():
                for i in range(20):
                    ctx = cache.tensor_context(noisy[:, i:i+1], 2, 4, rope, rope, i, i+1)
                    _tensor_chunk_attention(noisy[:, i:i+1], clean_k[:, i:i+1], clean_v[:, i:i+1], ctx)
                    cache.length = i+1
            cache.freeze()
            original_k, original_v = cache.key.clone(), cache.value.clone()
        outputs, banks = [], []
        def forward(x, ctx):
            return _tensor_chunk_attention(x * weight, x * weight, x * weight, ctx)
        for i in range(21):
            x = noisy[:, i:i+1]
            ctx = cache.tensor_snapshot(x, 2, 4, rope, rope, i, torch.tensor(i))
            banks.append(ctx.key)
            outputs.append(checkpoint(forward, x, ctx, use_reentrant=False)
                           if checkpointed else forward(x, ctx))
            if not prefill and i < 20:
                with torch.no_grad():
                    write = cache.tensor_context(x, 2, 4, rope, rope, i, i+1)
                    _tensor_chunk_attention(x, clean_k[:, i:i+1], clean_v[:, i:i+1], write)
                    cache.length = i+1
        output = torch.cat(outputs, dim=1)
        output.square().mean().backward()
        results.append((output.detach(), weight.grad.clone()))
        if prefill:
            assert len({x.data_ptr() for x in banks}) == 1
            torch.testing.assert_close(cache.key, original_k, rtol=0, atol=0)
            torch.testing.assert_close(cache.value, original_v, rtol=0, atol=0)
            with torch.no_grad(), pytest.raises(RuntimeError, match='frozen'):
                cache.tensor_context(x, 2, 4, rope, rope, 20, 21)
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
