"""Native Wan processor parity, including activation-checkpoint backward."""

import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from visual_rl.models.wan_attention import WanFA3AttnProcessor


@pytest.fixture(autouse=True)
def hopper_fa3():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("FA3 Hopper environment required")
    pytest.importorskip("flash_attn_interface")


def _assert_attention_parity(cross, recompute, compiled, policy="block"):
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    torch.manual_seed(41)
    native = WanTransformerBlock(256, 512, 2).cuda().attn1
    optimized = copy.deepcopy(native)
    optimized.set_processor(WanFA3AttnProcessor())
    if compiled:
        optimized = torch.compile(optimized, fullgraph=True)
    x = torch.randn(2, 257, 256, device='cuda', dtype=torch.bfloat16)
    text = torch.randn(2, 31, 256, device='cuda', dtype=torch.bfloat16) if cross else None
    freqs = None if cross else torch.polar(torch.ones(1, 1, 257, 64, device='cuda', dtype=torch.float64),
                                          torch.randn(1, 1, 257, 64, device='cuda', dtype=torch.float64))
    outputs, gradients = [], []
    for attention in (native, optimized):
        inputs = x.clone().requires_grad_()
        def forward(value):
            return attention(value, encoder_hidden_states=text, rotary_emb=freqs)
        with torch.autocast('cuda', dtype=torch.bfloat16), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            from visual_rl.training.sharding import _selective_context

            context = {} if policy == "block" else {"context_fn": partial(_selective_context, policy)}
            output = checkpoint(forward, inputs, use_reentrant=False, **context) if recompute else forward(inputs)
            output.float().square().mean().backward()
        outputs.append(output.detach())
        gradients.append([inputs.grad]+[p.grad for p in attention.parameters() if p.grad is not None])
    torch.testing.assert_close(outputs[0], outputs[1], rtol=.03, atol=.003)
    assert len(gradients[0]) == len(gradients[1])
    for reference, actual in zip(*gradients):
        assert torch.isfinite(actual).all()
        relative = torch.linalg.vector_norm(actual.float()-reference.float()) / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
        assert relative < .03, float(relative)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_fa3_native_wan_forward_backward(cross, recompute, compiled):
    _assert_attention_parity(cross, recompute, compiled)


@pytest.mark.parametrize("policy", ["attention", "mm"])
def test_fa3_compiled_selective_checkpoint(policy):
    _assert_attention_parity(False, True, True, policy)


def test_install_before_fsdp_device_placement():
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    from visual_rl.models.wan_attention import install_wan_fa3

    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([WanTransformerBlock(256, 512, 2)])
    install_wan_fa3(model, device=torch.device("cuda", 0))
    assert next(model.parameters()).device.type == "cpu"
    assert isinstance(model.blocks[0].attn1.processor, WanFA3AttnProcessor)
    assert isinstance(model.blocks[0].attn2.processor, WanFA3AttnProcessor)


@pytest.mark.parametrize("policy", ["block", "attention", "mm"])
def test_compiled_lora_block_inference_and_checkpoint(policy):
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    from peft import LoraConfig, inject_adapter_in_model

    from visual_rl.models.wan_assets import compile_blocks
    from visual_rl.training.sharding import _selective_context

    torch.manual_seed(52)
    native = WanTransformerBlock(256, 512, 2).cuda().requires_grad_(False)
    native = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"]), native)
    for attention in (native.attn1, native.attn2):
        attention.set_processor(WanFA3AttnProcessor())
    extra = {} if policy == "block" else {"context_fn": partial(_selective_context, policy)}
    optimized = checkpoint_wrapper(copy.deepcopy(native), **extra)
    compile_blocks(SimpleNamespace(blocks=[optimized]), fullgraph=True)
    x = torch.randn(1, 257, 256, device="cuda", dtype=torch.bfloat16)
    text = torch.randn(1, 31, 256, device="cuda", dtype=torch.bfloat16)
    temb = torch.randn(1, 6, 256, device="cuda")
    freqs = torch.polar(torch.ones(1, 1, 257, 64, device="cuda", dtype=torch.float64),
                        torch.randn(1, 1, 257, 64, device="cuda", dtype=torch.float64))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        rollout = optimized(x, text, temb, freqs)
        torch.testing.assert_close(rollout, native(x, text, temb, freqs),
                                   rtol=.03, atol=.003)
    results, grads = [], []
    for block in (native, optimized):
        inputs = x.clone().requires_grad_()
        extra = {} if policy == "block" else {"context_fn": partial(_selective_context, policy)}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = (block(inputs, text, temb, freqs) if block is optimized else
                      checkpoint(block, inputs, text, temb, freqs, use_reentrant=False, **extra))
            output.float().square().mean().backward()
        results.append(output.detach())
        grads.append(torch.cat([inputs.grad.float().flatten()] +
                               [p.grad.float().flatten() for p in block.parameters() if p.grad is not None]))
    # ReFL samples under no_grad, then replays the policy with a reward cotangent.
    # Preserve its production guard across all checkpoint policies.
    torch.testing.assert_close(rollout, results[1], rtol=.002, atol=.002)
    torch.testing.assert_close(*results, rtol=.03, atol=.003)
    assert torch.isfinite(grads[1]).all()
    assert torch.linalg.vector_norm(grads[1]-grads[0]) / torch.linalg.vector_norm(grads[0]) < .03
