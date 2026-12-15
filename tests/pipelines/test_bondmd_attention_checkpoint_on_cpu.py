from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from verl_omni.pipelines.minimax_h3_bondmd.attention_checkpoint import enable_attention_checkpoint

_calls = 0


@torch.library.custom_op('bondmd_preserve_test::_flash_attn_forward', mutates_args=())
def _flash_attn_forward(x: torch.Tensor) -> torch.Tensor:
    global _calls
    _calls += 1
    return x.sin()


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], output)


def _backward(ctx, grad):
    x, output = ctx.saved_tensors
    return grad * (x.cos() + output * 0)


_flash_attn_forward.register_autograd(_backward, setup_context=_setup)


def _kernel():
    pass


def test_selective_checkpoint_preserves_output_and_gradient_without_recompute(monkeypatch):
    from diffusers.models import attention_dispatch as dispatch

    monkeypatch.setitem(
        dispatch._HUB_KERNELS_REGISTRY,
        dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB,
        SimpleNamespace(kernel_fn=_kernel),
    )

    class Module:
        is_gradient_checkpointing = True

        def enable_gradient_checkpointing(self, gradient_checkpointing_func):
            self.fn = gradient_checkpointing_func

    module = Module()
    enable_attention_checkpoint(module)
    global _calls
    results = []
    for fn in (lambda f, x: checkpoint(f, x, use_reentrant=False), module.fn):
        _calls = 0
        x = torch.linspace(0.1, 0.3, 8, requires_grad=True)
        output = fn(lambda z: _flash_attn_forward(z).square(), x)
        output.sum().backward()
        results.append((output.detach(), x.grad, _calls))
    assert results[0][2] == 2 and results[1][2] == 1
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])


def test_refuses_disabled_checkpointing():
    with pytest.raises(ValueError, match="requires gradient checkpointing"):
        enable_attention_checkpoint(SimpleNamespace(is_gradient_checkpointing=False))


def test_refuses_unloaded_backend(monkeypatch):
    from diffusers.models import attention_dispatch as dispatch

    monkeypatch.setitem(
        dispatch._HUB_KERNELS_REGISTRY,
        dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB,
        SimpleNamespace(kernel_fn=None),
    )
    with pytest.raises(ValueError, match="loaded FA3"):
        enable_attention_checkpoint(SimpleNamespace(is_gradient_checkpointing=True))


def test_selected_blocks_only_preserve_requested_attention(monkeypatch):
    from diffusers.models import attention_dispatch as dispatch

    monkeypatch.setitem(
        dispatch._HUB_KERNELS_REGISTRY,
        dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB,
        SimpleNamespace(kernel_fn=_kernel),
    )

    class Block(torch.nn.Module):
        def forward(self, x):
            return _flash_attn_forward(x).square()

    class Module:
        is_gradient_checkpointing = True
        transformer_blocks = torch.nn.ModuleList([Block(), Block()])

        def enable_gradient_checkpointing(self, gradient_checkpointing_func):
            self.fn = gradient_checkpointing_func

    module = Module()
    enable_attention_checkpoint(module, 1)
    global _calls
    _calls = 0
    x = torch.linspace(0.1, 0.3, 8, requires_grad=True)
    module.fn(module.transformer_blocks[1], module.fn(module.transformer_blocks[0], x)).sum().backward()
    assert _calls == 3
    actual = x.grad.clone()
    x.grad = None
    module.transformer_blocks[1](module.transformer_blocks[0](x)).sum().backward()
    assert torch.equal(actual, x.grad)
