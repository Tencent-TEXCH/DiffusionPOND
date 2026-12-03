"""Opaque torch.compile custom op wrapping FlashAttention rotary embedding to preserve its FP32 kernel and conjugate backward."""
import torch


@torch.library.custom_op("visual_rl::causal_rotary", mutates_args=())
def causal_rotary(x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor,
                  conjugate: bool = False) -> torch.Tensor:
    from flash_attn.ops.triton.rotary import apply_rotary
    return apply_rotary(x, cosine, sine, interleaved=True, inplace=False,
                        conjugate=conjugate)


@causal_rotary.register_fake
def _fake(
    x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, conjugate: bool = False
) -> torch.Tensor:
    return torch.empty_like(x)


def _setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool],
    output: torch.Tensor,
) -> None:
    _, cosine, sine, conjugate = inputs
    ctx.save_for_backward(cosine, sine)
    ctx.conjugate = conjugate


def _backward(
    ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
) -> tuple[torch.Tensor, None, None, None]:
    cosine, sine = ctx.saved_tensors
    return causal_rotary(gradient, cosine, sine, not ctx.conjugate), None, None, None


causal_rotary.register_autograd(_backward, setup_context=_setup_context)
