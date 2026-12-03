"""FA3 processor for the pinned diffusers Wan2.1 T2V attention ABI."""

import torch


class WanFA3AttnProcessor:
    """Retain native projections, QK normalization and FP64 RoPE; replace SDPA only."""

    def __init__(self) -> None:
        try:
            from flash_attn_interface import flash_attn_func
        except ImportError as error:
            raise RuntimeError(
                "Wan FA3 is unavailable; install the optional extension with "
                "scripts/install_wan_fa3.sh (see docs/wan-fa3.md)"
            ) from error
        self.attention = flash_attn_func
        # Preserve native FP64 arithmetic and both attention-boundary casts.
        # R07's cast-before-stack path is the default; attributes remain available
        # to diagnostic tests comparing the original and optimized expressions.
        self.real_fp64_rope = True
        self.rope_boundary_stack = True

    def __call__(
        self,
        attn: torch.nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None or attn.add_k_proj is not None:
            raise ValueError("Wan FA3 supports unmasked T2V self/cross attention only")
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        query, key, value = [x.unflatten(2, (attn.heads, -1)).transpose(1, 2)
                             for x in (query, key, value)]
        query_dtype = query.dtype
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else query.dtype
        if rotary_emb is not None:
            def rotate(x: torch.Tensor) -> torch.Tensor:
                if self.real_fp64_rope:
                    # Keep FP64 arithmetic and the native intermediate rounding
                    # before the attention boundary; real ops permit fusion.
                    paired = x.to(torch.float64).unflatten(3, (-1, 2))
                    real, imag = paired.unbind(-1)
                    cos, sin = rotary_emb.real, rotary_emb.imag
                    rotated_real = real * cos - imag * sin
                    rotated_imag = real * sin + imag * cos
                    if self.rope_boundary_stack:
                        # Preserve FP64 -> native intermediate -> FA3 precision,
                        # but concatenate after those same elementwise casts.
                        # AOT then need not retain a full FP64 stack just to
                        # recreate the lower-precision attention input backward.
                        return torch.stack((rotated_real.to(x.dtype).to(dtype),
                                            rotated_imag.to(x.dtype).to(dtype)),
                                           dim=-1).flatten(3, 4)
                    return torch.stack((rotated_real, rotated_imag),
                                       dim=-1).flatten(3, 4).type_as(x)
                rotated = torch.view_as_complex(x.to(torch.float64).unflatten(3, (-1, 2)))
                return torch.view_as_real(rotated * rotary_emb).flatten(3, 4).type_as(x)

            query, key = rotate(query), rotate(key)
        # Native SDPA applies CUDA autocast after FP32 QK norm and FP64 RoPE.
        # FA3's custom op needs that same boundary made explicit.
        output = self.attention(query.to(dtype).transpose(1, 2), key.to(dtype).transpose(1, 2),
                                value.to(dtype).transpose(1, 2),
                                causal=False).flatten(2, 3).to(query_dtype)
        return attn.to_out[1](attn.to_out[0](output))


def install_wan_fa3(
    transformer: torch.nn.Module, *, device: str | torch.device
) -> torch.nn.Module:
    # FSDP loads the generator on CPU, then moves/shards it on this target GPU.
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        raise ValueError("Wan FA3 requires a Hopper GPU")
    for block in transformer.blocks:
        for attention in (block.attn1, block.attn2):
            if attention.add_k_proj is not None:
                raise ValueError("Wan FA3 supports T2V only")
            attention.set_processor(WanFA3AttnProcessor())
    return transformer
