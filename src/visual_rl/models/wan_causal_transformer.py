"""Diffusers Wan transformer with chunk-causal attention and detached clean KV context using standard Diffusers state_dict keys."""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F
from diffusers.configuration_utils import register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

from visual_rl.models import wan_causal_regions
from visual_rl.models.wan_attention import WanFA3AttnProcessor
from visual_rl.models.wan_causal_cache import (
    ChunkAttention as ChunkAttention,
    ChunkKVCache as ChunkKVCache,
    RolloutTextCache as RolloutTextCache,
    TensorChunkAttention as TensorChunkAttention,
    TextKVCache as TextKVCache,
    _batch_regions_enabled,
    _sdpa,
    _tensor_chunk_attention,
    _write_tensor_kv,
)
from visual_rl.models.wan_causal_rotary import causal_rotary
from visual_rl.models.wan_optimizations import (
    compile_streaming_blocks,
    optimizations_enabled,
)

CausalCache = tuple[list[ChunkKVCache], torch.Tensor, torch.Tensor]


class CausalWanAttnProcessor(WanFA3AttnProcessor):
    def __init__(self, backend: str = "fa3") -> None:
        self.rotary = None
        if backend == "fa3":
            super().__init__()  # reuse ART's pinned FA3 extension and diagnostics
            from flash_attn.layers.rotary import apply_rotary_emb

            self.rotary = apply_rotary_emb
        elif backend == "sdpa":
            self.attention = _sdpa
        else:
            raise ValueError("causal Wan attention must be fa3 or sdpa")

    def __call__(
        self,
        attn: torch.nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: ChunkAttention | TensorChunkAttention | None = None,
        text_kv: TextKVCache | None = None,
        _cache_only: bool = False,
    ) -> torch.Tensor:
        if attention_mask is not None or attn.add_k_proj is not None:
            raise ValueError("causal Wan supports chunked T2V, not dense masks or I2V")
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        # Also guard here: a grad-enabled direct call must never read detached K/V.
        if torch.is_grad_enabled() or encoder_hidden_states is None:
            text_kv = None
        if _cache_only and (
            torch.is_grad_enabled()
            or not isinstance(rotary_emb, TensorChunkAttention)
            or encoder_hidden_states is not None
        ):
            raise RuntimeError("cache-only attention requires no-grad tensor self-attention")
        query = None if _cache_only else attn.to_q(hidden_states)
        if text_kv is None or text_kv.key is None:
            if text_kv is not None and _batch_regions_enabled(context):
                # The short text GEMMs change BF16/LoRA rounding with batch
                # geometry. Compute each video's first K/V at B1 shape, then
                # cache as usual; all frame/query projections remain batched.
                key = torch.cat([attn.to_k(row) for row in context.split(1)])
                value = torch.cat([attn.to_v(row) for row in context.split(1)])
            else:
                key, value = attn.to_k(context), attn.to_v(context)

        def norm(x: torch.Tensor, layer: torch.nn.Module | None) -> torch.Tensor:
            if layer is None:
                return x
            if _batch_regions_enabled(x):
                return wan_causal_regions.rms(x, layer.weight, layer.eps)
            full = x.float()
            y = full * torch.rsqrt(full.square().mean(-1, keepdim=True) + layer.eps)
            return y.to(x.dtype) * layer.weight.to(x.dtype)

        if not _cache_only:
            assert query is not None
            query = norm(query, attn.norm_q).unflatten(-1, (attn.heads, -1))
        if text_kv is None or text_kv.key is None:
            key = norm(key, attn.norm_k).unflatten(-1, (attn.heads, -1))
            value = value.unflatten(-1, (attn.heads, -1))
            if text_kv is not None:
                text_kv.key, text_kv.value = key, value
        else:
            assert text_kv.key is not None and text_kv.value is not None
            key, value = text_kv.key, text_kv.value
        if rotary_emb is not None:
            ctx = rotary_emb

            def rotate(x: torch.Tensor) -> torch.Tensor:
                if self.rotary is not None:
                    if torch.compiler.is_compiling():
                        return causal_rotary(
                            x.float(), ctx.cosine[0, :, 0], ctx.sine[0, :, 0], False
                        ).to(x.dtype)
                    return self.rotary(
                        x.float(),
                        ctx.cosine[0, :, 0],
                        ctx.sine[0, :, 0],
                        interleaved=True,
                        inplace=False,
                    ).to(x.dtype)
                pairs = x.float().unflatten(-1, (-1, 2))
                even, odd = pairs.unbind(-1)
                return (
                    torch.stack((even * ctx.cosine - odd * ctx.sine, odd * ctx.cosine + even * ctx.sine), -1)
                    .flatten(-2)
                    .to(x.dtype)
                )

            if _cache_only:
                assert isinstance(ctx, TensorChunkAttention)
                key = rotate(key)
                _write_tensor_kv(key, value, ctx, key.shape[1])
                return hidden_states
            assert query is not None
            query, key = rotate(query), rotate(key)
            if isinstance(ctx, TensorChunkAttention):
                output = _tensor_chunk_attention(query, key, value, ctx)
                output = output.flatten(2).type_as(query)
                return attn.to_out[1](attn.to_out[0](output))
            if ctx.append:
                ctx.cache.append(key, value, ctx.prefix)
            key, value = ctx.cache.read(key, value, ctx.prefix)
        assert query is not None
        output = self.attention(query, key, value, causal=False).flatten(2).type_as(query)
        return attn.to_out[1](attn.to_out[0](output))


def _time_conditioning(
    embedder: torch.nn.Module, embedding: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # FP32 GEMV/GEMM batch changes can cross the later BF16 rounding boundary.
    # Preserve B1 arithmetic only for optimized sampling; heavy blocks stay batched.
    if optimizations_enabled() and not torch.is_grad_enabled() and len(embedding) > 1:
        times = [embedder.time_embedder(row) for row in embedding.split(1)]
        gates = [embedder.time_proj(F.silu(time)) for time in times]
        return torch.cat(times), torch.cat(gates).unflatten(1, (6, -1))
    time = embedder.time_embedder(embedding)
    return time, embedder.time_proj(F.silu(time)).unflatten(1, (6, -1))


def _causal_block_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb: ChunkAttention | TensorChunkAttention,
    text_kv: TextKVCache | None = None,
    _cache_only: bool = False,
) -> torch.Tensor:
    # Retain native Wan residual rounding; stock Diffusers promotes gates to
    # FP32, which is a numerical change for this pretrained causal model.
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        self.scale_shift_table + temb.float()
    ).chunk(6, dim=1)

    def norm(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return layer(x).to(x.dtype)

    x = hidden_states
    if _cache_only:
        if _batch_regions_enabled(x) and self.norm2.weight is not None and self.norm2.bias is not None:
            normalized = wan_causal_regions.modulated(
                x, self.scale_shift_table, temb, self.norm1.eps
            )
        else:
            normalized = (norm(self.norm1, x).float() * (1 + scale) + shift).to(x.dtype)
        self.attn1(normalized, rotary_emb=rotary_emb, _cache_only=True)
        return x
    if _batch_regions_enabled(x) and self.norm2.weight is not None and self.norm2.bias is not None:
        y = self.attn1(
            wan_causal_regions.modulated(x, self.scale_shift_table, temb, self.norm1.eps),
            rotary_emb=rotary_emb,
        )
        x, normalized = wan_causal_regions.residual_affine(
            x, y, self.scale_shift_table, temb, self.norm2.weight, self.norm2.bias, self.norm2.eps
        )
        cross = self.attn2(normalized, encoder_hidden_states=encoder_hidden_states, text_kv=text_kv)
        x, normalized = wan_causal_regions.residual_modulated(
            x, cross, self.scale_shift_table, temb, self.norm3.eps
        )
        return x + self.ffn(normalized) * ff_gate.to(x.dtype)
    y = self.attn1(
        (norm(self.norm1, x).float() * (1 + scale) + shift).to(x.dtype), rotary_emb=rotary_emb
    )
    x = x + y * gate.to(x.dtype)
    x = x + self.attn2(norm(self.norm2, x), encoder_hidden_states=encoder_hidden_states, text_kv=text_kv)
    y = self.ffn((norm(self.norm3, x).float() * (1 + ff_scale) + ff_shift).to(x.dtype))
    return x + y * ff_gate.to(x.dtype)


class CausalWanTransformer3DModel(WanTransformer3DModel):
    @register_to_config
    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        num_attention_heads: int = 12,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 8960,
        num_layers: int = 30,
        cross_attn_norm: bool = True,
        qk_norm: str = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: int | None = None,
        added_kv_proj_dim: int | None = None,
        rope_max_seq_len: int = 1024,
    ) -> None:
        if patch_size[0] != 1 or image_dim is not None or added_kv_proj_dim is not None:
            raise ValueError("causal Wan currently supports temporal-patch-1 T2V only")
        super().__init__(
            patch_size, num_attention_heads, attention_head_dim, in_channels, out_channels,
            text_dim, freq_dim, ffn_dim, num_layers, cross_attn_norm, qk_norm, eps,
            image_dim, added_kv_proj_dim, rope_max_seq_len,
        )
        # Reuse all Diffusers parameter modules/names; only residual/cache forward differs.
        self._causal_compiled_blocks = False
        for block in self.blocks:
            block.forward = MethodType(_causal_block_forward, block)
        self.set_causal_attention("sdpa")

    def set_causal_attention(self, backend: str) -> None:
        self._causal_fa3 = backend == "fa3"
        for block in self.blocks:
            block.attn1.set_processor(CausalWanAttnProcessor(backend))
            block.attn2.set_processor(CausalWanAttnProcessor(backend))

    def new_cache(self, noise: torch.Tensor) -> CausalCache:
        _, _, frames, height, width = noise.shape
        _, ph, pw = self.config.patch_size
        height, width = height // ph, width // pw
        head_dim = self.config.attention_head_dim
        spatial = 2 * (head_dim // 6)
        dimensions = (head_dim - 2 * spatial, spatial, spatial)
        axes = []
        for length, dim in zip((frames, height, width), dimensions):
            frequency = 1.0 / (
                10000.0 ** (torch.arange(0, dim, 2, device=noise.device).float() / dim)
            )
            axes.append(torch.arange(length, device=noise.device).float()[:, None] * frequency)
        angles = torch.cat(
            (
                axes[0][:, None, None].expand(frames, height, width, -1),
                axes[1][None, :, None].expand(frames, height, width, -1),
                axes[2][None, None, :].expand(frames, height, width, -1),
            ),
            -1,
        ).reshape(1, frames * height * width, 1, -1)
        return [ChunkKVCache(frames * height * width) for _ in self.blocks], angles.cos(), angles.sin()

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        cache: CausalCache,
        frame_offset: int = 0,
        append: bool = False,
        return_dict: bool = True,
        text_cache: RolloutTextCache | None = None,
        _cache_only: bool = False,
    ) -> Transformer2DModelOutput | tuple[torch.Tensor] | None:
        if _cache_only and not (
            append
            and not torch.is_grad_enabled()
            and optimizations_enabled()
            and self._causal_compiled_blocks
            and self._causal_fa3
        ):
            raise RuntimeError("cache-only forward requires optimized compiled no-grad append")
        batch, _, frames, height, width = hidden_states.shape
        pt, ph, pw = self.config.patch_size
        h, w = height // ph, width // pw
        if height % ph or width % pw or timestep.numel() != batch:
            raise ValueError("invalid chunk shape or per-video timestep")
        # Linear patchification preserves native checkpoint arithmetic, with the
        # standard Diffusers Conv3d weight layout and unchanged tensor values.
        x = hidden_states.reshape(batch, -1, frames, h, ph, w, pw)
        x = x.permute(0, 2, 3, 5, 1, 4, 6).flatten(4).flatten(1, 3)
        x = F.linear(x, self.patch_embedding.weight.flatten(1), self.patch_embedding.bias)
        half = self.config.freq_dim // 2
        positions = timestep.reshape(-1).double()
        frequency = 10000.0 ** (-torch.arange(half, device=x.device).double() / half)
        angles = positions[:, None] * frequency
        embedding = torch.cat((angles.cos(), angles.sin()), -1).float()
        with torch.autocast(x.device.type, enabled=False):
            temb, gates = _time_conditioning(self.condition_embedder, embedding)
        # Discard before checkpoint dispatch, so even a no_grad checkpoint
        # first pass cannot capture detached text state for a training call.
        if torch.is_grad_enabled():
            text_cache = None
        if text_cache is None or text_cache.context is None:
            context = self.condition_embedder.text_embedder(encoder_hidden_states)
            if text_cache is not None:
                text_cache.context = context
        else:
            context = text_cache.context
        caches, cosine, sine = cache
        prefix, end = frame_offset * h * w, (frame_offset + frames) * h * w
        tensor_cache = (
            optimizations_enabled() and self._causal_compiled_blocks and self._causal_fa3
        )
        # Device fill avoids copying a host scalar to CUDA for each layer.
        prefix_tensor = (
            torch.full((), prefix, device=x.device, dtype=torch.int64) if tensor_cache else None
        )
        for index, (block, kv) in enumerate(zip(self.blocks, caches)):
            # Dynamo lifts cache tensors into checkpoint HOP inputs. Later
            # appends change their version even outside the committed prefix.
            # Snapshot outside the compiled block, never the whole capacity.
            if (
                torch.is_grad_enabled()
                and not append
                and self._causal_compiled_blocks
                and not tensor_cache
            ):
                kv = kv.snapshot(prefix)
            ctx: ChunkAttention | TensorChunkAttention
            if tensor_cache:
                assert prefix_tensor is not None
                if torch.is_grad_enabled():
                    if append:
                        raise RuntimeError("clean context writes must run under no_grad")
                    ctx = kv.tensor_snapshot(
                        x,
                        self.config.num_attention_heads,
                        self.config.attention_head_dim,
                        cosine[:, prefix:end],
                        sine[:, prefix:end],
                        prefix,
                        prefix_tensor,
                    )
                else:
                    ctx = kv.tensor_context(
                        x,
                        self.config.num_attention_heads,
                        self.config.attention_head_dim,
                        cosine[:, prefix:end],
                        sine[:, prefix:end],
                        prefix,
                        end,
                        prefix_tensor,
                    )
            else:
                ctx = ChunkAttention(cosine[:, prefix:end], sine[:, prefix:end], kv, prefix, append)
            if torch.is_grad_enabled() and self.gradient_checkpointing and not append:
                x = self._gradient_checkpointing_func(block, x, context, gates, ctx)
            else:
                text_kv = None if text_cache is None else text_cache.blocks[index]
                kwargs = {"_cache_only": True} if _cache_only and index == len(self.blocks) - 1 else {}
                x = block(x, context, gates, ctx, text_kv, **kwargs)
            if tensor_cache and append:
                # Denoising overwrites the uncommitted slot; only the separate
                # clean append commits it, after the compiled block succeeds.
                kv.length = end
        if _cache_only:
            return None
        with torch.autocast(x.device.type, enabled=False):
            shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
            x = self.proj_out(self.norm_out(x).to(x.dtype) * (1 + scale) + shift)
        x = x.reshape(batch, frames, h, w, pt, ph, pw, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = x.flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)


def compile_causal_blocks(model: torch.nn.Module, *, fullgraph: bool = True) -> torch.nn.Module:
    """Compile checkpointed blocks while preserving committed cache inputs."""
    budget = 64 * len(model.blocks)
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, budget)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, budget
    )
    result = compile_streaming_blocks(model, fullgraph=fullgraph)
    native = model.get_base_model() if hasattr(model, "get_base_model") else model
    native._causal_compiled_blocks = True
    return result
