"""Chunk-causal KV cache containers and fixed-capacity FA3 attention helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from visual_rl.models.wan_optimizations import optimizations_enabled


def _batch_regions_enabled(x: torch.Tensor) -> bool:
    return (
        torch.compiler.is_compiling()
        and optimizations_enabled()
        and not torch.is_grad_enabled()
        and x.shape[0] > 1
        and x.dtype == torch.bfloat16
        and x.shape[-1] == 1536
        and x.is_contiguous()
    )


class TextKVCache:
    def __init__(self) -> None:
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None


class RolloutTextCache:
    """Per-rollout no-grad text projection cache passed by reference through FSDP; never retained on the model or used in grad forwards."""

    def __init__(self, layers: int) -> None:
        self.encoder_hidden_states: torch.Tensor | None = None
        self.context: torch.Tensor | None = None
        self.blocks = [TextKVCache() for _ in range(layers)]


class ChunkKVCache:
    """Append-only detached storage; readers carry an immutable prefix length."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.length = 0
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None
        self.frozen = False

    def freeze(self) -> None:
        """Seal prefilled replay history so checkpoint inputs can share storage."""
        self.frozen = True

    def append(self, key: torch.Tensor, value: torch.Tensor, prefix: int) -> None:
        if self.frozen:
            raise RuntimeError("cannot write frozen replay history")
        if torch.is_grad_enabled():
            raise RuntimeError("clean context writes must run under no_grad")
        if prefix != self.length or prefix + key.shape[1] > self.capacity:
            raise ValueError("non-contiguous or overflowing causal KV cache")
        if self.key is None:
            shape = (key.shape[0], self.capacity, *key.shape[2:])
            self.key, self.value = key.new_empty(shape), value.new_empty(shape)
        assert self.key is not None and self.value is not None
        end = prefix + key.shape[1]
        self.key[:, prefix:end].copy_(key.detach())
        self.value[:, prefix:end].copy_(value.detach())
        self.length = end

    def tensor_context(
        self,
        reference: torch.Tensor,
        heads: int,
        head_dim: int,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        prefix: int,
        end: int,
        prefix_tensor: torch.Tensor | None = None,
    ) -> TensorChunkAttention:
        """Prepare outside compiled blocks; never expose Python length guards."""
        if self.frozen:
            raise RuntimeError("cannot write frozen replay history")
        if torch.is_grad_enabled():
            raise RuntimeError("tensor KV writes require no_grad")
        if prefix != self.length or not prefix < end <= self.capacity:
            raise ValueError("non-contiguous or overflowing causal KV cache")
        if self.key is None:
            shape = (reference.shape[0], self.capacity, heads, head_dim)
            # FA3 may load a whole final tile beyond seqused_k; a masked
            # probability of zero still propagates NaN from an unwritten V.
            self.key = reference.new_zeros(shape)
            self.value = reference.new_zeros(shape)
        assert self.key is not None and self.value is not None
        if prefix_tensor is None:
            prefix_tensor = torch.full((), prefix, device=reference.device, dtype=torch.int64)
        return TensorChunkAttention(cosine, sine, self.key, self.value, prefix_tensor)

    def tensor_snapshot(
        self,
        reference: torch.Tensor,
        heads: int,
        head_dim: int,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        prefix: int,
        prefix_tensor: torch.Tensor,
    ) -> TensorChunkAttention:
        """Immutable full-capacity checkpoint input, with a finite unused tail."""
        if not 0 <= prefix <= self.length:
            raise ValueError("causal KV prefix has not been committed")
        if self.frozen and self.key is not None and self.value is not None:
            # Future clean slots are finite and masked by seqused_k. The block
            # clones this bank before writing current K/V, including recomputation.
            return TensorChunkAttention(cosine, sine, self.key, self.value, prefix_tensor)
        shape = (reference.shape[0], self.capacity, heads, head_dim)
        key, value = reference.new_zeros(shape), reference.new_zeros(shape)
        # Only clean committed history is frozen. The current slot is computed
        # with gradients inside the block; future slots must remain zero for FA3.
        with torch.no_grad():
            if prefix:
                assert self.key is not None and self.value is not None
                key[:, :prefix].copy_(self.key[:, :prefix].detach())
                value[:, :prefix].copy_(self.value[:, :prefix].detach())
        return TensorChunkAttention(cosine, sine, key, value, prefix_tensor)

    def snapshot(self, prefix: int) -> ChunkKVCache:
        """Freeze only committed context for a compiled checkpoint's inputs."""
        if not 0 <= prefix <= self.length:
            raise ValueError("causal KV prefix has not been committed")
        result = ChunkKVCache(prefix)
        result.length = prefix
        if prefix:
            assert self.key is not None and self.value is not None
            result.key = self.key[:, :prefix].detach().clone()
            result.value = self.value[:, :prefix].detach().clone()
        return result

    def read(
        self, key: torch.Tensor, value: torch.Tensor, prefix: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= prefix <= self.length:
            raise ValueError("causal KV prefix has not been committed")
        if prefix == 0:
            return key, value
        assert self.key is not None and self.value is not None
        # cat materializes the prefix: later writes cannot change saved attention
        # inputs, and current K/V retain their gradients through checkpoint replay.
        return (
            torch.cat((self.key[:, :prefix].detach(), key), dim=1),
            torch.cat((self.value[:, :prefix].detach(), value), dim=1),
        )


@dataclass(frozen=True)
class ChunkAttention:
    cosine: torch.Tensor
    sine: torch.Tensor
    cache: ChunkKVCache
    prefix: int
    append: bool


@dataclass(frozen=True)
class TensorChunkAttention:
    """Fixed storage and tensor offset, with no Python prefix/append guards."""

    cosine: torch.Tensor
    sine: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    prefix: torch.Tensor


def _write_tensor_kv(
    key: torch.Tensor, value: torch.Tensor, ctx: TensorChunkAttention, size: int
) -> None:
    write = torch.arange(size, device=key.device) + ctx.prefix
    ctx.key.index_copy_(1, write, key.type_as(ctx.key))
    ctx.value.index_copy_(1, write, value.type_as(ctx.value))


def _tensor_chunk_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ctx: TensorChunkAttention,
) -> torch.Tensor:
    # Fixed-capacity varlen attention; causal rCM retains every committed
    # frame with no FIFO, sinks, or eviction.
    from flash_attn_interface import flash_attn_varlen_func

    batch, size = query.shape[:2]
    bank_key, bank_value = ctx.key, ctx.value
    if torch.is_grad_enabled():
        # Checkpoint protection: every forward/replay gets a
        # private work bank. Never mutate the immutable checkpoint input.
        bank_key = bank_key.detach().clone()
        bank_value = bank_value.detach().clone()
    capacity = bank_key.shape[1]
    write = torch.arange(size, device=query.device) + ctx.prefix
    bank_key.index_copy_(1, write, key.type_as(bank_key))
    bank_value.index_copy_(1, write, value.type_as(bank_value))
    offsets = torch.arange(batch + 1, device=query.device, dtype=torch.int32)
    return flash_attn_varlen_func(
        query.flatten(0, 1),
        bank_key.flatten(0, 1),
        bank_value.flatten(0, 1),
        cu_seqlens_q=offsets * size,
        cu_seqlens_k=offsets * capacity,
        max_seqlen_q=size,
        max_seqlen_k=capacity,
        seqused_k=(ctx.prefix + size).expand(batch).to(torch.int32),
        causal=False,
    ).unflatten(0, (batch, size))


def _sdpa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, causal: bool = False
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), is_causal=causal
    ).transpose(1, 2)
