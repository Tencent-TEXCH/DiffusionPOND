"""Chunkwise causal Wan policy, schedule, and generator loader."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch

from visual_rl.models import wan_causal_transformer
from visual_rl.models.replay import batch_scale
from visual_rl.models.wan import WanT2VAdapter
from visual_rl.models.wan_causal_cache import RolloutTextCache
from visual_rl.models.wan_causal_transformer import CausalCache, CausalWanTransformer3DModel
from visual_rl.models.wan_conditioning import require_native_version
from visual_rl.models.wan_optimizations import optimizations_enabled


class ChunkObserver(Protocol):
    """Callback notified when a causal rollout finishes one latent chunk."""

    def __call__(self, latents: torch.Tensor, start: int) -> None: ...


class CausalPolicy(Protocol):
    """Chunk-causal velocity predictor owning chunk geometry and KV cache."""

    first_chunk_t: int
    chunk_t: int
    on_chunk: ChunkObserver | None

    def new_cache(self, noise: torch.Tensor) -> CausalCache: ...
    def __call__(
        self,
        state: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        cache: CausalCache,
        block: int,
        append: bool = False,
    ) -> torch.Tensor | None: ...


def chunk_spans(frames: int, first_chunk_t: int, chunk_t: int) -> list[tuple[int, int]]:
    if any(type(x) is not int or x <= 0 for x in (frames, first_chunk_t, chunk_t)):
        raise ValueError("frames, first_chunk_t and chunk_t must be positive integers")
    if frames < first_chunk_t or (frames - first_chunk_t) % chunk_t:
        raise ValueError("Latent frames must equal first_chunk_t + n * chunk_t")
    return [(0, first_chunk_t)] + [(i, i + chunk_t) for i in range(first_chunk_t, frames, chunk_t)]


def causal_schedule(
    steps: int, options: Mapping[str, object], device: str | torch.device | None = None
) -> torch.Tensor:
    if set(options) != {"sigma_max", "mid_t"}:
        raise ValueError("Causal-rCM sampling.options requires sigma_max and mid_t")
    maximum, middle = options["sigma_max"], options["mid_t"]
    if type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("sigma_max must be positive and finite")
    if (
        type(steps) is not int
        or steps < 1
        or not isinstance(middle, (tuple, list))
        or len(middle) != steps - 1
    ):
        raise ValueError("mid_t must contain exactly steps - 1 explicit RF times")
    times = [maximum / (maximum + 1), *middle, 0.0]
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in times) or any(
        a <= b for a, b in zip(times, times[1:])
    ):
        raise ValueError("Causal-rCM RF times must strictly decrease to zero")
    return torch.tensor(times, dtype=torch.float64, device=device)


class CausalWanPolicy:
    def __init__(
        self,
        adapter: WanT2VAdapter,
        embeds: torch.Tensor,
        *,
        on_chunk: ChunkObserver | None = None,
    ) -> None:
        self.adapter, self.embeds, self.on_chunk = adapter, embeds, on_chunk
        transformer = adapter.transformer
        self.model = transformer.base_model.model if hasattr(transformer, "base_model") else transformer
        self.first_chunk_t, self.chunk_t = adapter.causal_chunks
        self._text_cache: RolloutTextCache | None = None
        self._cache_only_append = False

    def _for_rollout(self) -> CausalWanPolicy:
        # This private policy copy belongs to one synchronous causal_rollout.
        # Rows, conditioning, model and adapters are fixed until it returns.
        policy = CausalWanPolicy(self.adapter, self.embeds, on_chunk=self.on_chunk)
        if optimizations_enabled():
            projections = [policy.model.condition_embedder.text_embedder]
            for block in policy.model.blocks:
                projections.extend((block.attn2.to_k, block.attn2.to_v))
            # Training LoRA dropout would consume RNG on every projection.
            stochastic = any(
                isinstance(m, torch.nn.Dropout) and m.training and m.p > 0
                for root in projections
                for m in root.modules()
            )
            if not stochastic:
                policy._text_cache = wan_causal_transformer.RolloutTextCache(
                    len(policy.model.blocks)
                )
        # Check RNG-sensitive modules once per rollout, never per clean append.
        policy._cache_only_append = (
            optimizations_enabled()
            and getattr(policy.model, "_causal_compiled_blocks", False)
            and getattr(policy.model, "_causal_fa3", False)
            and not any(
                isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.training and m.p > 0
                for m in policy.model.modules()
            )
        )
        return policy

    def new_cache(self, noise: torch.Tensor) -> CausalCache:
        return self.model.new_cache(noise)

    def __call__(
        self,
        state: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        cache: CausalCache,
        block: int,
        append: bool = False,
    ) -> torch.Tensor | None:
        return self._forward(state, sigma, rows, cache=cache, block=block, append=append)

    def append_context(
        self,
        state: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        cache: CausalCache,
        block: int,
    ) -> torch.Tensor | None:
        # Only this private sampling entry may discard the output.
        return self._forward(
            state, sigma, rows, cache=cache, block=block, append=True, cache_only=self._cache_only_append
        )

    def _forward(
        self,
        state: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        cache: CausalCache,
        block: int,
        append: bool = False,
        cache_only: bool = False,
    ) -> torch.Tensor | None:
        offset = 0 if block == 0 else self.first_chunk_t + (block - 1) * self.chunk_t
        text_cache = self._text_cache if not torch.is_grad_enabled() else None
        if text_cache is None or text_cache.encoder_hidden_states is None:
            context = self.embeds[rows.to(self.embeds.device)].to(state.device, torch.bfloat16)
            if text_cache is not None:
                text_cache.encoder_hidden_states = context
        else:
            context = text_cache.encoder_hidden_states
        with torch.autocast(state.device.type, dtype=torch.bfloat16):
            result = self.adapter.transformer(
                hidden_states=state.to(torch.bfloat16),
                timestep=(sigma * self.adapter.config.timestep_scale).to(torch.bfloat16),
                encoder_hidden_states=context,
                text_cache=text_cache,
                cache=cache,
                frame_offset=offset,
                append=append,
                return_dict=False,
                **({"_cache_only": True} if cache_only else {}),
            )
            return None if cache_only else result[0].float()


def _predict_clean(
    predict: CausalPolicy,
    state: torch.Tensor,
    time: torch.Tensor,
    rows: torch.Tensor,
    cache: CausalCache,
    block: int,
) -> torch.Tensor:
    output = predict(state, time.expand(len(rows)), rows, cache=cache, block=block)
    assert output is not None
    return state - batch_scale(time, state) * output.to(state.dtype)


@torch.no_grad()
def _append_clean(
    predict: CausalPolicy,
    clean: torch.Tensor,
    rows: torch.Tensor,
    cache: CausalCache,
    block: int,
    *,
    cache_only: bool = True,
) -> None:
    zero = clean.new_zeros(len(rows))
    if cache_only and isinstance(predict, CausalWanPolicy):
        predict.append_context(clean.detach(), zero, rows, cache=cache, block=block)
    else:
        predict(clean.detach(), zero, rows, cache=cache, block=block, append=True)


def load_generator(checkpoint: str | Path) -> CausalWanTransformer3DModel:
    require_native_version()
    model, info = CausalWanTransformer3DModel.from_pretrained(
        checkpoint, torch_dtype=torch.float32, local_files_only=True, output_loading_info=True
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Invalid converted causal Wan checkpoint: {info}")
    return model
