"""Chunkwise causal Wan RF sampler and autoregressive replay."""

from __future__ import annotations

import torch
from diffusers.utils import torch_utils

from visual_rl.models.replay import ReplayTrace, batch_scale, renoise_input
from visual_rl.models.wan_causal_policy import (
    CausalPolicy as CausalPolicy,
    CausalWanPolicy as CausalWanPolicy,
    _append_clean as _append_clean,
    _predict_clean as _predict_clean,
    causal_schedule as causal_schedule,
    chunk_spans as chunk_spans,
    load_generator as load_generator,
)
from visual_rl.models.wan_causal_transformer import CausalCache
from visual_rl.models.wan_optimizations import optimizations_enabled
from visual_rl.training.pond.rollout import GeneratorSpec, RolloutHistory


def causal_rollout(
    predict: CausalPolicy,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    rows: torch.Tensor,
    *,
    steps: int,
    generator: GeneratorSpec,
    grad: bool = False,
    history: RolloutHistory = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Run clean-context causal chunk rollout drawing full-video noise per step (matching rCM RNG order); cached KV carries no grads."""
    if steps != len(sigmas) - 1:
        raise ValueError("Causal-rCM requires the complete configured schedule")
    spans = chunk_spans(noise.shape[2], predict.first_chunk_t, predict.chunk_t)
    if isinstance(predict, CausalWanPolicy):
        predict = predict._for_rollout()
    cache = predict.new_cache(noise)
    if optimizations_enabled() and not grad and len(noise) > 1:
        # Batch forwarding must retain the former batch-one video-major RNG
        # mapping, including each video's unused final draw. Keep the original
        # draw shape as CUDA normal generation also depends on that shape.
        if isinstance(generator, list) and len(generator) == 1:
            generator = generator[0]
        if isinstance(generator, list) and len(generator) != len(noise):
            raise ValueError(f"Expected {len(noise)} generators, got {len(generator)}")
        per_video = [
            [
                torch_utils.randn_tensor(
                    noise[i : i + 1].shape,
                    generator=generator[i] if isinstance(generator, list) else generator,
                    device=noise.device,
                    dtype=torch.float32,
                )
                for _ in range(steps)
            ]
            for i in range(len(noise))
        ]
        noises = [torch.cat([draws[index] for draws in per_video], dim=0) for index in range(steps)]
        del per_video
    else:
        noises = [
            torch_utils.randn_tensor(
                noise.shape, generator=generator, device=noise.device, dtype=torch.float32
            )
            for _ in range(steps)
        ]
    trace = history if isinstance(history, ReplayTrace) else None
    replay_inputs: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    histories: list[list[torch.Tensor]] = [[] for _ in range(steps)]
    for block, (start, end) in enumerate(spans):
        state = noise[:, :, start:end].to(dtype) * sigmas[0].to(dtype)
        selected: torch.Tensor | None = None
        clean: torch.Tensor | None = None
        for index in range(steps):
            t, following = sigmas[index].to(dtype), sigmas[index + 1].to(dtype)
            if trace is not None:
                selected = trace.capture(selected, state, clean, index, steps)
            with torch.enable_grad() if grad and index == steps - 1 else torch.no_grad():
                clean = _predict_clean(predict, state, t, rows, cache, block)
            if isinstance(history, list):
                histories[index].append(clean.detach())
            state = (1 - following) * clean + (following * noises[index][:, :, start:end]).to(dtype)
        if trace is not None:
            assert selected is not None
            replay_inputs.append(selected)
        outputs.append(state)
        if not grad and predict.on_chunk is not None:
            predict.on_chunk(state.detach(), start)
        if block + 1 < len(spans):
            _append_clean(predict, state, rows, cache, block, cache_only=not grad)
    if trace is not None:
        source = torch.cat(replay_inputs, dim=2)
        if trace.fresh_noise or trace.indices is not None:
            # Keep Gaussian draws, not noisy states that embed the old chunk prefix.
            trace.source = torch.stack([source, noise, *noises[:-1]], dim=1).detach()
        else:
            trace.source = source
    elif isinstance(history, list):
        history.extend(torch.cat(chunks, dim=2) for chunks in histories)
    return torch.cat(outputs, dim=2)


def _replay_original_endpoint(
    predict: CausalPolicy,
    noisy: torch.Tensor,
    context: torch.Tensor,
    sigma: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Replay the rollout endpoint prefix (last + exact, or a pre-v3 run)."""
    spans = chunk_spans(noisy.shape[2], predict.first_chunk_t, predict.chunk_t)
    cache = predict.new_cache(noisy)
    time = sigma.to(device=noisy.device, dtype=noisy.dtype)
    # Exact replay already owns the original clean context. Build it once before
    # gradient forwards so all chunks can share immutable KV checkpoint inputs.
    for block, (start, end) in enumerate(spans[:-1]):
        _append_clean(predict, context[:, :, start:end], rows, cache, block, cache_only=False)
    if isinstance(predict, CausalWanPolicy):
        for kv in cache[0]:
            kv.freeze()
    outputs = [
        _predict_clean(predict, noisy[:, :, start:end], time, rows, cache, block)
        for block, (start, end) in enumerate(spans)
    ]
    return torch.cat(outputs, dim=2)


@torch.no_grad()
def _rebuild_chunk_input(
    predict: CausalPolicy,
    draws: torch.Tensor,
    fresh: torch.Tensor | None,
    sigmas: torch.Tensor,
    time: torch.Tensor,
    counts: torch.Tensor,
    max_count: int,
    rows: torch.Tensor,
    cache: CausalCache,
    block: int,
) -> torch.Tensor:
    """Walk to each row's exit using only this replay's committed chunks."""
    state = sigmas[0] * draws[:, 0]
    scale = batch_scale(time, state)
    selected = state if fresh is None else scale * fresh
    for index in range(max_count):
        clean = _predict_clean(predict, state, sigmas[index], rows, cache, block)
        following = sigmas[index + 1]
        state = (1 - following) * clean + following * draws[:, index + 1]
        candidate = state if fresh is None else (1 - scale) * clean + scale * fresh
        exited = (counts == index + 1).view(-1, 1, 1, 1, 1)
        selected = torch.where(exited, candidate, selected)
    return selected


def causal_replay(
    predict: CausalPolicy,
    cached: torch.Tensor,
    sigma: torch.Tensor,
    rows: torch.Tensor,
    *,
    generator: torch.Generator | None,
    fresh_noise: bool = False,
    sigmas: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
    original_prefix: bool = False,
) -> torch.Tensor:
    if cached.ndim != 6:
        raise ValueError("Expected a batched causal rollout trace")
    if isinstance(predict, CausalWanPolicy):
        predict = predict._for_rollout()
    if original_prefix or (not fresh_noise and indices is None and cached.shape[1] == 2):
        source, context = cached.detach().unbind(1)
        state = renoise_input(source, sigma, generator) if fresh_noise else source
        return _replay_original_endpoint(predict, state, context, sigma, rows)
    if sigmas is None or cached.shape[1] != len(sigmas):
        raise ValueError("Autoregressive replay needs the training schedule and its rollout noise draws")
    source, draws = cached[:, 0].detach(), cached[:, 1:].detach()
    sigmas = sigmas.to(source)
    time = sigma.to(source)
    depth = len(sigmas) - 1
    counts = torch.full_like(rows, depth - 1) if indices is None else indices
    # Sharded forward calls are collective. Preserve independent per-video exit draws
    # while making every rank execute the same number of no-grad calls.
    maximum = counts.max()
    if indices is not None and torch.distributed.is_initialized():
        torch.distributed.all_reduce(maximum, op=torch.distributed.ReduceOp.MAX)
    max_count = int(maximum)
    fresh = (
        torch.randn(
            source.shape, device=source.device, dtype=torch.float32, generator=generator
        ).to(source.dtype)
        if fresh_noise
        else None
    )
    spans = chunk_spans(source.shape[2], predict.first_chunk_t, predict.chunk_t)
    cache = predict.new_cache(source)
    outputs: list[torch.Tensor] = []
    for block, (start, end) in enumerate(spans):
        new_noise = None if fresh is None else fresh[:, :, start:end]
        if block == 0:
            state = source[:, :, start:end]
            if fresh_noise:
                assert new_noise is not None
                scale = batch_scale(time, state)
                state = (1 - scale) * state + scale * new_noise
        else:
            state = _rebuild_chunk_input(
                predict, draws[:, :, :, start:end], new_noise, sigmas, time, counts, max_count, rows, cache, block
            )
        clean = _predict_clean(predict, state, time, rows, cache, block)
        outputs.append(clean)
        if block + 1 < len(spans):
            _append_clean(predict, clean, rows, cache, block)
    return torch.cat(outputs, dim=2)
