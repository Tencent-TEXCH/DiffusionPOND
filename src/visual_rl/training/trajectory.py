"""Shared microbatch-invariant trajectory executor delegating per-step transitions and endpoint finalization to caller callbacks."""

from __future__ import annotations

from typing import Protocol

import torch


class TrajectoryPredictor(Protocol):
    """Conditioned velocity field evaluated over a trajectory chunk."""

    def __call__(
        self, state: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor: ...


class StepAdvance(Protocol):
    """Per-step transition callback returning (next_state, scratch_payload)."""

    def __call__(
        self,
        index: int,
        start: int,
        end: int,
        state: torch.Tensor,
        velocity: torch.Tensor,
        times: torch.Tensor,
    ) -> tuple[torch.Tensor, object]: ...


class ChunkFinalize(Protocol):
    """Final callback extracting endpoint rows from the terminal step state."""

    def __call__(
        self, start: int, end: int, state: torch.Tensor, payload: object
    ) -> torch.Tensor: ...


@torch.no_grad()
def run_trajectory(
    predict: TrajectoryPredictor,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    microbatch: int,
    advance: StepAdvance,
    finalize: ChunkFinalize,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Walk sigmas in microbatch chunks calling advance and finalize with absolute row bounds, returning CPU FP32 endpoints."""
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError("microbatch must be a positive integer")
    if len(noise) < 1:
        raise ValueError("trajectory batch must be nonempty")
    device = noise.device if device is None else device
    steps = len(sigmas) - 1
    endpoints = torch.empty_like(noise, device="cpu", dtype=torch.float32)
    for start in range(0, len(noise), microbatch):
        end = min(start + microbatch, len(noise))
        rows = torch.arange(start, end, device=device)
        state = noise[start:end].detach().clone().to(device)
        payload = None
        for index in range(steps):
            times = sigmas[index].to(device=device).expand(end - start)
            velocity = predict(state, times, rows)
            state, payload = advance(index, start, end, state, velocity, times)
        endpoints[start:end].copy_(finalize(start, end, state, payload).cpu())
    return endpoints
