"""Model-independent POND rollout and gradient-norm helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

import torch
from diffusers.utils import torch_utils

from visual_rl.models.replay import ReplayTrace, batch_scale, renoise_input

GeneratorSpec = torch.Generator | list[torch.Generator] | None
RolloutHistory = list[torch.Tensor] | ReplayTrace | None


class VelocityPolicy(Protocol):
    """Conditioned velocity predictor over a batch of latent states."""

    def __call__(
        self, state: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor: ...


def euler_rollout(
    predict: VelocityPolicy,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    rows: torch.Tensor,
    *,
    steps: int,
    grad: bool = False,
    history: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run deterministic Euler rollout returning the clean prediction after steps calls (only the last call carries gradients)."""
    state = noise.float()
    clean = state
    for index in range(steps):
        sigma = sigmas[index]
        with torch.enable_grad() if grad and index == steps - 1 else torch.no_grad():
            velocity = predict(state, sigma.expand(len(state)), rows).float()
            clean = state - sigma * velocity
        if history is not None:
            history.append(clean.detach())
        state = (state + (sigmas[index + 1] - sigma) * velocity).detach()
    return clean


def renoise_rollout(
    predict: VelocityPolicy,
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
    """Run re-noising rollout (clean prediction then fresh FP32-drawn RF noise) where only the final call carries gradients."""
    use_list_generator = isinstance(generator, list)
    state = noise.to(dtype) * sigmas[0].to(dtype)
    clean: torch.Tensor | None = None
    for index in range(steps):
        if isinstance(history, ReplayTrace):
            history.source = history.capture(history.source, state, clean, index, steps)
        sigma = sigmas[index].to(dtype)
        with torch.enable_grad() if grad and index == steps - 1 else torch.no_grad():
            velocity = predict(state, sigma.expand(len(state)), rows).to(dtype)
            clean = state - sigma * velocity
        if isinstance(history, list):
            history.append(clean.detach())
        if index < steps - 1:
            if use_list_generator:
                fresh = torch_utils.randn_tensor(
                    state.shape, device=state.device, dtype=torch.float32, generator=generator
                ).to(dtype)
            else:
                fresh = torch.randn(
                    state.shape, device=state.device, dtype=torch.float32, generator=generator
                ).to(dtype)
            following = sigmas[index + 1].to(dtype)
            state = (1 - following) * clean.detach() + following * fresh
    assert clean is not None
    return clean


def clip_grad_norm(
    parameters: Iterable[torch.nn.Parameter], max_norm: float, *, sharded: bool
) -> torch.Tensor:
    """Clip in place and return the global norm; sharded (DTensor) norms are reduced."""
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_norm, error_if_nonfinite=True, foreach=False if sharded else None
    )
    return norm.full_tensor() if sharded else norm


def replay_last_step(
    predict: VelocityPolicy,
    clean: torch.Tensor,
    sigma: torch.Tensor,
    rows: torch.Tensor,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Re-noise cached clean latents at a shared or per-sample time for one gradient forward."""
    clean = clean.detach()
    state = renoise_input(clean, sigma, generator)
    return predict_replay_clean(predict, state, sigma, rows)


def predict_replay_clean(
    predict: VelocityPolicy,
    state: torch.Tensor,
    sigma: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    time = sigma.to(state).expand(len(state))
    return state - batch_scale(time, state) * predict(state, time, rows).to(state.dtype)
