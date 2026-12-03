"""Final-step video ReFL (K=1) propagating exact staged VAE/reward endpoint cotangents into the reconstructed policy graph."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from visual_rl.config import ConfigError, Experiment
from visual_rl.training import refl_vjp
from visual_rl.training.pond.updates import renoise_rollout
from visual_rl.training.rollout import Rollout, VelocityPredictor


def validate_options(c: Experiment) -> None:
    if set(c.algorithm.options) != {"reward_loss_scale"}:
        raise ConfigError("ReFL requires only explicit reward_loss_scale")
    scale = c.algorithm.options["reward_loss_scale"]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ConfigError("ReFL reward_loss_scale must be positive and finite")
    weights = tuple(c.reward.weights.values())
    if (c.reward.normalization != "fixed" or any(w < 0 or not math.isfinite(w) for w in weights)
            or not math.isfinite(sum(weights)) or sum(weights) <= 0):
        raise ConfigError("video ReFL needs nonnegative fixed-normalized reward weights with positive sum")
    if c.sampling.samples_per_prompt != 1:
        raise ConfigError("ReFL requires K=1")
    if (c.sampling.options.get("train_timestep_pool") != [c.sampling.steps - 1]
            or c.sampling.options.get("train_timestep_count") != 1):
        raise ConfigError("this ReFL recipe differentiates only the final denoising step")


@dataclass(frozen=True)
class EndpointCache:
    endpoints: torch.Tensor
    states: torch.Tensor
    sigmas: torch.Tensor
    selected: tuple[int, ...]


@torch.no_grad()
def collect_renoise(
    predict: VelocityPredictor,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    seeds: Sequence[int],
    microbatch: int,
    device: torch.device,
) -> EndpointCache:
    """Collect re-noised endpoints and cache the final noisy input for the VJP."""
    endpoints, states = [], []
    sigmas = sigmas.to(device=device, dtype=torch.float32)
    for start in range(0, len(noise), microbatch):
        end = min(start + microbatch, len(noise))
        rows = torch.arange(start, end, device=device)
        generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds[start:end]]
        last_state: torch.Tensor | None = None

        def record(
            state: torch.Tensor, times: torch.Tensor, indices: torch.Tensor
        ) -> torch.Tensor:
            nonlocal last_state
            last_state = state.detach()
            return predict(state, times, indices)

        endpoint = renoise_rollout(record, noise[start:end].to(device), sigmas, rows,
                                   steps=len(sigmas) - 1, generator=generators, grad=False)
        endpoints.append(endpoint.detach().cpu())
        assert last_state is not None
        states.append(last_state.cpu().unsqueeze(1))
    return EndpointCache(torch.cat(endpoints), torch.cat(states), sigmas.cpu(), (len(sigmas) - 2,))


@dataclass
class ReFLObjective:
    cache: EndpointCache | Rollout
    predict: VelocityPredictor
    latent_gradients: torch.Tensor
    losses: torch.Tensor
    device: torch.device

    def __call__(self, items: Sequence[int]) -> torch.Tensor:
        rows = torch.tensor(items, dtype=torch.int64)
        states = self.cache.states[rows, 0].detach().to(self.device)
        sigma = self.cache.sigmas[self.cache.selected[0]].to(self.device).expand(len(rows))
        field = self.predict(states, sigma, rows.to(self.device))
        shape = (-1,) + (1,) * (states.ndim - 1)
        endpoint = states.float() - sigma.reshape(shape) * field.float()
        if not torch.allclose(endpoint.detach(), self.cache.endpoints[rows].to(self.device), atol=2e-3, rtol=2e-3):
            difference = endpoint.detach() - self.cache.endpoints[rows].to(self.device)
            raise RuntimeError("ReFL endpoint changed before its policy VJP "
                               f"(max_abs={difference.abs().max().item():.6g})")
        cotangent = self.latent_gradients[rows].detach().to(self.device)
        product = (endpoint * cotangent).flatten(1).sum(1)
        # Preserve original loss values while applying the unnormalized VJP.
        return self.losses[rows].to(self.device) + (product - product.detach())


class ReFLAdapter(Protocol):
    """Minimal video adapter contract consumed by ReFL latent VJP."""

    transformer: torch.nn.Module
    vae: torch.nn.Module


class ReFLComponents(Protocol):
    """Loaded video components consumed by ReFL objective preparation."""

    adapter: ReFLAdapter
    scorer: torch.nn.Module


def prepare_objective(
    c: Experiment,
    parts: ReFLComponents,
    cache: EndpointCache | Rollout,
    predict: VelocityPredictor,
    prompts: Sequence[str],
    device: torch.device,
) -> tuple[ReFLObjective, tuple[tuple[int, ...], ...], dict[str, float]]:
    parts.adapter.transformer.eval()
    wan = c.model.name in ("wan_i2v_distilled", "wan_t2v")
    decode_fn = getattr(parts, "refl_decode", None)
    if wan and decode_fn is None:
        raise ValueError("Wan ReFL requires its differentiable causal-cache decoder")
    gradient, losses, metrics = refl_vjp.staged_latent_vjp(cache.endpoints, parts.adapter, parts.scorer, prompts,
        device=device, fps=c.sampling.fps, precision=c.training.precision,
        reward_loss_scale=c.algorithm.options["reward_loss_scale"] / sum(c.reward.weights.values()), decode_fn=decode_fn,
        vae_precision="fp32" if wan else c.training.precision)
    objective = ReFLObjective(cache, predict, gradient, losses, device)
    return objective, (tuple(range(len(cache.endpoints))),), metrics
