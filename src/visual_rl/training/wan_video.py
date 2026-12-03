"""Four-step CFG-distilled Wan sampling and GRPO contracts (distinct from Hunyuan in RNG, terminal sampling, and FP32 outputs)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from visual_rl.algorithms.policy import clipped_grpo_loss
from visual_rl.config import Experiment
from visual_rl.models.wan_conditioning import scoped_seed
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.sampling import Transition, flow_transition
from visual_rl.training import video_nft
from visual_rl.training.objectives import _indices, disjoint_windows, group_advantages
from visual_rl.training.rollout import Rollout, VelocityPredictor, collect_rollout
from visual_rl.training.video_grpo import FastObjective, fast_transition, global_std_advantages

ALGORITHMS = ("diffusionart", "diffusionnft", "flow_grpo_fast", "dancegrpo", "refl")


def inputs(
    *,
    algorithm: str,
    seed: int,
    rank: int,
    attempt: int,
    k: int,
    latent_shape: Sequence[int],
    prompts_per_rank: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Generate scoped FP32 Wan noise and timestep plans per prompt group without shifting earlier groups when adding local prompts."""
    if algorithm not in ALGORITHMS:
        raise ValueError("unsupported distilled Wan algorithm")
    if (any(type(v) is not int or v < 0 for v in (seed, rank, attempt))
            or type(k) is not int or (k != 1 if algorithm == "refl" else k < 2) or type(prompts_per_rank) is not int
            or prompts_per_rank < 1 or not latent_shape
            or any(type(v) is not int or v < 1 for v in latent_shape)):
        raise ValueError("invalid distilled Wan rollout dimensions or seed")
    noises, innovations = [], []
    selected_count = 4 if algorithm == "diffusionnft" else 3
    if algorithm == "flow_grpo_fast":
        rng = torch.Generator().manual_seed(scoped_seed(seed, 0, attempt, "steps"))
        selected = torch.randperm(3, generator=rng)[:1]
    elif algorithm == "refl":
        selected = torch.full((prompts_per_rank, 1), 3, dtype=torch.long)
    else:
        selected = torch.arange(selected_count).repeat(prompts_per_rank * k, 1)
    for group in range(prompts_per_rank):
        rng = torch.Generator().manual_seed(scoped_seed(
            seed, rank, attempt, "noise" if group == 0 else f"noise:{group}"))
        noise = torch.randn((1 if algorithm == "dancegrpo" else k, *latent_shape), generator=rng, dtype=torch.float32)
        if algorithm == "dancegrpo":
            noise = noise.repeat(k, *([1] * len(latent_shape)))
        noises.append(noise)
        if algorithm in ("dancegrpo", "flow_grpo_fast"):
            innovations.append(torch.randn(
                (k, 3 if algorithm == "dancegrpo" else 1, *latent_shape), generator=rng, dtype=torch.float32))
    return torch.cat(noises), selected, torch.cat(innovations) if innovations else None


def dance_transition(
    state: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor | float,
    sigma_next: torch.Tensor | float,
    *,
    kind: str = "sde",
    noise_level: float = 0.25,
    innovation: torch.Tensor | None = None,
    observed: torch.Tensor | None = None,
    **unused: object,
) -> Transition:
    """Compute Wan Dance transition and log-prob (ODE at terminal step) while preserving FP32 velocity rounding."""
    if kind == "ode":
        return flow_transition(state, velocity.float(), sigma, sigma_next, kind="ode")
    if (kind != "sde" or (innovation is None) == (observed is None)
            or state.ndim < 2 or velocity.shape != state.shape
            or isinstance(noise_level, bool) or not math.isfinite(noise_level) or noise_level <= 0):
        raise ValueError("Dance requires valid states and one innovation or observed transition")
    batch = len(state)
    times = torch.as_tensor(sigma, dtype=torch.float32).detach().cpu().reshape(-1).expand(batch)
    following = torch.as_tensor(sigma_next, dtype=torch.float32).detach().cpu().reshape(-1).expand(batch)
    if not ((times <= 1) & (times > following) & (following > 0)).all():
        raise ValueError("Dance likelihood is defined only at nonterminal intervals")
    target = innovation if innovation is not None else observed
    if target.shape != state.shape or not all(torch.isfinite(v).all() for v in (state, velocity, target)):
        raise ValueError("nonfinite or mismatched Dance transition")
    samples, means, probabilities, stds = [], [], [], []
    for row in range(batch):
        t, dt = times[row], following[row] - times[row]
        z, v = state[row:row + 1].float(), velocity[row:row + 1].float()
        endpoint = z - t * v
        score = -(z - endpoint * (1 - t)) / t**2
        mean = z + dt * v + (-.5 * noise_level**2 * score) * dt
        std = noise_level * math.sqrt(-dt)
        sample = (mean + innovation[row:row + 1].to(mean) * std if innovation is not None
                  else observed[row:row + 1].detach().to(mean))
        logp = (-(sample.detach() - mean)**2 / (2 * std**2) - math.log(std)
                - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))).to(mean.device))
        samples.append(sample)
        means.append(mean)
        probabilities.append(logp.flatten(1).mean(1))
        stds.append(std)
    return Transition(torch.cat(samples), torch.cat(means),
                      state.new_tensor(stds, dtype=torch.float32), torch.cat(probabilities))


@torch.no_grad()
def collect(
    algorithm: str,
    predict: VelocityPredictor,
    plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    sigmas: torch.Tensor,
    *,
    microbatch: int,
    device: torch.device,
) -> Rollout | video_nft.VideoNFTCache:
    if algorithm not in ALGORITHMS:
        raise ValueError("unsupported distilled Wan algorithm")
    expected = torch.linspace(1, 0, 5, dtype=torch.float32)
    expected = 5 * expected / (1 + 4 * expected)
    if not torch.equal(sigmas.detach().float().cpu(), expected):
        raise ValueError("distilled Wan requires four steps with shift five")
    noise, selected, innovations = plan
    if noise.dtype != torch.float32:
        raise ValueError("distilled Wan initial noise must be FP32")

    def field(state: torch.Tensor, times: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        return predict(state, times, rows).float()

    if algorithm == "diffusionnft":
        return video_nft.collect(field, plan, sigmas, microbatch=microbatch, device=device)
    selection = selected.tolist() if selected.ndim == 1 else selected[0].tolist()
    stochastic = tuple(selection) if algorithm == "flow_grpo_fast" else (0, 1, 2) if algorithm == "dancegrpo" else ()
    return collect_rollout(field, noise.to(device), sigmas, selected=selection,
        row_selected=selected if selected.ndim == 2 else None,
        stochastic=stochastic,
        innovations={step: innovations[:, slot] for slot, step in enumerate(stochastic)},
        microbatch=microbatch, noise_level=.25 if algorithm == "dancegrpo" else .8,
        transition_kind="wan_dance" if algorithm == "dancegrpo" else "sde",
        transition_fn=_dance_dispatch if algorithm == "dancegrpo" else fast_transition)


def _dance_dispatch(*args: object, kind: str, **kwargs: object) -> Transition:
    return dance_transition(*args, kind="sde" if kind == "wan_dance" else kind, **kwargs)


@dataclass
class DanceObjective:
    cache: Rollout
    predict: VelocityPredictor
    advantages: torch.Tensor
    device: torch.device
    options: dict[str, object] = field(default_factory=dict)

    def __call__(self, items: Sequence[tuple[int, int]]) -> torch.Tensor:
        rows, slots, steps = _indices(items, self.cache)
        states = self.cache.states[rows, slots].to(self.device)
        times = self.cache.sigmas[steps].to(self.device)
        velocity = self.predict(states, times, rows.to(self.device)).float()
        result = dance_transition(states, velocity, times, self.cache.sigmas[steps + 1],
            noise_level=self.cache.noise_level, observed=self.cache.next_states[rows, slots].to(self.device))
        return clipped_grpo_loss(result.log_prob, self.cache.old_log_probs[rows, slots].to(self.device),
            self.advantages[rows].to(self.device), **self.options)["per_item_loss"]


def prepare_grpo(
    c: Experiment,
    cache: Rollout,
    predict: VelocityPredictor,
    scores: ScoreResult,
    global_scores: ScoreResult,
    device: torch.device,
) -> tuple[FastObjective | DanceObjective, tuple[tuple[tuple[int, int], ...], ...]]:
    k = c.sampling.samples_per_prompt
    if c.algorithm.name == "flow_grpo_fast":
        advantages = global_std_advantages(scores, global_scores, k, c.algorithm.options["advantage_epsilon"])
        objective = FastObjective(cache, predict, advantages, device, c.algorithm.options["loss"])
    elif c.algorithm.name == "dancegrpo":
        # Wan's accepted recipe scalarizes VQ/MQ before sample-std normalization.
        # Hunyuan instead clips each component independently before weighting.
        advantages = group_advantages(scores.weighted.cpu(), torch.arange(len(cache.endpoints)) // k,
            mode="group_sample_std", eps=c.algorithm.options["advantage_epsilon"])
        objective = DanceObjective(cache, predict, advantages, device, c.algorithm.options["loss"])
    else:
        raise ValueError("prepare_grpo requires a video GRPO algorithm")
    return objective, disjoint_windows(len(cache.endpoints), len(cache.selected))
