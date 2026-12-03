"""Public video DiffusionNFT using old-policy Euler endpoints, fresh re-noising, one update, and no separate evaluation EMA."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.distributed._composable.fsdp import FSDPModule

from visual_rl.algorithms.nft import nft_loss, old_policy_decay
from visual_rl.config import ConfigError, Experiment
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.fsdp_shadow import FSDPPolicyShadow
from visual_rl.training.objectives import NFTObjective
from visual_rl.training.rollout import VelocityPredictor, endpoint_renoising
from visual_rl.training.state import PolicyShadow
from visual_rl.training.trajectory import run_trajectory
from visual_rl.training.video_grpo import global_std_advantages


def validate_options(c: Experiment) -> None:
    options = c.algorithm.options
    if set(options) != {"loss", "old_policy", "advantage_epsilon"}:
        raise ConfigError("video NFT needs loss, old_policy and advantage_epsilon; no evaluation EMA")
    old = options["old_policy"]
    if not isinstance(old, dict) or set(old) != {"mode", "rate", "maximum"}:
        raise ConfigError("video NFT old_policy needs mode, rate and maximum")
    if old["mode"] not in ("no-ema", "slow-ema"):
        raise ConfigError("video NFT old_policy.mode must be no-ema or slow-ema")
    for value, positive in ((old["rate"], False), (old["maximum"], False),
                            (options["advantage_epsilon"], True)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 or (positive and value == 0)):
            raise ConfigError("invalid video NFT EMA or advantage scale")
    if old["maximum"] >= 1:
        raise ConfigError("old-policy maximum decay must be below one")
    loss = options["loss"]
    if not isinstance(loss, dict) or set(loss) - {"nft_beta", "adv_clip_max", "adv_mode", "eps"}:
        raise ConfigError("unsupported video NFT loss options")
    try:
        dummy = torch.ones(2, 1)
        nft_loss(dummy, dummy, dummy, dummy, torch.ones(2), torch.zeros(2), **loss)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"invalid video NFT loss: {error}") from error


class VideoNFTState:
    def __init__(self, model: torch.nn.Module, options: dict[str, object]) -> None:
        self.old: FSDPPolicyShadow | PolicyShadow
        if isinstance(model, FSDPModule):
            self.old = FSDPPolicyShadow(model)
        else:
            self.old = PolicyShadow(model, trainable_only=True)
        self.options = options

    def stateful(self) -> dict[str, FSDPPolicyShadow | PolicyShadow]:
        return {"nft_old_policy": self.old}

    @contextmanager
    def use_old(self, session: DistributedSession | None = None) -> Iterator[None]:
        context = self.old.use()
        if session is None:
            with context:
                yield
            return
        session.local("old-policy swap", context.__enter__)
        try:
            yield
        except BaseException as error:
            # A failed model collective is terminal; never enter a new vote
            # while a peer may still be in its forward. Restore locally only.
            context.__exit__(type(error), error, error.__traceback__)
            raise
        else:
            session.local("current-policy restore", lambda: context.__exit__(None, None, None))

    def after_update(self, successful_updates: int) -> dict[str, float]:
        if type(successful_updates) is not int or successful_updates < 1:
            raise ValueError("video NFT needs a positive completed-update count")
        old = self.options["old_policy"]
        decay = old_policy_decay(successful_updates - 1, old["mode"], old["rate"], old["maximum"])
        self.old.update(decay)
        return {"nft/old_policy_decay": decay, "nft/evaluation_ema_decay": 0.0}


@dataclass(frozen=True)
class VideoNFTCache:
    endpoints: torch.Tensor
    sigmas: torch.Tensor
    selected: torch.Tensor


@torch.no_grad()
def collect(
    predict: VelocityPredictor,
    plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    sigmas: torch.Tensor,
    *,
    microbatch: int,
    device: torch.device,
) -> VideoNFTCache:
    """Keep the initial noise dtype, then integrate in FP32; no trajectory cache."""
    noise, selected, _ = plan

    def advance(
        step: int,
        start: int,
        end: int,
        state: torch.Tensor,
        velocity: torch.Tensor,
        times: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        state = state.float() + (sigmas[step + 1] - sigmas[step]).to(device) * velocity.float()
        if not torch.isfinite(state).all():
            raise ValueError("nonfinite video NFT rollout")
        return state, None

    endpoints = run_trajectory(predict, noise, sigmas, microbatch=microbatch, device=device,
                               advance=advance, finalize=lambda start, end, state, _: state)
    return VideoNFTCache(endpoints, sigmas.detach().float().cpu().clone(), selected.detach().cpu().clone())


def noise_seed(
    seed: int, attempt: int, rank: int, sample_index: int, timestep: int
) -> int:
    values = (seed, attempt, rank, sample_index, timestep)
    digest = hashlib.sha256(":".join(str(value) for value in values).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


@torch.no_grad()
def prepare_objective(
    c: Experiment,
    cache: VideoNFTCache,
    predict: VelocityPredictor,
    scores: ScoreResult,
    global_scores: ScoreResult,
    device: torch.device,
    *,
    attempt: int,
    rank: int = 0,
) -> NFTObjective:
    """Local CPU preparation only; old-policy forwards are a separate phase."""
    count, slots = cache.selected.shape
    rows = torch.arange(count).repeat_interleave(slots)
    indices = cache.selected.flatten()
    times = cache.sigmas[indices]
    x0 = cache.endpoints[rows].float()
    states = torch.empty_like(x0)
    for item, (row, index) in enumerate(zip(rows.tolist(), indices.tolist())):
        generator = torch.Generator(device="cpu").manual_seed(
            noise_seed(c.seed, attempt, rank, rank * count + row, index))
        noise = torch.randn((1, *x0.shape[1:]), generator=generator, dtype=torch.float32)
        states[item:item + 1] = endpoint_renoising(x0[item:item + 1], times[item:item + 1], noise)
    advantages = global_std_advantages(scores, global_scores, c.sampling.samples_per_prompt,
                                       c.algorithm.options["advantage_epsilon"])
    return NFTObjective(x0, states, times, torch.empty_like(x0), rows,
        advantages[rows], predict, device, options=c.algorithm.options["loss"])


@torch.no_grad()
def predict_old(objective: NFTObjective, microbatch: int) -> None:
    """Caller activates the frozen old policy for these collective forwards."""
    for start in range(0, len(objective.states), microbatch):
        end = min(start + microbatch, len(objective.states))
        value = objective.predict(objective.states[start:end].to(objective.device),
                                  objective.sigmas[start:end].to(objective.device),
                                  objective.row_indices[start:end].to(objective.device))
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite video NFT old prediction")
        objective.old_predictions[start:end].copy_(value.float().cpu())
