"""Image DiffusionNFT lifecycle with independent old-policy and evaluation EMAs, fresh re-noising, and disjoint updates."""

from __future__ import annotations

import math
from collections.abc import Collection
from contextlib import AbstractContextManager, nullcontext

import torch

from visual_rl.algorithms.nft import nft_loss
from visual_rl.config import ConfigError, Experiment
from visual_rl.models.flux import unpack_latents
from visual_rl.training.flux_contracts import flux_schedule
from visual_rl.training.image_contracts import (
    prompt_advantages as nft_advantages,  # noqa: F401 -- public alias
    sd3_schedule as nft_schedule,
)
from visual_rl.training.objectives import NFTObjective
from visual_rl.training.rollout import VelocityPredictor, endpoint_renoising
from visual_rl.training.state import PolicyShadow


def _keys(value: object, names: Collection[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != set(names):
        raise ConfigError(f"{label} requires exactly {sorted(names)}")


def validate_nft(c: Experiment) -> None:
    a, s = c.algorithm.options, c.sampling.options
    is_flux = c.model.name == "flux"
    required = {"loss", "old_policy", "evaluation_ema"}
    if (not isinstance(a, dict)
            or set(a) - (required | {"updates_per_rollout", "multi_reward_advantage"})
            or required - set(a)):
        raise ConfigError("NFT options require loss, old_policy and evaluation_ema")
    updates = a.get("updates_per_rollout", 1)
    if type(updates) is not int or updates not in (1, 2):
        raise ConfigError("NFT updates_per_rollout must be 1 or 2")
    if c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt % updates:
        raise ConfigError("NFT disjoint windows require divisible rollout rows")
    if (c.training.max_updates % updates or c.runtime.checkpoint_every % updates
            or c.evaluation.every_updates % updates
            or any(step % updates for step in (*c.evaluation.at_updates, *c.runtime.checkpoint_at_updates))):
        raise ConfigError("NFT budget and artifacts must align to complete rollout boundaries")
    _keys(a["old_policy"], {"rate", "maximum", "delay"}, "NFT old_policy")
    _keys(a["evaluation_ema"], {"enabled", "decay"}, "NFT evaluation_ema")
    names = {"solver", "train_timestep_count", "timestep_selection"}
    _keys(s, names if is_flux else names | {"shift"}, "NFT sampling")
    if s["solver"] not in ("euler", "dpm2"):
        raise ConfigError("NFT solver must be euler or dpm2")
    if is_flux and s["solver"] != "euler":
        raise ConfigError("native FLUX NFT uses the historical Euler ODE sampler")
    if s["timestep_selection"] not in ("random_per_row", "prefix"):
        raise ConfigError("NFT timestep_selection must be random_per_row or prefix")
    if (
        type(s["train_timestep_count"]) is not int
        or not 1 <= s["train_timestep_count"] <= c.sampling.steps
    ):
        raise ConfigError("NFT train_timestep_count must be within the sampling schedule")
    if not is_flux and c.sampling.guidance_scale != 1:
        raise ConfigError("native SD3 NFT currently supports the no-CFG recipe only")
    old, ema = a["old_policy"], a["evaluation_ema"]
    if type(old["delay"]) is not int or old["delay"] < 0:
        raise ConfigError("NFT old-policy delay must be a nonnegative update count")
    for value, upper in ((old["rate"], None), (old["maximum"], 1), (ema["decay"], 1)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value < 0
            or (upper is not None and value >= upper)
        ):
            raise ConfigError("invalid NFT EMA schedule")
    if type(ema["enabled"]) is not bool:
        raise ConfigError("NFT evaluation_ema.enabled must be boolean")
    loss = a["loss"]
    allowed = {"nft_beta", "adv_clip_max", "adv_mode", "eps", "reference_mse_beta"}
    if not isinstance(loss, dict) or set(loss) - allowed:
        raise ConfigError("unsupported NFT loss options")
    ref_beta = loss.get("reference_mse_beta", 0.0)
    if ref_beta and (is_flux or c.model.options.get("finetune", {}).get("mode") != "lora"):
        raise ConfigError("NFT reference MSE currently requires SD3 LoRA")
    try:
        dummy = torch.ones(2, 1)
        nft_loss(dummy, dummy, dummy, dummy, torch.ones(2), torch.zeros(2),
                 reference_prediction=dummy if ref_beta else None, **loss)
        if is_flux:
            flux_schedule(c.sampling.steps, height=c.sampling.height, width=c.sampling.width,
                          spatial_factor=c.model.options["spatial_factor"],
                          scheduler=c.model.options["scheduler"])
        else:
            nft_schedule(c.sampling.steps, s["shift"])
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid NFT settings: {exc}") from exc


class NFTState:
    def __init__(self, model: torch.nn.Module, options: dict[str, object]) -> None:
        self.old = PolicyShadow(model, trainable_only=True)
        self.ema = (
            PolicyShadow(model, trainable_only=True)
            if options["evaluation_ema"]["enabled"]
            else None
        )
        self.options = options

    def stateful(self) -> dict[str, PolicyShadow]:
        result = {"nft_old_policy": self.old}
        if self.ema is not None:
            result["nft_eval_ema"] = self.ema
        return result

    def evaluation(self) -> AbstractContextManager[None]:
        return self.ema.use() if self.ema is not None else nullcontext()

    def after_update(
        self, successful_updates: int, *, refresh_old: bool = True
    ) -> dict[str, float | int]:
        if type(successful_updates) is not int or successful_updates < 1:
            raise ValueError("NFT refresh needs the one-based completed update count")
        if type(refresh_old) is not bool:
            raise ValueError("NFT old-policy refresh flag must be boolean")
        old = self.options["old_policy"]
        decay = min(max(successful_updates - old["delay"], 0) * old["rate"], old["maximum"])
        if refresh_old:
            self.old.update(decay)
        ema_decay = 0.0
        if self.ema is not None:
            ema_decay = min(
                (1 + successful_updates) / (10 + successful_updates),
                self.options["evaluation_ema"]["decay"],
            )
            self.ema.update(ema_decay)
        return {"nft/old_policy_decay": decay if refresh_old else 0.0,
                "nft/old_policy_refreshed": int(refresh_old),
                "nft/evaluation_ema_decay": ema_decay}


def nft_windows(c: Experiment, objective: NFTObjective) -> tuple[tuple[int, ...], ...]:
    """Partition shuffled endpoint rows, keeping every selected time of a row together."""
    updates = c.algorithm.options.get("updates_per_rollout", 1)
    width, remainder = divmod(len(objective.states), updates)
    if not width or remainder or width % c.sampling.options["train_timestep_count"]:
        raise ValueError("NFT disjoint windows must contain complete endpoint rows")
    return tuple(tuple(range(start, start + width))
                 for start in range(0, len(objective.states), width))


@torch.no_grad()
def prepare_nft_objective(
    c: Experiment,
    state: NFTState,
    predict: VelocityPredictor,
    endpoints: torch.Tensor,
    schedule: torch.Tensor,
    advantages: torch.Tensor,
    generator: torch.Generator,
    device: torch.device,
) -> NFTObjective:
    """Draw microbatch-invariant fresh re-noising states and freeze old-policy predictions before current-policy backward."""
    rows, count = len(endpoints), c.sampling.options["train_timestep_count"]
    order = torch.randperm(rows, generator=generator, device=device)
    slots = []
    for _ in range(rows):
        if c.sampling.options["timestep_selection"] == "random_per_row":
            slots.append(
                torch.randperm(len(schedule) - 1, generator=generator, device=device)[:count]
            )
        else:
            slots.append(torch.arange(count, device=device))
    row_indices = order.repeat_interleave(count).cpu()
    times = schedule[torch.stack(slots).flatten().cpu()]
    if c.model.name == "flux":
        times = (times * 1000.0) / 1000.0
    x0 = endpoints[row_indices].float().cpu()
    states = torch.empty_like(x0)
    old_predictions = torch.empty_like(x0)
    for i in range(len(x0)):
        if c.model.name == "flux":
            channels, height, width = x0.shape[1:]
            packed_noise = torch.randn((1, height * width // 4, channels * 4),
                                       generator=generator, device=device, dtype=torch.float32)
            noise = unpack_latents(packed_noise, height, width)
        else:
            noise = torch.randn(
                (1, *x0.shape[1:]), generator=generator, device=device, dtype=torch.float32
            )
        states[i : i + 1] = endpoint_renoising(
            x0[i : i + 1].to(device), times[i : i + 1].to(device), noise
        ).cpu()
    with state.old.use():
        for start in range(0, len(x0), c.training.microbatch):
            stop = start + c.training.microbatch
            old_predictions[start:stop] = (
                predict(
                    states[start:stop].to(device),
                    times[start:stop].to(device),
                    row_indices[start:stop].to(device),
                )
                .float()
                .cpu()
            )
    # Freeze the original base-model prediction on the SAME re-noised inputs.
    # Do this before backward, so adapter toggling cannot affect checkpoint replay.
    reference_predictions = None
    if c.algorithm.options["loss"].get("reference_mse_beta", 0.0):
        model = state.old.model
        if not callable(getattr(model, "disable_adapter", None)):
            raise ConfigError("NFT reference MSE requires a PEFT policy with disable_adapter")
        reference_predictions = torch.empty_like(x0)
        with model.disable_adapter():
            for start in range(0, len(x0), c.training.microbatch):
                stop = start + c.training.microbatch
                reference_predictions[start:stop] = predict(
                    states[start:stop].to(device), times[start:stop].to(device),
                    row_indices[start:stop].to(device),
                ).float().cpu()
    return NFTObjective(
        x0,
        states,
        times,
        old_predictions,
        row_indices,
        advantages[row_indices],
        predict,
        device,
        options=c.algorithm.options["loss"],
        upcast_predictions=c.model.name == "flux",
        reference_predictions=reference_predictions,
    )
