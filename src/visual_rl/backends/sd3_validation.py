"""Configuration validation and schedule selection for native SD3 and FLUX runners."""

from __future__ import annotations

import inspect
import math
from collections.abc import Collection

import torch

from visual_rl.algorithms.art import art_loss
from visual_rl.algorithms.covariance import art_scalar_covariance
from visual_rl.config import ConfigError, Experiment
from visual_rl.models.finetune import FineTuneConfig
from visual_rl.models.flux import FluxConfig
from visual_rl.models.sd3 import SD3Config
from visual_rl.rewards.image_factory import IMAGE_REWARDS, validate_image_reward
from visual_rl.training.flux_contracts import flux_schedule
from visual_rl.training.grpo import ALGORITHMS as GRPO_ALGORITHMS, validate_grpo
from visual_rl.training.image_contracts import sd3_schedule
from visual_rl.training.nft import validate_nft
from visual_rl.training.pond.options import fail_if, is_int, is_number, validate_algorithm

POND_MODEL_KEYS = {
    "scaling_factor",
    "shift_factor",
    "latent_channels",
    "spatial_factor",
    "max_sequence_length",
    "finetune",
    "decode_microbatch",
    "gradient_checkpointing",
    "turbo_lora",
}


def _keys(
    options: object, allowed: Collection[str], label: str, required: Collection[str] = ()
) -> None:
    if not isinstance(options, dict) or set(options) - set(allowed) or set(required) - set(options):
        raise ConfigError(
            f"invalid {label} keys; allowed={sorted(allowed)}, required={sorted(required)}"
        )


def _schedule(c: Experiment, steps: int) -> torch.Tensor:
    if "sigmas" in c.sampling.options:  # explicit few-step grid (POND turbo sampler)
        return torch.tensor(c.sampling.options["sigmas"], dtype=torch.float32)
    if c.model.name == "flux":
        return flux_schedule(
            steps,
            height=c.sampling.height,
            width=c.sampling.width,
            spatial_factor=c.model.options["spatial_factor"],
            scheduler=c.model.options["scheduler"],
        )
    return sd3_schedule(steps, c.sampling.options["shift"])


def _validate_multi_reward(c: Experiment) -> None:
    options = c.algorithm.options.get("multi_reward_advantage")
    if "multi_reward_advantage" not in c.algorithm.options:
        return
    keys = {"weights", "score_space", "eps", "renormalize_combined"}
    _keys(options, keys, "multi_reward_advantage", keys)
    assert isinstance(options, dict)
    weights = options["weights"]
    if (
        not isinstance(weights, dict)
        or not weights
        or set(weights) - set(c.reward.weights)
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in weights.values()
        )
        or not math.isfinite(sum(weights.values()))
    ):
        raise ConfigError(
            "multi-reward guidance needs positive finite weights for scored components"
        )
    eps = options["eps"]
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ConfigError("multi-reward eps must be finite and positive")
    if type(options["renormalize_combined"]) is not bool:
        raise ConfigError("renormalize_combined must be boolean")
    if options["score_space"] not in ("raw", "fixed_normalized"):
        raise ConfigError("multi-reward score_space must be raw or fixed_normalized")
    if options["score_space"] == "fixed_normalized" and not (
        c.reward.name in {"pickscore", "clipscore"}
        or (c.reward.name == "composite" and c.reward.options.get("fixed_statistics") is not None)
    ):
        raise ConfigError("multi-reward fixed score_space requires component fixed statistics")


def validate_pond(c: Experiment) -> None:
    m, s = c.model.options, c.sampling
    fail_if(c.task != "t2i" or c.model.name != "sd3", "POND image training integrates SD3 T2I")
    validate_algorithm(c, "ddp")
    validate_image_reward(c.reward)
    fail_if(
        not isinstance(m, dict)
        or set(m) - POND_MODEL_KEYS - {"local_files_only"}
        or POND_MODEL_KEYS - set(m),
        f"model.options requires {sorted(POND_MODEL_KEYS)} (optional local_files_only)",
    )
    try:
        finetune = FineTuneConfig(**m["finetune"])
        SD3Config(m["scaling_factor"], m["shift_factor"], m["latent_channels"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"invalid POND model settings: {exc}") from exc
    fail_if(
        finetune.mode != "lora",
        "POND trains a generator LoRA; the EMA source is a LoRA shadow",
    )
    fail_if(
        any(
            not is_int(m[key])
            for key in ("latent_channels", "spatial_factor", "decode_microbatch", "max_sequence_length")
        )
        or m["max_sequence_length"] > 512,
        "invalid SD3 model integer options",
    )
    fail_if(type(m["gradient_checkpointing"]) is not bool, "gradient_checkpointing must be boolean")
    sigmas = s.options.get("sigmas")
    fail_if(
        set(s.options) != {"sigmas"}
        or not isinstance(sigmas, list)
        or len(sigmas) != s.steps + 1
        or sigmas[0] != 1
        or sigmas[-1] != 0
        or any(not is_number(v) for v in sigmas)
        or any(x <= y for x, y in zip(sigmas, sigmas[1:])),
        "sampling.options must be exactly {sigmas: decreasing from 1 to 0, steps+1 values}",
    )
    fail_if(
        any(size % m["spatial_factor"] for size in (s.height, s.width)),
        "image dimensions must divide by spatial_factor",
    )


def validate_config(c: Experiment) -> None:
    if c.algorithm.name == "pond":
        validate_pond(c)
        return
    is_flux = c.model.name == "flux"
    if c.model.name not in ("sd3", "flux"):
        raise ConfigError("native image runner requires an SD3 or FLUX model")
    if c.evaluation.shift is not None:
        raise ConfigError("image evaluation uses its model scheduler; evaluation.shift is video-only")
    if is_flux and c.algorithm.name not in ("diffusionart", "diffusionnft", *GRPO_ALGORITHMS):
        raise ConfigError("native FLUX integrates ART/NFT and the Flow-GRPO/Fast/DPPO family")
    if (
        c.task != "t2i"
        or c.algorithm.name not in {"diffusionart", "diffusionnft", *GRPO_ALGORITHMS}
        or c.reward.name not in IMAGE_REWARDS
    ):
        raise ConfigError("native image training supports T2I ART/NFT/GRPO family with image rewards")
    is_nft = c.algorithm.name == "diffusionnft"
    is_grpo = c.algorithm.name in GRPO_ALGORITHMS
    is_art = c.algorithm.name == "diffusionart"
    if is_flux and c.algorithm.name == "dancegrpo":
        raise ConfigError("image DanceGRPO currently integrates SD3 only")
    if c.runtime.distributed not in {"none", "ddp"} or (
        is_flux and c.training.precision == "fp16"
    ):
        raise ConfigError("native image training supports none/ddp; FLUX requires fp32/bf16")
    if c.data is None:
        raise ConfigError("native image training requires a hashed data manifest")
    if not c.model.checkpoint or not c.model.revision:
        raise ConfigError("model checkpoint/revision must be explicit")
    validate_image_reward(c.reward)
    m, a, s = c.model.options, c.algorithm.options, c.sampling.options
    required_model = {
        "scaling_factor",
        "shift_factor",
        "latent_channels",
        "spatial_factor",
        "max_sequence_length",
        "finetune",
        "decode_microbatch",
        "gradient_checkpointing",
    } | ({"scheduler"} if is_flux else set())
    _keys(m, required_model | {"local_files_only"}, "model.options", required_model)
    if is_nft:
        validate_nft(c)
    elif is_grpo:
        validate_grpo(c)
    else:
        _keys(
            a,
            {"covariance", "loss", "restore_zero_signal", "multi_reward_advantage", "updates_per_rollout"},
            "algorithm.options",
            {"covariance", "loss", "restore_zero_signal"},
        )
        sampling_keys = {"train_timesteps"} | (set() if is_flux else {"shift"})
        _keys(s, sampling_keys, "sampling.options", sampling_keys)
    _validate_multi_reward(c)
    for key in ("latent_channels", "spatial_factor", "decode_microbatch", "max_sequence_length"):
        if type(m[key]) is not int or m[key] < 1:
            raise ConfigError(f"model {key} must be a positive integer")
    if m["max_sequence_length"] > 512:
        raise ConfigError("image max_sequence_length must be <=512")
    if type(m["gradient_checkpointing"]) is not bool:
        raise ConfigError("gradient_checkpointing must be boolean")
    if type(m.get("local_files_only", True)) is not bool:
        raise ConfigError("model local_files_only must be boolean")
    if is_art and type(a["restore_zero_signal"]) is not bool:
        raise ConfigError("restore_zero_signal must be boolean")
    if is_art and a["restore_zero_signal"]:
        raise ConfigError("scalar ART requires restore_zero_signal=false")
    if is_art and (
        not isinstance(a["covariance"], dict)
        or a["covariance"].get("zero_signal_mode", "exact") != "exact"
    ):
        raise ConfigError("scalar ART requires exact zero-signal protection")
    if any(size % m["spatial_factor"] for size in (c.sampling.height, c.sampling.width)):
        raise ConfigError("image dimensions must divide by spatial_factor")
    if c.sampling.samples_per_prompt < 2 or c.sampling.prompts_per_rollout < 1:
        raise ConfigError("group-based training requires P>=1 and K>=2")
    art_updates = a.get("updates_per_rollout", 2) if is_art else 1
    if is_art and (type(art_updates) is not int or art_updates not in (1, 2)):
        raise ConfigError("ART updates_per_rollout must be 1 or 2")
    if is_art and c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt % art_updates:
        raise ConfigError("disjoint updates require a divisible rollout row count")
    if is_art and (
        c.training.max_updates % art_updates
        or c.runtime.checkpoint_every % art_updates
        or c.evaluation.every_updates % art_updates
        or any(step % art_updates for step in (*c.evaluation.at_updates, *c.runtime.checkpoint_at_updates))
    ):
        raise ConfigError("update budget and artifact intervals must align to two-update windows")
    if c.evaluation.enabled and (not c.evaluation.manifest or not c.evaluation.retain_all):
        raise ConfigError("evaluation requires a manifest and retain_all=true")
    # Cadence zero explicitly pauses evaluation. Keep an inherited manifest and
    # its identity in the resolved config so training-only checks can preserve
    # the full experiment's data/protocol without running evaluation.
    try:
        FineTuneConfig(**m["finetune"])
        (FluxConfig if is_flux else SD3Config)(
            m["scaling_factor"], m["shift_factor"], m["latent_channels"]
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid {c.model.name} model settings: {exc}") from exc
    if not is_art:
        return
    cov_keys = {
        k
        for k, p in inspect.signature(art_scalar_covariance).parameters.items()
        if p.kind == inspect.Parameter.KEYWORD_ONLY
    }
    loss_keys = {
        "loss_space",
        "direction_normalization",
        "mask_space",
        "velocity_mask_metric",
        "corrective_mask_enabled",
        "movement_mask_threshold",
        "noise_normalized_v_radius",
        "q2_reference_sde_noise_level",
        "q2_reference_kl_threshold",
        "eps",
    }
    _keys(a["covariance"], cov_keys, "covariance")
    _keys(a["loss"], loss_keys, "loss")
    try:
        FineTuneConfig(**m["finetune"])
        _schedule(c, c.sampling.steps)
        indices = s["train_timesteps"]
        if (
            not isinstance(indices, list)
            or not indices
            or len(indices) != len(set(indices))
            or any(type(i) is not int or not 0 <= i < c.sampling.steps for i in indices)
        ):
            raise ValueError("train_timesteps must be distinct valid indices")
        dummy = torch.ones(2, 1)
        art_scalar_covariance(
            dummy, torch.tensor([0.0, 1.0]), torch.zeros(2, dtype=torch.long), 1, **a["covariance"]
        )
        art_loss(
            dummy,
            dummy,
            torch.tensor([1.0, 0.5]),
            dummy,
            torch.ones(2),
            state=dummy,
            ode_velocity_coefficient=torch.full((2,), -0.1),
            current_ode_mean=dummy,
            old_ode_mean=dummy,
            **a["loss"],
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"invalid {c.model.name} algorithm/model settings: {exc}") from exc
