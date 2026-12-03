"""POND algorithm options and model-independent configuration validation."""

from __future__ import annotations

import math
from dataclasses import MISSING, dataclass, fields

from visual_rl.config import ConfigError, Experiment, pond_replay_options
from visual_rl.models.finetune import FineTuneConfig
from visual_rl.schema.document import canonical_pond_options


@dataclass(frozen=True)
class Options:
    """algorithm.options; validate_algorithm checks types and ranges."""

    bon_n: int
    fake_steps: int
    ema_decay: float
    fake_lr: float
    score_lora: dict[str, object]
    bon_top_k: int = 1
    worst_bottom_k: int = 1
    fake_worst_mix_ratio: float = 0.0
    fake_grad_clip: float = 1.0
    score_time_shift: float = 3.0
    reward_group_normalization: bool = True
    optimality_reward_weighting: bool = False
    cfg_scale: float = 0.0
    teacher_loss_weight: float = 1.0
    negative_prompt: str = ""
    rollout_early_exit: bool = False
    generator_warmup_steps: int = 0
    evaluation_weights: str = "online"
    sample_log: bool = True
    fake_score_microbatch: int = 16
    generator_replay_samples: int = 1
    generator_replay_clean_step: int | None = None  # Fixed clean source for legacy resumes only.
    online_samples_per_prompt: int = 4
    generator_renoise_time_strategy: str = "last"
    generator_replay_noise_strategy: str = "random"


REQUIRED = frozenset(f.name for f in fields(Options) if f.default is MISSING)
OPTIONAL = frozenset(f.name for f in fields(Options)) - REQUIRED


def options(c: Experiment) -> Options:
    return Options(**pond_replay_options(c.algorithm.options, getattr(c.model, "name", None)))


def fail_if(condition: bool, message: str) -> None:
    if condition:
        raise ConfigError(message)


def is_int(value: object, minimum: int = 1) -> bool:
    return type(value) is int and value >= minimum


def is_number(value: object, positive: bool = False) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
        and not (positive and value == 0)
    )


def validate_algorithm(
    c: Experiment,
    strategy: str,
    *,
    separate_eval_schedule: bool = False,
    supports_generator_renoise: bool = False,
) -> None:
    """Family-independent POND runtime, schedule and option checks."""
    s, given = c.sampling, set(canonical_pond_options(c.algorithm.options))
    fail_if(
        c.runtime.distributed != strategy or c.training.precision != "bf16",
        f"POND requires runtime.distributed={strategy} (torchrun, any world size) and bf16",
    )
    fail_if(
        c.data is None or not c.model.checkpoint or not c.model.revision,
        "POND requires a hashed data manifest and explicit model checkpoint/revision",
    )
    fail_if(s.guidance_scale != 1, "the few-step generator samples without CFG (guidance_scale=1)")
    fail_if(
        not separate_eval_schedule and c.evaluation.sampling_steps not in (None, s.steps),
        "evaluation uses the few-step schedule",
    )
    fail_if(
        bool(given - REQUIRED - OPTIONAL or REQUIRED - given),
        f"algorithm.options requires {sorted(REQUIRED)}; optional {sorted(OPTIONAL)}",
    )
    a = options(c)
    fail_if(
        not is_int(a.fake_steps) or not is_int(a.bon_n) or a.bon_n > s.samples_per_prompt,
        "fake_steps>=1 and 1<=bon_n<=sampling.samples_per_prompt (the candidate buffer)",
    )
    fail_if(
        not is_int(a.bon_top_k)
        or not is_int(a.worst_bottom_k)
        or a.bon_top_k + a.worst_bottom_k > a.bon_n,
        "bon_top_k and worst_bottom_k must be disjoint: top_k + bottom_k <= bon_n",
    )
    fail_if(
        not is_number(a.fake_worst_mix_ratio) or a.fake_worst_mix_ratio > 1,
        "fake_worst_mix_ratio must be in [0, 1]",
    )
    fail_if(
        any(
            type(value) is not bool
            for value in (
                a.reward_group_normalization,
                a.optimality_reward_weighting,
                a.rollout_early_exit,
                a.sample_log,
            )
        ),
        "POND switches must be boolean",
    )
    fail_if(
        a.optimality_reward_weighting and not a.reward_group_normalization,
        "optimality_reward_weighting requires reward_group_normalization",
    )
    fail_if(not is_number(a.ema_decay) or a.ema_decay > 1, "ema_decay must be in [0, 1]")
    fail_if(
        any(
            not is_number(value, positive=True)
            for value in (a.fake_lr, a.fake_grad_clip, a.score_time_shift)
        ),
        "fake_lr, fake_grad_clip and score_time_shift must be positive",
    )
    fail_if(
        not is_number(a.cfg_scale),
        "cfg_scale (teacher CFG weight minus one; 0 disables) must be >= 0",
    )
    fail_if(
        not is_number(a.teacher_loss_weight, positive=True),
        "teacher_loss_weight must be positive and finite",
    )
    fail_if(
        not is_int(a.generator_warmup_steps, 0),
        "generator_warmup_steps must be a nonnegative integer",
    )
    fail_if(
        not is_int(a.fake_score_microbatch), "fake_score_microbatch must be a positive integer"
    )
    fail_if(
        a.generator_replay_clean_step is not None
        and (type(a.generator_replay_clean_step) is not int or a.generator_replay_clean_step == 0),
        "generator_replay_clean_step must be a nonzero integer (1-based or negative from end)",
    )
    fail_if(
        not is_int(a.generator_replay_samples, 0 if supports_generator_renoise else 1),
        "generator_replay_samples must be a positive integer (or 0 for a fresh bidirectional Wan rollout)",
    )
    fail_if(
        a.generator_renoise_time_strategy not in ("last", "random"),
        "generator_renoise_time_strategy must be last or random",
    )
    causal = getattr(c.model, "name", None) == "wan_causal"
    supports_replay_noise = causal or supports_generator_renoise
    fail_if(
        a.generator_renoise_time_strategy == "random" and not supports_replay_noise,
        "random renoise time requires a Wan replay backend",
    )
    fail_if(
        a.generator_replay_noise_strategy not in ("exact", "random"),
        "generator_replay_noise_strategy must be exact or random",
    )
    fail_if(
        a.generator_replay_noise_strategy == "exact"
        and (not supports_replay_noise or a.rollout_early_exit or not a.generator_replay_samples),
        "exact replay noise requires cached Wan trajectories",
    )
    fail_if(
        not is_int(a.online_samples_per_prompt),
        "online_samples_per_prompt must be a positive integer",
    )
    fail_if(not isinstance(a.negative_prompt, str), "negative_prompt must be a string")
    fail_if(a.evaluation_weights not in ("online", "ema"), "evaluation_weights must be online or ema")
    fail_if(
        c.evaluation.enabled and (not c.evaluation.manifest or not c.evaluation.retain_all),
        "evaluation requires a manifest and retain_all=true",
    )
    try:
        FineTuneConfig(mode="lora", **a.score_lora)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"invalid POND score LoRA settings: {exc}") from exc
