"""Validated configuration section dataclasses shared by visual_rl.config."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from visual_rl.schema import ConfigError


def _positive_int(value: object, label: str, *, zero: bool = False) -> None:
    if type(value) is not int or value < (0 if zero else 1):
        raise ConfigError(f"{label} must be a {'nonnegative' if zero else 'positive'} integer")


def _finite(value: object, label: str, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ConfigError(
            f"{label} must be finite and {'positive' if positive else 'nonnegative'}"
        )


def _update_steps(value: object, label: str) -> tuple[int, ...]:
    if (
        not isinstance(value, (list, tuple))
        or any(type(step) is not int or step < 1 for step in value)
        or list(value) != sorted(set(value))
    ):
        raise ConfigError(f"{label} must be sorted distinct positive update numbers")
    return tuple(value)


def _artifact_due(step: int, maximum: int, every: int, explicit: Sequence[int]) -> bool:
    return bool(
        (every or explicit)
        and step > 0
        and (step in explicit or (every and step % every == 0) or step == maximum)
    )


@dataclass(frozen=True)
class Component:
    name: str
    checkpoint: str | None = None
    revision: str | None = None
    options: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("component name must be nonempty")
        if not isinstance(self.options, dict):
            raise ConfigError("component options must be a mapping")
        for label in ("checkpoint", "revision"):
            if getattr(self, label) is not None and not isinstance(getattr(self, label), str):
                raise ConfigError(f"component {label} must be a string")


@dataclass(frozen=True)
class Reward:
    name: str
    weights: dict[str, float]
    checkpoint: str | None = None
    revision: str | None = None
    normalization: str = "raw"
    options: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Component(self.name, self.checkpoint, self.revision, self.options)
        if not isinstance(self.weights, dict) or not self.weights:
            raise ConfigError("reward weights must be a nonempty mapping")
        for key, value in self.weights.items():
            if not isinstance(key, str) or not key:
                raise ConfigError("reward component names must be nonempty strings")
            _finite(value, f"reward weight {key}")
        if not any(self.weights.values()):
            raise ConfigError("at least one reward weight must be positive")
        if self.normalization not in ("raw", "fixed"):
            raise ConfigError("reward normalization must be raw or fixed")


@dataclass(frozen=True)
class Sampling:
    steps: int = 16
    prompts_per_rollout: int = 32
    samples_per_prompt: int = 8
    microbatch: int = 8
    guidance_scale: float = 1.0
    height: int = 480
    width: int = 480
    frames: int = 53
    fps: float = 8.0
    options: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key in (
            "steps",
            "prompts_per_rollout",
            "samples_per_prompt",
            "microbatch",
            "height",
            "width",
            "frames",
        ):
            _positive_int(getattr(self, key), f"sampling.{key}")
        _finite(self.fps, "sampling.fps", positive=True)
        _finite(self.guidance_scale, "sampling.guidance_scale")
        if not isinstance(self.options, dict):
            raise ConfigError("sampling.options must be a mapping")


@dataclass(frozen=True)
class Training:
    max_updates: int = 400
    learning_rate: float = 1e-5
    microbatch: int = 8
    grad_clip: float = 1.0
    precision: str = "bf16"
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    allow_tf32: bool | None = None

    def __post_init__(self) -> None:
        _positive_int(self.max_updates, "training.max_updates")
        _positive_int(self.microbatch, "training.microbatch")
        for key in ("learning_rate", "grad_clip", "epsilon"):
            _finite(getattr(self, key), f"training.{key}", positive=True)
        _finite(self.weight_decay, "training.weight_decay")
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ConfigError("training.precision must be fp32, bf16 or fp16")
        if self.optimizer != "adamw":
            raise ConfigError("only AdamW is currently implemented")
        if self.allow_tf32 is not None and type(self.allow_tf32) is not bool:
            raise ConfigError("training.allow_tf32 must be boolean or null")
        if not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2:
            raise ConfigError("training.betas must contain two numbers")
        for value in self.betas:
            _finite(value, "training.betas")
            if value >= 1:
                raise ConfigError("AdamW betas must be below one")
        object.__setattr__(self, "betas", tuple(self.betas))


@dataclass(frozen=True)
class Data:
    manifest: str
    sha256: str | None = None
    shuffle: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, str) or not self.manifest.strip():
            raise ConfigError("data.manifest must be a nonempty path")
        if self.sha256 is not None and (
            not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256)
        ):
            raise ConfigError("data.sha256 must be a SHA256 or null")
        if type(self.shuffle) is not bool:
            raise ConfigError("data.shuffle must be boolean")


@dataclass(frozen=True)
class Evaluation:
    every_updates: int = 10
    manifest: str | None = None
    retain_all: bool = True
    fps: float = 8.0
    reward_fps: float = 4.0
    manifest_sha256: str | None = None
    sampling_steps: int | None = None
    height: int | None = None
    width: int | None = None
    seed: int | None = None
    at_updates: tuple[int, ...] = ()
    shift: float | None = None

    def __post_init__(self) -> None:
        _positive_int(self.every_updates, "evaluation.every_updates", zero=True)
        object.__setattr__(
            self, "at_updates", _update_steps(self.at_updates, "evaluation.at_updates")
        )
        _finite(self.fps, "evaluation.fps", positive=True)
        _finite(self.reward_fps, "evaluation.reward_fps", positive=True)
        if type(self.retain_all) is not bool:
            raise ConfigError("evaluation.retain_all must be boolean")
        if self.manifest is not None and not isinstance(self.manifest, str):
            raise ConfigError("evaluation.manifest must be a path")
        if self.manifest_sha256 is not None and (
            not isinstance(self.manifest_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.manifest_sha256)
        ):
            raise ConfigError("evaluation.manifest_sha256 must be a SHA256")
        if self.sampling_steps is not None:
            _positive_int(self.sampling_steps, "evaluation.sampling_steps")
        for key in ("height", "width"):
            if getattr(self, key) is not None:
                _positive_int(getattr(self, key), f"evaluation.{key}")
        if self.seed is not None:
            _positive_int(self.seed, "evaluation.seed", zero=True)
        if self.shift is not None:
            _finite(self.shift, "evaluation.shift", positive=True)

    @property
    def enabled(self) -> bool:
        return bool(self.every_updates or self.at_updates)

    def due(self, step: int, maximum: int) -> bool:
        return _artifact_due(step, maximum, self.every_updates, self.at_updates)


@dataclass(frozen=True)
class Runtime:
    output_dir: str = "outputs/experiment"
    device: str = "cuda"
    distributed: str = "none"
    checkpoint_every: int = 200
    log: str = "jsonl"
    checkpoint_at_updates: tuple[int, ...] = ()
    checkpoint_keep: int | None = None
    wandb: dict[str, str] = field(default_factory=dict)
    max_consecutive_no_signal_rollouts: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ConfigError("runtime.output_dir is required")
        if self.device not in ("cpu", "cuda"):
            raise ConfigError("runtime.device must be cpu or cuda")
        if self.distributed not in ("none", "ddp", "fsdp"):
            raise ConfigError("unknown distributed strategy")
        _positive_int(self.checkpoint_every, "runtime.checkpoint_every", zero=True)
        if self.checkpoint_keep is not None:
            _positive_int(self.checkpoint_keep, "runtime.checkpoint_keep")
        if self.max_consecutive_no_signal_rollouts is not None:
            _positive_int(
                self.max_consecutive_no_signal_rollouts,
                "runtime.max_consecutive_no_signal_rollouts",
            )
        object.__setattr__(
            self,
            "checkpoint_at_updates",
            _update_steps(self.checkpoint_at_updates, "runtime.checkpoint_at_updates"),
        )
        if self.log not in ("jsonl", "wandb"):
            raise ConfigError("runtime.log must be jsonl or wandb")
        if (
            not isinstance(self.wandb, dict)
            or set(self.wandb) - {"project", "entity", "name", "mode"}
            or any(not isinstance(v, str) or not v.strip() for v in self.wandb.values())
        ):
            raise ConfigError(
                "runtime.wandb supports project, entity, name and mode; credentials belong in the environment"
            )
        if self.wandb.get("mode", "online") not in {"online", "offline", "disabled"}:
            raise ConfigError("invalid runtime.wandb.mode")

    def checkpoint_due(self, step: int, maximum: int) -> bool:
        return _artifact_due(step, maximum, self.checkpoint_every, self.checkpoint_at_updates)
