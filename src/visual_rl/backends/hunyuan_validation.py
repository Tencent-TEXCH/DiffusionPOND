"""Shared validation, schedules, geometry, and protocol for Hunyuan/Wan video runners."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import torch

from visual_rl.algorithms.art import art_loss
from visual_rl.algorithms.covariance import art_scalar_covariance
from visual_rl.algorithms.policy import clipped_grpo_loss
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.models.finetune import FineTuneConfig
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.sampling import shifted_schedule
from visual_rl.training import video_nft, video_pairwise, video_refl
from visual_rl.training.rollout import VelocityPredictor
from visual_rl.training.update import BatchLoss
from visual_rl.training.video_grpo import ALGORITHMS as VIDEO_GRPO


class VideoAdapter(Protocol):
    """Minimal video adapter contract shared by Hunyuan and Wan backends."""

    transformer: torch.nn.Module
    vae: torch.nn.Module

    @property
    def trainable_module(self) -> torch.nn.Module: ...


class VideoComponents(Protocol):
    """Loaded video model adapter and reward scorer."""

    adapter: VideoAdapter
    scorer: torch.nn.Module


class VideoCache(Protocol):
    """Rollout cache exposing decoded latent endpoints for scoring."""

    endpoints: torch.Tensor


class VideoBackend(Protocol):
    """Video runner hooks shared by Hunyuan, Wan I2V, and Wan T2V backends."""

    EVALUATION_NOISE_DTYPE: torch.dtype

    def validate_config(self, c: Experiment) -> None: ...
    def load_datasets(self, c: Experiment) -> tuple[PromptDataset, PromptDataset | None]: ...
    def load_components(self, c: Experiment, device: torch.device) -> VideoComponents: ...
    def _shape(
        self, c: Experiment, rows: int, *, evaluation: bool = False
    ) -> tuple[int, int, int, int, int]: ...
    def _predict(
        self,
        c: Experiment,
        parts: VideoComponents,
        rows: Sequence[Prompt],
        manifest: str | Path | None,
        repeats: int,
        device: torch.device,
        *,
        attempt: int = 0,
        rank: int = 0,
        evaluation: bool = False,
    ) -> VelocityPredictor: ...
    def evaluation_endpoint(
        self, predict: VelocityPredictor, noise: torch.Tensor, sigmas: torch.Tensor
    ) -> torch.Tensor: ...
    def score_videos(
        self,
        c: Experiment,
        parts: VideoComponents,
        endpoints: torch.Tensor,
        prompts: Sequence[str],
        directory: Path,
        device: torch.device,
        *,
        evaluation: bool = False,
        decode_bf16: bool = True,
        offload: bool = True,
    ) -> tuple[list[Path], ScoreResult]: ...
    def training_inputs(
        self, c: Experiment, attempt: int, rank: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: ...
    def collect_training(
        self,
        c: Experiment,
        parts: VideoComponents,
        predict: VelocityPredictor,
        plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        sigmas: torch.Tensor,
        device: torch.device,
    ) -> VideoCache: ...
    def prepare_objective(
        self,
        c: Experiment,
        parts: VideoComponents,
        cache: VideoCache,
        predict: VelocityPredictor,
        scores: ScoreResult,
        global_scores: ScoreResult,
        device: torch.device,
    ) -> tuple[BatchLoss, tuple[tuple[tuple[int, int], ...], ...]]: ...


class TrainingVideoScorer(Protocol):
    """Callback encoding and scoring training video endpoints."""

    def __call__(
        self,
        backend: VideoBackend,
        c: Experiment,
        parts: VideoComponents,
        endpoints: torch.Tensor,
        prompts: Sequence[str],
        device: torch.device,
    ) -> ScoreResult: ...


def updates_per_rollout(c: Experiment) -> int:
    return 1 if c.algorithm.name in ("diffusionnft", "refl") else 2


def training_schedule(c: Experiment) -> torch.Tensor:
    return shifted_schedule(c.sampling.steps, c.sampling.options["shift"])


def _shape(
    c: Experiment, rows: int, *, evaluation: bool = False
) -> tuple[int, int, int, int, int]:
    h = (c.evaluation.height or c.sampling.height) if evaluation else c.sampling.height
    w = (c.evaluation.width or c.sampling.width) if evaluation else c.sampling.width
    return rows, 16, (c.sampling.frames - 1) // 4 + 1, h // 8, w // 8


def default_score_training_videos(
    backend: VideoBackend,
    c: Experiment,
    parts: VideoComponents,
    endpoints: torch.Tensor,
    prompts: Sequence[str],
    device: torch.device,
) -> ScoreResult:
    """MP4 transport is temporary local scratch (TMPDIR); only evaluation media is retained."""
    with TemporaryDirectory(prefix="train-media-") as directory:
        _, scores = backend.score_videos(
            c, parts, endpoints, prompts, Path(directory) / "samples", device
        )
    return scores


def validate_config(
    c: Experiment,
    *,
    model_name: str = "hunyuan_public",
    task: str = "t2v",
    extra_model_keys: Sequence[str] = (),
    sampling_options: Sequence[str] = ("shift",),
) -> None:
    if c.training.allow_tf32 is not None:
        raise ConfigError("native video uses model.options.allow_tf32, not training.allow_tf32")
    if (
        c.task != task
        or c.model.name != model_name
        or c.algorithm.name not in ("diffusionart", "diffusionnft", "refl", *VIDEO_GRPO)
        or c.reward.name != "video_reward"
        or c.runtime.distributed not in ("none", "fsdp")
        or c.training.precision != "bf16"
    ):
        raise ConfigError(
            "native Hunyuan integrates ART/NFT/ReFL/Fast-SDE/Dance T2V with VideoReward and BF16 autocast"
        )
    if (
        not c.data
        or not c.model.checkpoint
        or not c.model.revision
        or not c.reward.checkpoint
        or not c.reward.revision
    ):
        raise ConfigError("explicit model/reward identities and hashed prompt data are required")
    if set(c.model.options) != {
        "native_root",
        "finetune",
        "gradient_checkpointing",
        "ffmpeg",
        "ffprobe",
        "allow_tf32",
        *extra_model_keys,
    }:
        raise ConfigError(
            "Hunyuan requires native_root, finetune, gradient_checkpointing, ffmpeg, ffprobe, allow_tf32"
        )
    if set(c.reward.options) - {"mq_grayscale", "source_fps"} != {"backbone"} or set(
        c.reward.weights
    ) != {"VQ", "MQ", "TA"}:
        raise ConfigError("VideoReward requires backbone and explicit VQ/MQ/TA weights")
    if type(c.reward.options.get("mq_grayscale", False)) is not bool:
        raise ConfigError("mq_grayscale must be boolean")
    source_fps = c.reward.options.get("source_fps", c.sampling.fps)
    if type(source_fps) not in (int, float) or not 0 < source_fps < float("inf"):
        raise ConfigError("reward.options.source_fps must be positive and finite")
    if c.algorithm.name == "diffusionart":
        allowed = {"covariance", "loss", "restore_zero_signal"}
        if video_pairwise.enabled(c):
            allowed.add("pairwise")
        if set(c.algorithm.options) != allowed:
            raise ConfigError("ART requires covariance, loss and restore_zero_signal")
        if type(c.algorithm.options["restore_zero_signal"]) is not bool:
            raise ConfigError("restore_zero_signal must be boolean")
        if video_pairwise.enabled(c):
            video_pairwise.validate_options(c)
        elif (
            not isinstance(c.algorithm.options["covariance"], dict)
            or c.algorithm.options["covariance"].get("zero_signal_mode", "exact") != "exact"
        ):
            raise ConfigError("scalar ART requires exact zero-signal protection")
    elif c.algorithm.name == "diffusionnft":
        video_nft.validate_options(c)
    elif c.algorithm.name == "refl":
        video_refl.validate_options(c)
    else:
        if set(c.algorithm.options) != {"loss", "advantage_epsilon"}:
            raise ConfigError(
                "video GRPO requires loss and advantage_epsilon; no EMA or reference regularizer"
            )
        for value in (
            c.algorithm.options["advantage_epsilon"],
            c.sampling.options.get("noise_level"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigError("positive finite advantage_epsilon and noise_level are required")
        if c.sampling.options["noise_level"] > 1:
            raise ConfigError("video noise_level must not exceed one")
        if set(c.algorithm.options["loss"]) != {"ratio_clip", "advantage_clip"}:
            raise ConfigError("video GRPO loss requires explicit ratio_clip and advantage_clip")
    sampling_keys = {*sampling_options, "train_timestep_count", "train_timestep_pool"}
    if c.algorithm.name in VIDEO_GRPO:
        sampling_keys.add("noise_level")
    if set(c.sampling.options) != sampling_keys:
        raise ConfigError(f"Hunyuan sampling requires {sorted(sampling_keys)}")
    if any(
        type(c.model.options[key]) is not bool for key in ("gradient_checkpointing", "allow_tf32")
    ):
        raise ConfigError("gradient_checkpointing and allow_tf32 must be boolean")
    if c.sampling.guidance_scale != 1:
        raise ConfigError("public Hunyuan uses embedded guidance 6018 and no external CFG")
    updates = updates_per_rollout(c)
    if (
        (c.algorithm.name != "refl" and c.sampling.samples_per_prompt < 2)
        or c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt % updates
    ):
        raise ConfigError(
            "video updates require complete K>=2 groups and rows divisible by update windows"
        )
    if c.sampling.frames < 5 or (c.sampling.frames - 1) % 4:
        raise ConfigError("Hunyuan frames must have form 4n+1")
    for value in (
        c.sampling.height,
        c.sampling.width,
        c.evaluation.height or c.sampling.height,
        c.evaluation.width or c.sampling.width,
    ):
        if value % 16:
            raise ConfigError("Hunyuan dimensions must divide by 16; no implicit codec resizing")
    pool, count = (
        c.sampling.options["train_timestep_pool"],
        c.sampling.options["train_timestep_count"],
    )
    stop = c.sampling.steps if c.algorithm.name in ("diffusionnft", "refl") else c.sampling.steps - 1
    if (
        not isinstance(pool, list)
        or not pool
        or pool != sorted(set(pool))
        or any(type(i) is not int or not 0 <= i < stop for i in pool)
        or type(count) is not int
        or not 1 <= count <= len(pool)
    ):
        raise ConfigError("invalid training timestep pool/count")
    if c.evaluation.fps != c.sampling.fps:
        raise ConfigError("train and eval video FPS must be identical")
    if c.evaluation.enabled and not c.evaluation.manifest:
        raise ConfigError("evaluation requires its own manifest")
    if any(
        value % updates
        for value in (
            c.training.max_updates,
            c.evaluation.every_updates,
            c.runtime.checkpoint_every,
            *c.evaluation.at_updates,
            *c.runtime.checkpoint_at_updates,
        )
    ):
        raise ConfigError("budget, eval and checkpoint intervals must align with rollout update boundaries")
    if not c.evaluation.retain_all:
        raise ConfigError("native video evaluation retains all scored videos")
    try:
        FineTuneConfig(**c.model.options["finetune"])
        if "shift" in c.sampling.options:
            training_schedule(c)
        dummy = torch.ones(2, 1)
        if c.algorithm.name == "diffusionart":
            art_scalar_covariance(
                dummy,
                torch.tensor([0.0, 1.0]),
                torch.zeros(2, dtype=torch.long),
                1,
                **c.algorithm.options["covariance"],
            )
            art_loss(
                dummy,
                dummy,
                torch.ones(2),
                dummy,
                torch.ones(2),
                state=dummy,
                ode_velocity_coefficient=-torch.ones(2),
                current_ode_mean=dummy,
                old_ode_mean=dummy,
                **c.algorithm.options["loss"],
            )
            if c.algorithm.options["loss"].get("reference_mse_beta", 0):
                raise ValueError("reference regularization is not configured for this video runner")
        elif c.algorithm.name in VIDEO_GRPO:
            clipped_grpo_loss(
                torch.ones(2), torch.ones(2), torch.ones(2), **c.algorithm.options["loss"]
            )
    except (ValueError, TypeError) as error:
        raise ConfigError(f"invalid Hunyuan algorithm settings: {error}") from error
