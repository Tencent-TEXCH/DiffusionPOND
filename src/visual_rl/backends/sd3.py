"""Image training backend with native SD3 and FLUX model adapters, shared ART/NFT/GRPO/POND kernels, and DDP dispatch."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import torch

from visual_rl.algorithms.covariance import art_scalar_covariance
from visual_rl.backends.image_ddp import run as run_ddp
from visual_rl.backends.image_eval import ImageComponents, evaluate_distributed, evaluate_single
from visual_rl.backends.sd3_pond import PONDComponents, SD3Family, load_pond_components
from visual_rl.backends.sd3_runner import run_single
from visual_rl.backends.sd3_validation import (
    POND_MODEL_KEYS,
    _keys,
    _schedule,
    _validate_multi_reward,
    validate_config,
    validate_pond,
)
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import PromptDataset
from visual_rl.evaluation.manifest import SampleRecord
from visual_rl.models.finetune import FineTuneConfig, prepare_policy
from visual_rl.models.flux import FluxAdapter, FluxConfig
from visual_rl.models.flux_text import FluxTextEncoder
from visual_rl.models.sd3 import SD3Adapter, SD3Config
from visual_rl.models.sd3_text import SD3TextEncoder
from visual_rl.rewards.image_factory import load_image_reward
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training import pond
from visual_rl.training.checkpoint import save_checkpoint
from visual_rl.training.flux_contracts import validate_asset_scheduler
from visual_rl.training.grpo import dance_advantages
from visual_rl.training.image import ConditionedImagePolicy, ScoredImages, decode_and_score_images
from visual_rl.training.image_contracts import prompt_advantages
from visual_rl.training.multi_reward import combined_group_advantages
from visual_rl.training.nft import prepare_nft_objective
from visual_rl.training.objectives import ARTObjective, disjoint_windows
from visual_rl.training.resume import prepare_resume_config, validate_resume_request
from visual_rl.training.rollout import Rollout, collect_rollout
from visual_rl.training.update import accumulated_step


class HasScores(Protocol):
    """Result container exposing a ScoreResult attribute."""

    scores: ScoreResult


@dataclass
class Components:
    adapter: SD3Adapter | FluxAdapter
    text: object
    scorer: torch.nn.Module


def _art_guidance_scores(
    c: Experiment, result: HasScores, prompts: list[str]
) -> tuple[torch.Tensor, dict[str, float]]:
    options = c.algorithm.options.get("multi_reward_advantage")
    if options is None:
        return result.scores.weighted, {}
    values = getattr(result.scores, options["score_space"])
    scores, _ = combined_group_advantages(
        {name: values[name] for name in options["weights"]},
        prompts,
        options["weights"],
        eps=options["eps"],
        renormalize_combined=options["renormalize_combined"],
    )
    return scores, {}


def _policy_advantages(
    c: Experiment, scores: ScoreResult, prompts: list[str]
) -> torch.Tensor:
    if "multi_reward_advantage" in c.algorithm.options:
        # Joint scores are already group-normalized: do not normalize their sum again.
        return _art_guidance_scores(c, SimpleNamespace(scores=scores), prompts)[0]
    if c.algorithm.name == "dancegrpo":
        return dance_advantages(c, scores.weighted, prompts)
    return prompt_advantages(scores.weighted, prompts)


def _precision(c: Experiment) -> torch.dtype:
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
        c.training.precision
    ]


def _scaler(c: Experiment, device: torch.device) -> torch.amp.GradScaler | None:
    if c.training.precision != "fp16":
        return None
    if device.type not in ("cpu", "cuda"):
        raise ConfigError("FP16 loss scaling requires a CPU or CUDA device")
    return torch.amp.GradScaler(device.type)


def load_components(c: Experiment) -> Components:
    m = c.model.options
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if c.runtime.device == "cuda" and torch.cuda.is_available()
        else torch.device(c.runtime.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("CUDA unavailable; no implicit CPU fallback")
    precision = _precision(c)
    if device.type == "cuda" and precision == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ConfigError("this device does not support bf16")
    is_flux = c.model.name == "flux"
    if is_flux:
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            c.model.checkpoint,
            subfolder="scheduler",
            revision=c.model.revision,
            local_files_only=m.get("local_files_only", True),
        )
        validate_asset_scheduler(scheduler.config, m["scheduler"])
    adapter_config = (
        FluxConfig(
            m["scaling_factor"],
            m["shift_factor"],
            m["latent_channels"],
            embedded_guidance_scale=c.sampling.guidance_scale,
            vae_affine_dtype=precision,
        )
        if is_flux
        else SD3Config(
            m["scaling_factor"],
            m["shift_factor"],
            m["latent_channels"],
            cfg_scale=c.sampling.guidance_scale if c.sampling.guidance_scale != 1 else None,
        )
    )
    adapter = (FluxAdapter if is_flux else SD3Adapter).from_pretrained(
        c.model.checkpoint,
        revision=c.model.revision,
        local_files_only=m.get("local_files_only", True),
        torch_dtype=torch.float32,
        config=adapter_config,
    ).to(device)
    if m["gradient_checkpointing"]:
        adapter.transformer.enable_gradient_checkpointing()
    adapter.transformer = prepare_policy(adapter.transformer, FineTuneConfig(**m["finetune"]))
    adapter.eval()
    vae_factor = 2 ** (len(adapter.vae.config.block_out_channels) - 1)
    if vae_factor != m["spatial_factor"]:
        raise ConfigError("spatial_factor differs from loaded VAE")
    patch = 2 if is_flux else adapter.transformer.config.patch_size
    if any((size // vae_factor) % patch for size in (c.sampling.height, c.sampling.width)):
        raise ConfigError("latent dimensions do not divide by transformer patch_size")
    text_cls = SD3TextEncoder
    if is_flux:
        text_cls = FluxTextEncoder
    text = text_cls.from_pretrained(
        c.model.checkpoint,
        revision=c.model.revision,
        device=device,
        torch_dtype=precision,
        local_files_only=m.get("local_files_only", True),
    )
    scorer = load_image_reward(c.reward, device=device)
    return Components(adapter, text, scorer)


def _predict(
    c: Experiment, parts: ImageComponents, prompts: Sequence[str], repeats: int
) -> ConditionedImagePolicy:
    options = {} if c.model.name == "flux" else {"cfg_scale": parts.adapter.config.cfg_scale}
    condition = parts.text.encode(
        prompts,
        max_sequence_length=c.model.options["max_sequence_length"],
        num_images_per_prompt=repeats,
        **options,
    )
    return ConditionedImagePolicy(
        parts.adapter,
        condition,
        autocast_dtype=_precision(c) if c.training.precision != "fp32" else None,
        replay_input_dtype=torch.float32
        if c.model.name == "flux" and c.algorithm.name == "diffusionnft"
        else None,
    )


def _noise_shape(c: Experiment, rows: int) -> tuple[int, int, int, int]:
    m = c.model.options
    return (
        rows,
        m["latent_channels"],
        c.sampling.height // m["spatial_factor"],
        c.sampling.width // m["spatial_factor"],
    )


def _score(
    c: Experiment,
    parts: ImageComponents,
    endpoints: torch.Tensor,
    prompts: list[str],
    *,
    metadata: list[dict[str, object] | None] | None = None,
    evaluation: bool = False,
) -> ScoredImages:
    return decode_and_score_images(
        parts.adapter,
        endpoints,
        prompts,
        parts.scorer,
        decode_microbatch=c.model.options["decode_microbatch"],
        score_microbatch=c.reward.options["microbatch"],
        metadata=metadata,
        evaluation=evaluation,
    )


@torch.no_grad()
def evaluate(
    c: Experiment,
    parts: ImageComponents,
    dataset: PromptDataset,
    step: int,
    root: Path,
    *,
    indices: Sequence[int] | None = None,
    directory: Path | None = None,
    publish: bool = True,
) -> tuple[SampleRecord, ...] | dict[str, object]:
    return evaluate_single(
        c,
        parts,
        dataset,
        step,
        root,
        backend=sys.modules[__name__],
        indices=indices,
        directory=directory,
        publish=publish,
    )


def _art_update(
    c: Experiment,
    cache: Rollout,
    predict: ConditionedImagePolicy,
    result: ScoredImages,
    groups: torch.Tensor,
    p: int,
    k: int,
    selected: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device,
    *,
    guidance_scores: torch.Tensor | None = None,
) -> tuple[ARTObjective, tuple[tuple[tuple[int, int], ...], ...]]:
    stats = art_scalar_covariance(
        cache.endpoints,
        result.scores.weighted if guidance_scores is None else guidance_scores,
        groups,
        p,
        **{"zero_signal_mode": "exact", **c.algorithm.options["covariance"]},
    )
    directions = stats["group_directions"][groups]
    if c.model.name == "flux" and c.training.precision == "bf16":
        # Historical FLUX casts group directions to the rollout latent dtype
        # before the loss's second normalization and corrective-mask test.
        directions = directions.bfloat16()
    objective = ARTObjective(
        cache,
        predict,
        directions,
        stats["group_guidance_magnitudes"][groups],
        torch.full((p * k,), c.algorithm.options["restore_zero_signal"], dtype=torch.bool),
        device,
        options=c.algorithm.options["loss"],
        reconstruct_from_mean=c.model.name == "flux",
    )
    # The one-window setting is the explicit restoration ablation.
    order = torch.randperm(p * k, generator=generator, device=device).cpu().tolist()
    windows = tuple(
        tuple((order[row], slot) for row, slot in window)
        for window in disjoint_windows(
            p * k, len(selected), updates=c.algorithm.options.get("updates_per_rollout", 2)
        )
    )
    return objective, windows


def run(
    c: Experiment,
    *,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    if c.algorithm.name == "pond":
        return pond.run(
            c, FAMILY, resume=resume, resume_rewind=resume_rewind, evaluate_only=evaluate_only
        )
    c, resume_path = prepare_resume_config(c, resume)
    validate_resume_request(resume_path, resume_rewind, evaluate_only)
    validate_config(c)
    backend = sys.modules[__name__]
    if c.runtime.distributed == "ddp":
        return run_ddp(
            c,
            backend=backend,
            resume=resume_path,
            resume_rewind=resume_rewind,
            evaluate_only=evaluate_only,
        )
    return run_single(
        c,
        backend=backend,
        resume=resume_path,
        resume_rewind=resume_rewind,
        evaluate_only=evaluate_only,
    )


FAMILY = SD3Family(sys.modules[__name__])

__all__ = [
    "POND_MODEL_KEYS",
    "PONDComponents",
    "Components",
    "FAMILY",
    "SD3Family",
    "_art_guidance_scores",
    "_art_update",
    "_keys",
    "_noise_shape",
    "_policy_advantages",
    "_precision",
    "_predict",
    "_scaler",
    "_schedule",
    "_score",
    "_validate_multi_reward",
    "accumulated_step",
    "art_scalar_covariance",
    "collect_rollout",
    "dance_advantages",
    "evaluate",
    "evaluate_distributed",
    "load_pond_components",
    "load_components",
    "prepare_nft_objective",
    "prompt_advantages",
    "run",
    "save_checkpoint",
    "validate_pond",
    "validate_config",
]
