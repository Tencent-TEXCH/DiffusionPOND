"""Native Wan2.1 T2V backend with text-only UMT5 conditioning on the shared video training and POND lifecycles."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import torch
from diffusers import WanPipeline

from visual_rl.backends import hunyuan, wan
from visual_rl.backends.wan_causal import FAMILY as causal_family
from visual_rl.backends.wan_t2v_anyflow import AnyFlowT2VFamily as AnyFlowT2VFamily
from visual_rl.backends.wan_t2v_pond import (
    EVALUATION_NOISE_DTYPE as EVALUATION_NOISE_DTYPE,
    FAMILY as FAMILY,
    POND_MODEL_KEYS as POND_MODEL_KEYS,
    POND_OPTIONAL_MODEL_KEYS as POND_OPTIONAL_MODEL_KEYS,
    PONDComponents as PONDComponents,
    WanT2VFamily as WanT2VFamily,
    conditioned_policy as conditioned_policy,
    load_pond_components as load_pond_components,
    score_videos as score_videos,
    validate_compile as validate_compile,
    validate_pond as validate_pond,
    validate_video_settings as validate_video_settings,
)
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.models import wan_assets
from visual_rl.models.hunyuan_assets import load_reward
from visual_rl.models.wan import WanT2VAdapter, WanT2VConditioning
from visual_rl.models.wan_conditioning import scoped_seed
from visual_rl.sampling import trigflow_to_rf_schedule
from visual_rl.schema.wan import activation_checkpoint_policy
from visual_rl.training import pond, refl_vjp
from visual_rl.training.pond.family import Family, Policy
from visual_rl.training.pond.rollout import renoise_rollout
from visual_rl.training.rollout import Rollout, VelocityPredictor
from visual_rl.training.video_refl import collect_renoise

ALGORITHMS = ("diffusionart", "diffusionnft", "flow_grpo_fast", "refl", "pond")
_shape = hunyuan._shape
load_datasets = hunyuan.load_datasets
prepare_objective = wan.prepare_objective
evaluation_endpoint = wan.evaluation_endpoint


class EvaluationSampler(Protocol):
    """Per-prompt evaluation sampler returning detached CPU endpoint latents."""

    def __call__(
        self,
        predict: VelocityPredictor,
        shape: tuple[int, ...],
        seed: int,
        device: torch.device,
    ) -> torch.Tensor: ...


def validate_config(c: Experiment) -> None:
    if c.algorithm.name not in ALGORITHMS:
        raise ConfigError(f"Wan T2V integrates {', '.join(ALGORITHMS)}")
    if c.algorithm.name == "pond":
        validate_pond(c)
        return
    rcm = c.model.options.get("rollout_mode") == "rcm"
    # The shared Hunyuan validator still takes a boolean; derive its validation
    # view from Wan's single checkpoint policy without modifying the run config.
    view_options = {
        **c.model.options,
        "gradient_checkpointing": activation_checkpoint_policy(c.model.options) != "none",
    }
    view = replace(c, model=replace(c.model, options=view_options))
    hunyuan.validate_config(
        view,
        sampling_options=("sigma_max", "rollout_mid_angles") if rcm else ("shift",),
        model_name="wan_t2v",
        task="t2v",
        extra_model_keys=(
            "base_checkpoint",
            "base_revision",
            *(
                key
                for key in (
                    "compile",
                    "cudnn_attention",
                    "vae_cuda_graph",
                    "attention_backend",
                    "activation_checkpoint_policy",
                    "rollout_mode",
                    "evaluation_guidance_scale",
                    "evaluation_negative_prompt",
                    "fsdp_reshard_after_forward",
                )
                if key in c.model.options
            ),
        ),
    )
    validate_compile(c)
    if c.algorithm.name == "refl" and c.model.options.get("vae_cuda_graph", False):
        raise ConfigError("ReFL alternates VAE/reward residency; disable vae_cuda_graph")
    if not isinstance(c.model.options["base_checkpoint"], str) or not c.model.options[
        "base_checkpoint"
    ].strip():
        raise ConfigError("Wan T2V requires model.options.base_checkpoint (tokenizer, UMT5, VAE)")
    mode = c.model.options.get("rollout_mode", "distilled")
    if mode not in ("distilled", "multistep", "rcm"):
        raise ConfigError("rollout_mode must be distilled, multistep or rcm")
    if rcm:
        if (
            c.algorithm.name != "refl"
            or c.sampling.steps != 4
            or c.evaluation.sampling_steps not in (None, 4)
            or c.evaluation.shift is not None
        ):
            raise ConfigError("Wan ReFL rcm requires four train/eval steps and no evaluation shift")
        try:
            if len(c.sampling.options["rollout_mid_angles"]) != 3:
                raise ValueError("four-step rCM requires three mid angles")
            training_schedule(c)
        except (ValueError, TypeError) as error:
            raise ConfigError(f"invalid rCM schedule: {error}") from error
    if mode == "distilled":
        wan.validate_four_step(c)
        wan.validate_positions(c)
    guidance = c.model.options.get("evaluation_guidance_scale", 1.0)
    if type(guidance) not in (int, float) or not math.isfinite(guidance) or guidance < 1:
        raise ConfigError("evaluation_guidance_scale must be finite and >= 1")
    negative = c.model.options.get("evaluation_negative_prompt")
    if guidance != 1 and (mode != "multistep" or not isinstance(negative, str) or not negative.strip()):
        raise ConfigError("evaluation CFG requires multistep mode and an explicit negative prompt")


def training_schedule(c: Experiment) -> torch.Tensor:
    if c.model.options.get("rollout_mode") == "rcm":
        return trigflow_to_rf_schedule(
            c.sampling.options["sigma_max"], c.sampling.options["rollout_mid_angles"]
        )
    return hunyuan.training_schedule(c)


def evaluation_sampler(c: Experiment) -> EvaluationSampler | None:
    if c.model.options.get("rollout_mode") != "rcm":
        return None

    def sample(
        predict: VelocityPredictor, shape: tuple[int, ...], seed: int, device: torch.device
    ) -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
        endpoint = renoise_rollout(
            predict,
            noise,
            training_schedule(c).to(device),
            torch.arange(shape[0], device=device),
            steps=4,
            generator=generator,
            dtype=torch.float64,
        )
        return endpoint.detach().float().cpu()

    return sample


def training_inputs(
    c: Experiment, attempt: int, rank: int = 0
) -> tuple[torch.Tensor, list[int]] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if c.model.options.get("rollout_mode") == "rcm":
        noise, _, _ = wan.training_inputs(c, attempt, rank)
        seeds = [scoped_seed(c.seed, rank, attempt, f"rcm:{row}") for row in range(len(noise))]
        return noise, seeds
    source = hunyuan if c.model.options.get("rollout_mode") == "multistep" else wan
    return source.training_inputs(c, attempt, rank)


def collect_training(
    c: Experiment,
    parts: Components,
    predict: VelocityPredictor,
    plan: tuple[torch.Tensor, list[int]] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    sigmas: torch.Tensor,
    device: torch.device,
) -> Rollout:
    if c.model.options.get("rollout_mode") == "rcm":
        parts.adapter.transformer.eval()
        return collect_renoise(
            predict, plan[0], sigmas, seeds=plan[1], microbatch=c.sampling.microbatch, device=device
        )
    source = hunyuan if c.model.options.get("rollout_mode") == "multistep" else wan
    return source.collect_training(c, parts, predict, plan, sigmas, device)


@dataclass
class Components:
    adapter: WanT2VAdapter
    scorer: object
    pipe: WanPipeline
    refl_decode: object = None


def load_components(c: Experiment, device: torch.device) -> Components:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = c.model.options["allow_tf32"]
    adapter, pipe = wan_assets.load_t2v_models(c, device)
    parts = Components(adapter, load_reward(c), pipe)
    if c.algorithm.name == "refl":
        parts.refl_decode = refl_vjp.configure_wan_refl(adapter.vae, parts.scorer)
    return parts


def _predict(
    c: Experiment,
    parts: Components,
    rows: Sequence[Prompt],
    manifest: PromptDataset,
    repeats: int,
    device: torch.device,
    *,
    attempt: int = 0,
    rank: int = 0,
    evaluation: bool = False,
    output_dtype: torch.dtype = torch.float32,
) -> Policy:
    embeds = wan_assets.encode_prompts(
        parts.pipe, [row.text for row in rows], device=device
    ).repeat_interleave(repeats, 0)
    if c.algorithm.name == "pond":
        return conditioned_policy(parts.adapter, embeds)
    guidance = c.model.options.get("evaluation_guidance_scale", 1.0) if evaluation else 1.0
    negative = (
        wan_assets.encode_prompts(
            parts.pipe, [c.model.options["evaluation_negative_prompt"]] * len(rows), device=device
        ).repeat_interleave(repeats, 0)
        if guidance != 1
        else None
    )

    def predict(state: torch.Tensor, times: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        # rCM evaluation integrates in FP64; Wan inputs remain FP32 under autocast.
        state, times = state.float(), times.float()
        selected = WanT2VConditioning(embeds[indices.cpu()].to(device))
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"
        ):
            conditional = parts.adapter.predict_velocity(state, times, selected).to(output_dtype)
            if negative is None:
                return conditional
            unconditional = parts.adapter.predict_velocity(
                state, times, WanT2VConditioning(negative[indices.cpu()].to(device))
            ).to(output_dtype)
            return unconditional + guidance * (conditional - unconditional)

    return predict


def pond_family(c: Experiment) -> Family:
    if c.model.name == "wan_causal":
        return causal_family
    if c.model.options.get("rollout_mode") == "anyflow":
        return AnyFlowT2VFamily(c.model.options.get("anyflow_sampler", "renoise"))
    return FAMILY


def run(
    c: Experiment,
    *,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    if c.algorithm.name == "pond":
        return pond.run(
            c,
            pond_family(c),
            resume=resume,
            resume_rewind=resume_rewind,
            evaluate_only=evaluate_only,
        )
    return hunyuan.run(
        c,
        resume=resume,
        backend=sys.modules[__name__],
        resume_rewind=resume_rewind,
        evaluate_only=evaluate_only,
    )
