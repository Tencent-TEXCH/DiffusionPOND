"""Native distilled Wan I2V backend sharing the video training lifecycle with online FLUX or opt-in fixed reference images."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from visual_rl.backends import hunyuan
from visual_rl.backends.hunyuan_validation import VideoComponents
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.evaluation.wan_references import cached_reference, evaluation_reference_mode
from visual_rl.models import wan_assets
from visual_rl.models.hunyuan_assets import load_reward
from visual_rl.models.wan import WanAdapter, WanI2VConditioning
from visual_rl.models.wan_conditioning import load_fixed_reference, reference_mode
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training import refl_vjp, wan_video
from visual_rl.training.rollout import Rollout, VelocityPredictor
from visual_rl.training.update import BatchLoss

ASSET_KEYS = ("base_checkpoint", "base_revision", "reference_checkpoint", "reference_revision")
_shape = hunyuan._shape
EVALUATION_NOISE_DTYPE = torch.float32


def validate_config(c: Experiment) -> None:
    try:
        fixed = reference_mode(c.model.options) == "fixed_images"
        evaluation_reference_mode(c.model.options)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    required = ASSET_KEYS[:2] if fixed else ASSET_KEYS
    extra = list(required)
    if fixed:
        extra.extend(key for key in ASSET_KEYS[2:] if key in c.model.options)
    if "reference_mode" in c.model.options:
        extra.append("reference_mode")
    extra.extend(
        key for key in ("evaluation_reference_mode", "evaluation_reference_cache") if key in c.model.options
    )
    hunyuan.validate_config(c, model_name="wan_i2v_distilled", task="i2v", extra_model_keys=extra)
    if c.algorithm.name not in wan_video.ALGORITHMS:
        raise ConfigError("choose ART, NFT, Fast-SDE, Dance or final-step ReFL")
    if any(not isinstance(c.model.options[key], str) or not c.model.options[key].strip() for key in required):
        raise ConfigError("explicit Wan component and FLUX reference model identities required")
    if fixed:
        for key in ASSET_KEYS[2:]:
            value = c.model.options.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError("fixed Wan reference identities must be nonempty strings or null")
    if (
        (c.evaluation.height or c.sampling.height) != c.sampling.height
        or (c.evaluation.width or c.sampling.width) != c.sampling.width
    ):
        raise ConfigError("Wan reference conditioning currently requires equal train/eval geometry")
    validate_four_step(c)
    validate_positions(c)


def validate_four_step(c: Experiment) -> None:
    """Shared four-step distilled Wan sampler contract (I2V and T2V)."""
    if (
        c.sampling.steps != 4
        or c.sampling.options["shift"] != 5
        or c.evaluation.sampling_steps not in (None, 4)
        or c.evaluation.shift not in (None, 5)
    ):
        raise ConfigError("distilled Wan requires four steps, shift five, CFG off in train and eval")


def validate_positions(c: Experiment) -> None:
    """Accepted training positions and SDE noise of the four-step rollout algorithms."""
    pool = (
        [3]
        if c.algorithm.name == "refl"
        else list(range(4 if c.algorithm.name == "diffusionnft" else 3))
    )
    count = 1 if c.algorithm.name == "flow_grpo_fast" else len(pool)
    if (
        c.sampling.options["train_timestep_pool"] != pool
        or c.sampling.options["train_timestep_count"] != count
    ):
        raise ConfigError(
            "Wan uses all three ART/Dance positions, all four NFT positions, or one shared Fast position"
        )
    if c.algorithm.name in ("flow_grpo_fast", "dancegrpo"):
        expected = 0.8 if c.algorithm.name == "flow_grpo_fast" else 0.25
        if c.sampling.options["noise_level"] != expected:
            raise ConfigError("distilled Wan noise level differs from the accepted sampler")


@dataclass
class Components:
    adapter: WanAdapter
    scorer: object
    pipe: object
    flux: object
    refl_decode: object = None


def load_components(c: Experiment, device: torch.device) -> Components:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = c.model.options["allow_tf32"]
    adapter, pipe, flux = wan_assets.load_models(c, device)
    parts = Components(adapter, load_reward(c), pipe, flux)
    if c.algorithm.name == "refl":
        parts.refl_decode = refl_vjp.configure_wan_refl(adapter.vae, parts.scorer)
    return parts


def load_datasets(c: Experiment) -> tuple[PromptDataset, PromptDataset | None]:
    fixed = reference_mode(c.model.options) == "fixed_images"
    online_evaluation = evaluation_reference_mode(c.model.options) == "online_flux"
    assert c.data is not None
    data = PromptDataset.load(
        c.data.manifest, expected_sha256=c.data.sha256, task="i2v" if fixed else "t2v"
    )
    if fixed:
        # The generic I2V loader also accepts unpinned images; fixed training does not.
        with open(c.data.manifest, "rb") as stream:
            for row in data.rows:
                record = json.loads(stream.readline(1024 * 1024 + 1))
                if record.get("image_sha256") != row.image_sha256:
                    raise ValueError("Wan fixed training requires explicit image_sha256 for every row")
                load_fixed_reference(row.image, row.image_sha256)
    validation = (
        PromptDataset.load(
            c.evaluation.manifest,
            expected_sha256=c.evaluation.manifest_sha256,
            task="t2v" if online_evaluation else "i2v",
        )
        if c.evaluation.enabled
        else None
    )
    return data, validation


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
) -> VelocityPredictor:
    fixed = reference_mode(c.model.options) == "fixed_images"
    online_evaluation = evaluation and evaluation_reference_mode(c.model.options) == "online_flux"
    conditions: list[WanI2VConditioning] = []
    for index, row in enumerate(rows):
        stream = "flux" if index == 0 else f"flux:{index}"
        if online_evaluation:
            image = cached_reference(c, row, parts.flux, device)
        elif evaluation:
            if row.image is None:
                raise ValueError("Wan evaluation requires a fixed reference image")
            with Image.open(row.image) as source:
                image = source.convert("RGB")
        elif fixed:
            image = load_fixed_reference(row.image, row.image_sha256)
        else:
            image = wan_assets.generate_reference(
                parts.flux,
                row.text,
                height=c.sampling.height,
                width=c.sampling.width,
                device=device,
                seed=wan_video.scoped_seed(c.seed, rank, attempt, stream),
            )
        condition = wan_assets.condition_image(
            parts.pipe,
            row.text,
            image,
            height=c.sampling.height,
            width=c.sampling.width,
            frames=c.sampling.frames,
            device=device,
            seed=wan_video.scoped_seed(
                c.seed, rank, attempt, "image_vae" if index == 0 else f"image_vae:{index}"
            ),
            cfg=False,
        )
        conditions.append(condition)
    names = ("prompt_embeds", "image_embeds", "image_condition")
    tensors = {
        name: torch.cat([getattr(value, name) for value in conditions]).repeat_interleave(repeats, 0)
        for name in names
    }

    def predict(state: torch.Tensor, times: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        selected = WanI2VConditioning(
            **{key: value[indices.cpu()].to(device) for key, value in tensors.items()}
        )
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"
        ):
            return parts.adapter.predict_velocity(state, times, selected).float()

    return predict


def training_inputs(
    c: Experiment, attempt: int, rank: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return wan_video.inputs(
        algorithm=c.algorithm.name,
        seed=c.seed,
        rank=rank,
        attempt=attempt,
        prompts_per_rank=c.sampling.prompts_per_rollout,
        k=c.sampling.samples_per_prompt,
        latent_shape=_shape(c, 1)[1:],
    )


def collect_training(
    c: Experiment,
    parts: Components,
    predict: VelocityPredictor,
    plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    sigmas: torch.Tensor,
    device: torch.device,
) -> Rollout:
    parts.adapter.transformer.eval()
    return wan_video.collect(
        c.algorithm.name, predict, plan, sigmas, microbatch=c.sampling.microbatch, device=device
    )


def prepare_objective(
    c: Experiment,
    parts: Components,
    cache: Rollout,
    predict: VelocityPredictor,
    scores: ScoreResult,
    global_scores: ScoreResult,
    device: torch.device,
) -> tuple[BatchLoss, tuple[tuple[tuple[int, int], ...], ...]]:
    if c.algorithm.name in ("flow_grpo_fast", "dancegrpo"):
        result = wan_video.prepare_grpo(c, cache, predict, scores, global_scores, device)
    else:
        result = hunyuan.prepare_objective(c, parts, cache, predict, scores, global_scores, device)
    parts.adapter.transformer.eval()
    return result


@torch.no_grad()
def evaluation_endpoint(
    predict: VelocityPredictor,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    cpu: bool = True,
) -> torch.Tensor:
    """Euler ODE; offline evaluation may keep FP64 integration on the GPU."""
    state = noise.to(dtype=dtype)
    rows = torch.arange(len(noise), device=noise.device)
    for step in range(len(sigmas) - 1):
        velocity = predict(
            state.float(), sigmas[step].to(noise.device).expand(len(noise)), rows
        ).to(dtype)
        state = state + (sigmas[step + 1] - sigmas[step]).to(noise.device) * velocity
        if not torch.isfinite(state).all():
            raise ValueError("nonfinite Wan evaluation endpoint")
    return state.detach().cpu() if cpu else state.detach()


def score_videos(
    c: Experiment,
    parts: VideoComponents,
    endpoints: torch.Tensor,
    prompts: Sequence[str],
    directory: Path,
    device: torch.device,
    *,
    evaluation: bool = False,
    offload: bool = True,
) -> tuple[list[Path], ScoreResult]:
    return hunyuan.score_videos(
        c, parts, endpoints, prompts, directory, device,
        evaluation=evaluation, decode_bf16=False, offload=offload,
    )


def run(
    c: Experiment,
    *,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    return hunyuan.run(
        c,
        resume=resume,
        backend=sys.modules[__name__],
        resume_rewind=resume_rewind,
        evaluate_only=evaluate_only,
    )
