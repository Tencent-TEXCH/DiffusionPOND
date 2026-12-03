"""Native Hunyuan T2V training, scoring, evaluation, and full local resume using cached conditioning and shared FSDP dispatch."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from visual_rl.algorithms.covariance import art_scalar_covariance
from visual_rl.backends import hunyuan_fsdp
from visual_rl.backends.hunyuan_runner import run_single
from visual_rl.backends.hunyuan_validation import (
    VideoBackend,
    VideoCache,
    VideoComponents,
    _shape,
    default_score_training_videos,
    training_schedule,
    updates_per_rollout,
    validate_config,
)
from visual_rl.config import Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.evaluation.manifest import SampleRecord
from visual_rl.evaluation.report import publish_evaluation
from visual_rl.evaluation.video import submit_video
from visual_rl.models.hunyuan import HunyuanVideoConditioning
from visual_rl.models.hunyuan_assets import cached_conditioning, load_adapter, load_reward
from visual_rl.rewards.scalar import ScoreResult, weighted_score
from visual_rl.sampling import shifted_schedule
from visual_rl.training import video_grpo, video_nft
from visual_rl.training.checkpoint import save_checkpoint
from visual_rl.training.objectives import ARTObjective, disjoint_windows
from visual_rl.training.refl_vjp import configure_hunyuan_vae, configure_video_reward
from visual_rl.training.resume import prepare_resume_config, validate_resume_request
from visual_rl.training.rollout import Rollout, VelocityPredictor, collect_rollout
from visual_rl.training.update import BatchLoss, accumulated_step
from visual_rl.training.video_grpo import ALGORITHMS as VIDEO_GRPO

# Initial evaluation noise of the default (non-sampler) endpoint; backends may override.
EVALUATION_NOISE_DTYPE = torch.bfloat16


@dataclass
class Components:
    adapter: object
    scorer: object


def load_datasets(c: Experiment) -> tuple[PromptDataset, PromptDataset | None]:
    assert c.data is not None
    data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2v")
    validation = (
        PromptDataset.load(
            c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2v"
        )
        if c.evaluation.enabled
        else None
    )
    return data, validation


def load_components(c: Experiment, device: torch.device) -> Components:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = c.model.options["allow_tf32"]
    parts = Components(load_adapter(c, device), load_reward(c))
    if c.algorithm.name == "refl":
        configure_hunyuan_vae(parts.adapter.vae)
        configure_video_reward(parts.scorer)
    return parts


@torch.no_grad()
def evaluation_endpoint(
    predict: VelocityPredictor, noise: torch.Tensor, sigmas: torch.Tensor
) -> torch.Tensor:
    """Native public evaluation: BF16 recurrence, final FP32 predicted x0."""
    state = noise
    rows = torch.arange(len(noise), device=noise.device)
    for step in range(len(sigmas) - 1):
        sigma = sigmas[step].to(noise.device)
        velocity = predict(state, sigma.expand(len(noise)), rows).float()
        endpoint = state.float() - sigma * velocity
        state = (
            state.float() + (sigmas[step + 1] - sigmas[step]).to(noise.device) * velocity
        ).to(torch.bfloat16)
        if not torch.isfinite(endpoint).all():
            raise ValueError("nonfinite Hunyuan evaluation endpoint")
    return endpoint.detach().cpu()


def _predict(
    c: Experiment,
    parts: Components,
    rows: Sequence[Prompt],
    manifest: str | Path | None,
    repeats: int,
    device: torch.device,
    *,
    attempt: int = 0,
    rank: int = 0,
    evaluation: bool = False,
) -> VelocityPredictor:
    assert manifest is not None
    embed, mask = cached_conditioning(rows, manifest)
    embed, mask = embed.repeat_interleave(repeats, 0), mask.repeat_interleave(repeats, 0)

    def predict(state: torch.Tensor, times: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        cpu_indices = indices.cpu()
        condition = HunyuanVideoConditioning(
            embed[cpu_indices].to(device), mask[cpu_indices].to(device)
        )
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=c.training.precision == "bf16"
        ):
            return parts.adapter.predict_velocity(state, times, condition)

    return predict


def _rollout_inputs(c: Experiment, attempt: int, rank: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(
        (c.seed + 1_000_003 * attempt + 10_007 * rank) % (2**63 - 1)
    )
    rows = c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt
    noise = torch.randn(
        _shape(c, rows),
        generator=generator,
        dtype=torch.bfloat16
        if c.training.precision == "bf16" and c.model.name != "wan_t2v"
        else torch.float32,
    )
    pool = torch.tensor(c.sampling.options["train_timestep_pool"])
    selected = torch.stack(
        [
            pool[
                torch.randperm(len(pool), generator=generator)[
                    : c.sampling.options["train_timestep_count"]
                ]
            ]
            for _ in range(rows)
        ]
    )
    return noise, selected


def training_inputs(
    c: Experiment, attempt: int, rank: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if c.algorithm.name in VIDEO_GRPO:
        return video_grpo.inputs(
            c,
            _shape(c, c.sampling.prompts_per_rollout * c.sampling.samples_per_prompt),
            attempt=attempt,
            rank=rank,
        )
    noise, selected = _rollout_inputs(c, attempt, rank)
    return noise, selected, None


def collect_training(
    c: Experiment,
    parts: Components,
    predict: VelocityPredictor,
    plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    sigmas: torch.Tensor,
    device: torch.device,
) -> VideoCache:
    parts.adapter.transformer.eval()
    if c.algorithm.name in VIDEO_GRPO:
        return video_grpo.collect(c, predict, plan, sigmas, device)
    if c.algorithm.name == "diffusionnft":
        return video_nft.collect(
            predict, plan, sigmas, microbatch=c.sampling.microbatch, device=device
        )
    noise, selected, _ = plan
    return collect_rollout(
        predict,
        noise.to(device),
        sigmas,
        selected=selected[0].tolist(),
        row_selected=selected,
        microbatch=c.sampling.microbatch,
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
    parts.adapter.transformer.train(c.algorithm.name != "flow_grpo_fast")
    if c.algorithm.name in VIDEO_GRPO:
        return video_grpo.prepare_objective(c, cache, predict, scores, global_scores, device)
    k = c.sampling.samples_per_prompt
    count = len(cache.endpoints)
    groups = torch.arange(count) // k
    covariance = art_scalar_covariance(
        cache.endpoints,
        scores.weighted,
        groups,
        count // k,
        **{"zero_signal_mode": "exact", **c.algorithm.options["covariance"]},
    )
    anchors = (
        ~covariance["group_active"][groups]
        if c.algorithm.options["restore_zero_signal"]
        else torch.zeros(count, dtype=torch.bool)
    )
    objective = ARTObjective(
        cache,
        predict,
        covariance["group_directions"][groups],
        covariance["group_guidance_magnitudes"][groups],
        anchors,
        device,
        options=c.algorithm.options["loss"],
        reconstruct_old_from_mean=True,
    )
    return objective, disjoint_windows(count, len(cache.selected))


def score_videos(
    c: Experiment,
    parts: Components,
    endpoints: torch.Tensor,
    prompts: Sequence[str],
    directory: Path,
    device: torch.device,
    *,
    evaluation: bool = False,
    decode_bf16: bool = True,
    offload: bool = True,
) -> tuple[list[Path], ScoreResult]:
    """Decode on GPU while FFmpeg encodes earlier videos on worker threads."""
    directory.mkdir(parents=True, exist_ok=False)
    vae = parts.adapter.vae
    with ThreadPoolExecutor(max_workers=4) as encoder:
        try:
            vae.to(device).eval()
            encodes = [
                submit_video(
                    c, parts, endpoint, directory / f"{index:06d}.mp4", device, encoder,
                    evaluation=evaluation, offload=offload, decode_bf16=decode_bf16,
                )
                for index, endpoint in enumerate(endpoints)
            ]
        finally:
            if offload:
                vae.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        paths = [future.result() for future in encodes]
    try:
        parts.scorer.to(device).eval()
        scores = parts.scorer.score_paths(paths, prompts)
    finally:
        if offload:
            parts.scorer.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return paths, scores


@torch.no_grad()
def evaluate(
    c: Experiment,
    parts: VideoComponents,
    dataset: PromptDataset,
    step: int,
    root: Path,
    device: torch.device,
    *,
    backend: VideoBackend | None = None,
) -> dict[str, object]:
    resolved_backend = sys.modules[__name__] if backend is None else backend
    parts.adapter.transformer.eval()
    directory = root / "evaluation" / f"step-{step:09d}" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    samples: list[SampleRecord] = []
    steps = c.evaluation.sampling_steps or c.sampling.steps
    sampler = getattr(resolved_backend, "evaluation_sampler", lambda _cfg: None)(c)
    sigmas = (
        shifted_schedule(steps, c.evaluation.shift or c.sampling.options["shift"])
        if sampler is None
        else None
    )
    shape = resolved_backend._shape(c, 1, evaluation=True)
    for index, row in enumerate(dataset.rows):
        seed = (c.seed if c.evaluation.seed is None else c.evaluation.seed) + index
        predict = resolved_backend._predict(
            c, parts, [row], c.evaluation.manifest, 1, device, evaluation=True
        )
        if sampler is None:
            assert sigmas is not None
            noise = torch.randn(
                shape, generator=torch.Generator().manual_seed(seed),
                dtype=resolved_backend.EVALUATION_NOISE_DTYPE,
            )
            endpoints = resolved_backend.evaluation_endpoint(predict, noise.to(device), sigmas)
        else:
            endpoints = sampler(predict, shape, seed, device)
        paths, scores = resolved_backend.score_videos(
            c, parts, endpoints, [row.text], directory / f"sample-{index:06d}", device, evaluation=True
        )
        score = weighted_score(
            {key: float(value[0]) for key, value in scores.raw.items()},
            scores.weights, space=scores.space, normalization=scores.normalization,
        )
        samples.append(
            SampleRecord.from_file(
                media_root=root, path=paths[0].relative_to(root).as_posix(),
                sample_id=row.sample_id, prompt=row.text, seed=seed, optimizer_step=step,
                framecount=c.sampling.frames, fps=c.sampling.fps, scores=score,
            )
        )
    return publish_evaluation(c, dataset, step, root, directory, samples)


def score_training_videos(
    backend: VideoBackend,
    c: Experiment,
    parts: VideoComponents,
    endpoints: torch.Tensor,
    prompts: Sequence[str],
    device: torch.device,
) -> ScoreResult:
    """MP4 transport is temporary local scratch (TMPDIR); only evaluation media is retained."""
    return default_score_training_videos(backend, c, parts, endpoints, prompts, device)


def run(
    c: Experiment,
    *,
    resume: str | Path | None = None,
    backend: VideoBackend | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    c, resume_path = prepare_resume_config(c, resume)
    validate_resume_request(resume_path, resume_rewind, evaluate_only)
    resolved_backend = sys.modules[__name__] if backend is None else backend
    resolved_backend.validate_config(c)
    if c.runtime.distributed == "fsdp":
        return hunyuan_fsdp.run(
            c, resume=resume_path, backend=resolved_backend,
            resume_rewind=resume_rewind, evaluate_only=evaluate_only,
            score_videos_fn=score_training_videos,
        )
    return run_single(
        c, backend=resolved_backend, hooks=sys.modules[__name__],
        resume=resume_path, resume_rewind=resume_rewind, evaluate_only=evaluate_only,
    )


__all__ = [
    "Components", "EVALUATION_NOISE_DTYPE", "_predict", "_rollout_inputs", "_shape",
    "accumulated_step", "collect_training", "evaluate", "evaluation_endpoint",
    "load_components", "load_datasets", "prepare_objective", "publish_evaluation",
    "run", "save_checkpoint", "score_training_videos", "score_videos",
    "training_inputs", "training_schedule", "updates_per_rollout", "validate_config",
]
