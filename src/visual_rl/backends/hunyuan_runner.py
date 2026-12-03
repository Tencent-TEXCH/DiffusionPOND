"""Single-device native video training loop shared by Hunyuan and Wan backends."""

from __future__ import annotations

import fcntl
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from visual_rl.backends.hunyuan_validation import (
    VideoBackend,
    VideoComponents,
    training_schedule,
    updates_per_rollout,
)
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import PromptDataset, PromptStream
from visual_rl.models.finetune import parameter_inventory
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training import video_nft, video_pairwise, video_refl
from visual_rl.training.checkpoint import load_checkpoint
from visual_rl.training.checkpoint_io import Stateful, atomic_json
from visual_rl.training.distributed import launch_identity
from visual_rl.training.no_signal import NoSignalGuard
from visual_rl.training.resume import prepare_resume_history
from visual_rl.training.runtime import (
    check_run_identity,
    publish_cost,
    restore_cost,
    reward_metrics,
)
from visual_rl.training.state import CostClock, Progress
from visual_rl.training.update import BatchLoss
from visual_rl.wandb_export import open_metrics


class HunyuanRunnerHooks(Protocol):
    """Module hooks on visual_rl.backends.hunyuan preserved for test monkeypatching."""

    def evaluate(
        self,
        c: Experiment,
        parts: VideoComponents,
        dataset: PromptDataset,
        step: int,
        root: Path,
        device: torch.device,
        *,
        backend: VideoBackend | None = None,
    ) -> dict[str, object]: ...
    def score_training_videos(
        self,
        backend: VideoBackend,
        c: Experiment,
        parts: VideoComponents,
        endpoints: torch.Tensor,
        prompts: Sequence[str],
        device: torch.device,
    ) -> ScoreResult: ...
    def save_checkpoint(
        self,
        directory: str | Path,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        progress: Progress,
        config_sha256: str,
        keep_last: int,
        stateful: Mapping[str, Stateful],
    ) -> Path: ...
    def accumulated_step(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        items: Sequence[int | tuple[int, int]],
        objective: BatchLoss,
        *,
        microbatch: int,
        denominator: int,
        max_grad_norm: float | None,
        require_nonzero_grad: bool = False,
    ) -> dict[str, object]: ...


def run_single(
    c: Experiment,
    *,
    backend: VideoBackend,
    hooks: HunyuanRunnerHooks,
    resume: Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    launch_identity("none")
    if torch.distributed.is_initialized():
        raise ConfigError("single-device video runner must not enter an existing process group")
    device = torch.device(c.runtime.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("CUDA unavailable")
    data, validation = backend.load_datasets(c)
    root = Path(c.runtime.output_dir)
    if resume is None:
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir():
        raise ConfigError("resume requires original output directory")
    with (root / ".owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            check_run_identity(c, root)
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)
        parts = backend.load_components(c, device)
        model = parts.adapter.trainable_module
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=c.training.learning_rate,
            betas=c.training.betas,
            eps=c.training.epsilon,
            weight_decay=c.training.weight_decay,
        )
        assert c.data is not None
        stream = PromptStream(data, seed=c.seed, shuffle=c.data.shuffle)
        nft = (
            video_nft.VideoNFTState(model, c.algorithm.options)
            if c.algorithm.name == "diffusionnft"
            else None
        )
        stateful: dict[str, Stateful] = {"prompts": stream, **(nft.stateful() if nft else {})}
        checkpoint = dict(
            model=model, optimizer=optimizer, config_sha256=c.fingerprint(), stateful=stateful
        )
        progress = load_checkpoint(resume, **checkpoint) if resume else Progress()
        if resume:
            if (
                progress.optimizer_steps % updates_per_rollout(c)
                or progress.optimizer_steps > c.training.max_updates
            ):
                raise ConfigError("resume must be at an in-budget completed rollout boundary")
            if evaluate_only:
                if validation is None:
                    raise ConfigError("checkpoint evaluation requires a validation manifest")
                return hooks.evaluate(
                    c, parts, validation, progress.optimizer_steps, root, device, backend=backend
                )
            prepare_resume_history(c, root, progress, receipt=resume, rewind=resume_rewind)
            restore_cost(c, root, progress)
            if (
                progress.optimizer_steps == c.training.max_updates
                and (root / "status.json").exists()
            ):
                return None
        else:
            atomic_json(root / "resolved-config.json", c.to_dict())
            atomic_json(
                root / "run.json",
                {
                    "kind": f"{c.model.name}_native_development",
                    "config_sha256": c.fingerprint(),
                    "parameters": parameter_inventory(model),
                    "device": str(device),
                    "data_sha256": data.sha256,
                },
            )
        clock = CostClock(progress, gpu_count=int(device.type == "cuda"))
        no_signal = NoSignalGuard(c.runtime.max_consecutive_no_signal_rollouts)
        sigmas = getattr(backend, "training_schedule", training_schedule)(c)
        if validation and not resume:
            hooks.evaluate(c, parts, validation, 0, root, device, backend=backend)
        with open_metrics(c, root) as log:
            while progress.optimizer_steps < c.training.max_updates:
                with clock.training_phase():
                    progress.attempts += 1
                    rows = stream.take(c.sampling.prompts_per_rollout)
                    k = c.sampling.samples_per_prompt
                    prompts = [row.text for row in rows for _ in range(k)]
                    predict = backend._predict(
                        c, parts, rows, c.data.manifest, k, device, attempt=progress.attempts
                    )
                    plan = backend.training_inputs(c, progress.attempts)
                    if nft:
                        with nft.use_old():
                            cache = backend.collect_training(c, parts, predict, plan, sigmas, device)
                    else:
                        cache = backend.collect_training(c, parts, predict, plan, sigmas, device)
                    scores = hooks.score_training_videos(
                        backend, c, parts, cache.endpoints, prompts, device
                    )
                    extra_metrics: dict[str, object] = {}
                    if nft:
                        objective = video_nft.prepare_objective(
                            c, cache, predict, scores, scores, device, attempt=progress.attempts
                        )
                        with nft.use_old():
                            video_nft.predict_old(objective, c.training.microbatch)
                        windows = (tuple(range(len(objective.states))),)
                    elif c.algorithm.name == "refl":
                        objective, windows, extra_metrics = video_refl.prepare_objective(
                            c, parts, cache, predict, prompts, device
                        )
                    elif video_pairwise.enabled(c):
                        parts.adapter.transformer.train()
                        feedback = video_pairwise.prepare(c, cache, scores, attempt=progress.attempts)
                        objective, windows, extra_metrics = video_pairwise.finalize(
                            c,
                            cache,
                            predict,
                            feedback,
                            video_pairwise.activity(feedback, device),
                            device,
                        )
                        if objective is None:
                            metrics = {
                                **reward_metrics(scores, "train"),
                                **extra_metrics,
                                **clock.metrics(),
                            }
                            log.write(json.dumps(metrics, allow_nan=False, sort_keys=True) + "\n")
                            log.flush()
                            publish_cost(c, root, clock)
                            del feedback, cache
                            no_signal.skipped()
                            continue
                    else:
                        objective, windows = backend.prepare_objective(
                            c, parts, cache, predict, scores, scores, device
                        )
                        if c.algorithm.name == "diffusionart" and not objective.has_training_signal:
                            metrics = {
                                **reward_metrics(scores, "train"),
                                **clock.metrics(),
                                "system/skipped_zero_guidance": 1,
                            }
                            log.write(json.dumps(metrics, allow_nan=False, sort_keys=True) + "\n")
                            log.flush()
                            publish_cost(c, root, clock)
                            no_signal.skipped()
                            continue
                    for items in windows:
                        metrics = hooks.accumulated_step(
                            model,
                            optimizer,
                            items,
                            objective,
                            microbatch=c.training.microbatch,
                            denominator=len(items),
                            max_grad_norm=c.training.grad_clip,
                            require_nonzero_grad=c.algorithm.name == "refl",
                        )
                        progress.optimizer_steps += 1
                        no_signal.updated()
                        if nft:
                            metrics.update(nft.after_update(progress.optimizer_steps))
                        if progress.optimizer_steps % updates_per_rollout(c) == 0:
                            progress.completed_rollouts += 1
                        metrics.update(reward_metrics(scores, "train"))
                        metrics.update(extra_metrics)
                        metrics.update(clock.metrics())
                        log.write(json.dumps(metrics, allow_nan=False, sort_keys=True) + "\n")
                        log.flush()
                step = progress.optimizer_steps
                if validation and c.evaluation.due(step, c.training.max_updates):
                    hooks.evaluate(c, parts, validation, step, root, device, backend=backend)
                if c.runtime.checkpoint_due(step, c.training.max_updates):
                    clock.tick()
                    hooks.save_checkpoint(
                        root / "checkpoints",
                        progress=progress,
                        keep_last=c.runtime.checkpoint_keep,
                        **checkpoint,
                    )
                publish_cost(c, root, clock)
        publish_cost(c, root, clock)
        atomic_json(
            root / "status.json",
            {
                "status": "completed",
                "kind": f"{c.model.name}_native_development",
                "config_sha256": c.fingerprint(),
                **progress.state_dict(),
            },
        )
    return None
