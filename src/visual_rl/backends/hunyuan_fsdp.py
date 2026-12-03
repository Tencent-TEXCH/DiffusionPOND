"""Full-shard Hunyuan training with collective-safe sampling/evaluation."""

from __future__ import annotations

import fcntl
import json
import os
import random
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from visual_rl.backends.hunyuan_fsdp_ops import (
    EvaluationSampler,
    PredictFactory,
    evaluate_fsdp,
    prepare_fsdp_objective,
)
from visual_rl.backends.hunyuan_validation import (
    TrainingVideoScorer,
    VideoBackend,
    VideoComponents,
    default_score_training_videos,
    training_schedule,
    updates_per_rollout,
)
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import Prompt, PromptDataset, PromptStream
from visual_rl.models.finetune import parameter_inventory
from visual_rl.models.wan_optimizations import compile_blocks
from visual_rl.schema.wan import activation_checkpoint_policy
from visual_rl.training import video_nft
from visual_rl.training.checkpoint_io import Stateful, atomic_json
from visual_rl.training.distributed import DistributedSession, distributed_session, launch_identity
from visual_rl.training.fsdp_checkpoint import load_fsdp_checkpoint, save_fsdp_checkpoint
from visual_rl.training.no_signal import NoSignalGuard
from visual_rl.training.resume import (
    prepare_resume_config,
    prepare_resume_history,
    validate_resume_request,
)
from visual_rl.training.rollout import VelocityPredictor
from visual_rl.training.runtime import (
    check_run_identity,
    distributed_cost,
    gather_scores,
    publish_distributed_cost,
    restore_cost,
    reward_metrics,
)
from visual_rl.training.sharding import wrap_video_policy
from visual_rl.training.state import CostClock, Progress
from visual_rl.training.update import accumulated_step
from visual_rl.wandb_export import open_metrics


def wrap_policy(c: Experiment, parts: VideoComponents, session: DistributedSession) -> torch.nn.Module:
    if c.model.name in ("wan_i2v_distilled", "wan_t2v"):
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock

        policy = activation_checkpoint_policy(c.model.options)
        return wrap_video_policy(
            parts.adapter.trainable_module,
            device=session.device,
            block_types=(WanTransformerBlock,),
            activation_checkpointing=policy != "none",
            reshard_after_forward=c.model.options.get("fsdp_reshard_after_forward", True),
            checkpoint_policy="block" if policy == "none" else policy,
            compile_fn=compile_blocks if c.model.options.get("compile", False) else None,
        )
    from fastvideo.models.hunyuan_hf.modeling_hunyuan import (
        HunyuanVideoSingleTransformerBlock,
        HunyuanVideoTransformerBlock,
    )

    return wrap_video_policy(
        parts.adapter.trainable_module,
        device=session.device,
        block_types=(HunyuanVideoSingleTransformerBlock, HunyuanVideoTransformerBlock),
        activation_checkpointing=c.model.options["gradient_checkpointing"],
    )


@torch.no_grad()
def evaluate(
    session: DistributedSession,
    c: Experiment,
    parts: VideoComponents,
    dataset: PromptDataset,
    step: int,
    root: Path,
    *,
    backend: VideoBackend,
    sampler: EvaluationSampler | None = None,
    policy: PredictFactory | None = None,
) -> None:
    evaluate_fsdp(
        session, c, parts, dataset, step, root, backend=backend, sampler=sampler, policy=policy
    )


def run(
    c: Experiment,
    *,
    backend: VideoBackend,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
    score_videos_fn: TrainingVideoScorer = default_score_training_videos,
) -> None:
    c, resume_path = prepare_resume_config(c, resume)
    validate_resume_request(resume_path, resume_rewind, evaluate_only)
    backend.validate_config(c)
    identity = launch_identity("fsdp")
    if identity.world_size < 2:
        raise ConfigError(
            "full-shard video training requires at least two ranks; use distributed=none for one device"
        )
    p = identity.local_prompt_count(c.sampling.prompts_per_rollout)
    k = c.sampling.samples_per_prompt
    if p * k % updates_per_rollout(c):
        raise ConfigError("local row count must divide by the number of update windows")
    timeout = float(os.environ.get("VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS", "300"))
    with distributed_session("fsdp", device=c.runtime.device, timeout_seconds=timeout) as session:
        session.require_same_digest(c.execution_fingerprint())
        session.agree(
            {
                "resume": None if resume_path is None else str(Path(resume_path).absolute()),
                "rewind": resume_rewind,
                "evaluate_only": evaluate_only,
            }
        )
        _run(
            session, c, p, k, resume_path,
            backend=backend, resume_rewind=resume_rewind,
            evaluate_only=evaluate_only, score_videos_fn=score_videos_fn,
        )


def _run(
    session: DistributedSession,
    c: Experiment,
    p: int,
    k: int,
    resume: Path | None,
    *,
    backend: VideoBackend,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
    score_videos_fn: TrainingVideoScorer = default_score_training_videos,
) -> None:
    rank, world = session.identity.rank, session.identity.world_size
    root = Path(c.runtime.output_dir)

    data, validation = session.local("data validation", lambda: backend.load_datasets(c))
    with ExitStack() as resources:

        def acquire() -> None:
            if resume is None:
                root.mkdir(parents=True, exist_ok=False)
            elif not root.is_dir():
                raise ConfigError("resume requires original output directory")
            lock = resources.enter_context((root / ".owner.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume:
                check_run_identity(c, root)

        session.primary("output ownership", acquire)
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)
        parts = session.local(
            "component loading", lambda: backend.load_components(c, session.device)
        )
        inventory = session.local(
            "parameter inventory", lambda: parameter_inventory(parts.adapter.trainable_module)
        )
        session.agree(inventory)
        # Constructor and all model forwards contain collectives. Never wrap
        # them in a local-error all_reduce that could mismatch a peer's forward.
        model = wrap_policy(c, parts, session)
        parts.adapter.transformer = model
        optimizer = torch.optim.AdamW(
            (param for param in model.parameters() if param.requires_grad),
            lr=c.training.learning_rate,
            betas=c.training.betas,
            eps=c.training.epsilon,
            weight_decay=c.training.weight_decay,
        )
        torch.manual_seed(c.seed + rank)
        random.seed(c.seed + rank)
        np.random.seed((c.seed + rank) % 2**32)
        assert c.data is not None
        stream = PromptStream(data, seed=c.seed, shuffle=c.data.shuffle)
        nft = (
            session.local(
                "NFT shadow creation",
                lambda: video_nft.VideoNFTState(model, c.algorithm.options),
            )
            if c.algorithm.name == "diffusionnft"
            else None
        )
        stateful: dict[str, Stateful] = {"prompts": stream, **(nft.stateful() if nft else {})}
        checkpoint = dict(
            model=model, optimizer=optimizer, config_sha256=c.fingerprint(), stateful=stateful
        )
        progress = load_fsdp_checkpoint(resume, **checkpoint) if resume else Progress()
        if resume:

            def validate_resume() -> None:
                if (
                    progress.optimizer_steps % updates_per_rollout(c)
                    or progress.optimizer_steps > c.training.max_updates
                ):
                    raise ConfigError("resume requires an in-budget completed rollout boundary")

            session.local("resume boundary", validate_resume)
            if evaluate_only:
                if validation is None:
                    raise ConfigError("checkpoint evaluation requires a validation manifest")
                evaluate(
                    session, c, parts, validation, progress.optimizer_steps, root, backend=backend
                )
                return
            session.primary(
                "resume history rollback",
                lambda: prepare_resume_history(
                    c, root, progress, receipt=resume, rewind=resume_rewind
                ),
            )
            session.local("resume cost", lambda: restore_cost(c, root, progress))
            done = session.local(
                "resume completion",
                lambda: progress.optimizer_steps == c.training.max_updates
                and (root / "status.json").exists(),
            )
            session.agree(done)
            if done:
                return
        else:

            def publish_run() -> None:
                atomic_json(root / "resolved-config.json", c.to_dict())
                atomic_json(
                    root / "run.json",
                    {
                        "kind": f"{c.model.name}_native_development",
                        "config_sha256": c.fingerprint(),
                        "parameters": inventory,
                        "device": str(session.device),
                        "data_sha256": data.sha256,
                        "dp_world_size": world,
                        "local_prompts": p,
                        "samples_per_prompt": k,
                        "strategy": "fsdp2_fp32_masters",
                        "ordering": "global-prompt-stream/rank-local-seed-and-disjoint-windows-v1",
                    },
                )

            session.primary("run identity", publish_run)
        clock = CostClock(progress, gpu_count=world if session.device.type == "cuda" else 0)
        no_signal = NoSignalGuard(c.runtime.max_consecutive_no_signal_rollouts)
        local_config = replace(c, sampling=replace(c.sampling, prompts_per_rollout=p))
        sigmas = getattr(backend, "training_schedule", training_schedule)(c)
        log = session.primary("metrics open", lambda: resources.enter_context(open_metrics(c, root)))
        if validation and not resume:
            evaluate(session, c, parts, validation, 0, root, backend=backend)
        while progress.optimizer_steps < c.training.max_updates:
            with clock.training_phase():
                progress.attempts += 1

                def prepare_rollout() -> tuple[
                    list[Prompt],
                    VelocityPredictor,
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
                ]:
                    rows = stream.take(c.sampling.prompts_per_rollout)[rank * p : (rank + 1) * p]
                    predict = backend._predict(
                        c, parts, rows, c.data.manifest, k, session.device,
                        attempt=progress.attempts, rank=rank,
                    )
                    return rows, predict, backend.training_inputs(local_config, progress.attempts, rank)

                rows, predict, plan = session.local("rollout conditioning", prepare_rollout)
                if nft:
                    with nft.use_old(session):
                        cache = backend.collect_training(c, parts, predict, plan, sigmas, session.device)
                else:
                    cache = backend.collect_training(c, parts, predict, plan, sigmas, session.device)
                scores = session.local(
                    "rollout decode/scoring",
                    lambda: score_videos_fn(
                        backend, c, parts, cache.endpoints,
                        [row.text for row in rows for _ in range(k)], session.device,
                    ),
                )
                global_scores = gather_scores(session, scores)
                loss_fn, windows, extra_metrics, skip_reason = prepare_fsdp_objective(
                    session, c, backend, parts, cache, predict, rows, scores, global_scores,
                    nft=nft, attempt=progress.attempts, p=p,
                )
                if loss_fn is None:
                    metrics = {
                        **reward_metrics(global_scores, "train"),
                        **extra_metrics,
                        **distributed_cost(session, clock),
                    }
                    session.primary(
                        skip_reason or "inactive rollout publication",
                        lambda: (log.write(json.dumps(metrics, allow_nan=False, sort_keys=True) + "\n"), log.flush()),
                    )
                    publish_distributed_cost(session, c, root, clock)
                    del cache
                    no_signal.skipped(warn=rank == 0)
                    continue
                for items in windows:
                    metrics = accumulated_step(
                        model, optimizer, items, loss_fn,
                        microbatch=c.training.microbatch, denominator=len(items),
                        max_grad_norm=c.training.grad_clip, require_nonzero_grad=c.algorithm.name == "refl",
                    )
                    progress.optimizer_steps += 1
                    no_signal.updated()
                    if nft:
                        metrics.update(
                            session.local("NFT shadow refresh", lambda: nft.after_update(progress.optimizer_steps))
                        )
                    if progress.optimizer_steps % updates_per_rollout(c) == 0:
                        progress.completed_rollouts += 1
                    metrics.update(reward_metrics(global_scores, "train"))
                    metrics.update(extra_metrics)
                    metrics.update(distributed_cost(session, clock))
                    session.primary(
                        "metrics publication",
                        lambda: (log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n"), log.flush()),
                    )
            step = progress.optimizer_steps
            if validation and c.evaluation.due(step, c.training.max_updates):
                evaluate(session, c, parts, validation, step, root, backend=backend)
            if c.runtime.checkpoint_due(step, c.training.max_updates):
                clock.tick()
                save_fsdp_checkpoint(
                    root / "checkpoints",
                    progress=progress,
                    keep_last=c.runtime.checkpoint_keep,
                    **checkpoint,
                )
            publish_distributed_cost(session, c, root, clock)
        state = publish_distributed_cost(session, c, root, clock)
        session.primary(
            "completion",
            lambda: atomic_json(
                root / "status.json",
                {
                    "status": "completed",
                    "kind": f"{c.model.name}_native_development",
                    "config_sha256": c.fingerprint(),
                    **state,
                },
            ),
        )
