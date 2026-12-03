"""Distributed training lifecycle, checkpointing, and metric publication for POND."""

from __future__ import annotations

import fcntl
import json
import os
import random
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Protocol, TextIO

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from visual_rl.config import ConfigError, Experiment, validate_replay_request
from visual_rl.data import PromptDataset, PromptStream
from visual_rl.models.finetune import parameter_inventory
from visual_rl.training.checkpoint_io import Stateful, atomic_json
from visual_rl.training.distributed import DistributedSession, distributed_session, launch_identity
from visual_rl.training.distributed_checkpoint import load_ddp_checkpoint, save_ddp_checkpoint
from visual_rl.training.fsdp_checkpoint import load_fsdp_checkpoint, save_fsdp_checkpoint
from visual_rl.training.fsdp_shadow import FSDPPolicyShadow
from visual_rl.training.image_contracts import tf32_policy
from visual_rl.training.pond.family import Components, Family, Shadow, _EvaluationWeights
from visual_rl.training.pond.loop import _finish_online, _step
from visual_rl.training.pond.options import fail_if, options
from visual_rl.training.pond.state import Context
from visual_rl.training.resume import (
    prepare_resume_config,
    prepare_resume_history,
    validate_resume_request,
)
from visual_rl.training.runtime import (
    check_run_identity,
    distributed_cost,
    publish_distributed_cost,
    restore_cost,
)
from visual_rl.training.state import CostClock, PolicyShadow, Progress
from visual_rl.wandb_export import open_metrics


class CheckpointLoader(Protocol):
    """Coordinated distributed checkpoint loader returning restored progress."""

    def __call__(
        self,
        receipt: str | Path,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        config_sha256: str,
        stateful: dict[str, Stateful] | None = None,
        replicated_stateful: dict[str, Stateful] | None = None,
        distributed_stateful: dict[str, Stateful] | None = None,
        generators: dict[str, torch.Generator] | None = None,
    ) -> Progress: ...


class CheckpointSaver(Protocol):
    """Coordinated distributed checkpoint writer returning the manifest path."""

    def __call__(
        self,
        root: str | Path,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        progress: Progress,
        config_sha256: str,
        stateful: dict[str, Stateful] | None = None,
        replicated_stateful: dict[str, Stateful] | None = None,
        distributed_stateful: dict[str, Stateful] | None = None,
        generators: dict[str, torch.Generator] | None = None,
        keep_last: int | None = None,
    ) -> Path: ...


def run(
    c: Experiment,
    family: Family,
    *,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> None:
    validate_replay_request(c, resume)
    c, resume = prepare_resume_config(c, resume)
    validate_resume_request(resume, resume_rewind, evaluate_only)
    family.validate(c)
    p = launch_identity(c.runtime.distributed).local_prompt_count(c.sampling.prompts_per_rollout)
    timeout = float(os.environ.get("VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS", "1800"))
    with distributed_session(
        c.runtime.distributed, device=c.runtime.device, timeout_seconds=timeout
    ) as session:
        session.require_same_digest(c.execution_fingerprint())
        session.agree(
            {
                "resume": None if resume is None else str(Path(resume).absolute()),
                "rewind": resume_rewind,
                "evaluate_only": evaluate_only,
            }
        )
        _run(
            session,
            c,
            p,
            resume,
            family,
            resume_rewind=resume_rewind,
            evaluate_only=evaluate_only,
        )


def _run(
    session: DistributedSession,
    c: Experiment,
    p: int,
    resume: str | Path | None,
    family: Family,
    *,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> None:
    a, rank, world, device = (
        options(c),
        session.identity.rank,
        session.identity.world_size,
        session.device,
    )
    root = Path(c.runtime.output_dir)

    def datasets() -> list[PromptDataset | None]:
        loaded: list[PromptDataset | None] = [
            PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task=family.task),
            PromptDataset.load(
                c.evaluation.manifest,
                expected_sha256=c.evaluation.manifest_sha256,
                task=family.task,
            )
            if c.evaluation.enabled
            else None,
        ]
        for dataset in loaded:
            if dataset is not None:
                family.check_prompts(c, dataset)
        return loaded

    data, validation = session.local("data validation", datasets)
    assert data is not None
    with ExitStack() as resources:
        def acquire() -> None:
            if resume is None:
                root.mkdir(parents=True, exist_ok=False)
            elif not root.is_dir():
                raise ConfigError("resume requires the original output directory")
            fcntl.flock(
                resources.enter_context((root / ".owner.lock").open("a")),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
            if resume:
                check_run_identity(c, root)

        session.primary("output ownership", acquire)
        resources.enter_context(tf32_policy(c.training.allow_tf32))
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)
        parts = session.local("component loading", lambda: family.load(c, device))
        for module in parts.scorer.modules():
            if callable(getattr(module, "close", None)):
                resources.callback(module.close)
        raw = parts.adapter.trainable_module
        sharded = c.runtime.distributed == "fsdp"
        wrapped, shadow, optimizer, load_checkpoint, save_checkpoint = _distribute(
            session, c, family, parts
        )
        torch.manual_seed(c.seed + rank)
        random.seed(c.seed + rank)
        np.random.seed((c.seed + rank) % 2**32)
        generator = torch.Generator(device=device).manual_seed(c.seed + rank)
        stream = PromptStream(data, seed=c.seed, shuffle=c.data.shuffle)
        checkpoint_args: dict[str, object] = {
            "model": wrapped,
            "optimizer": optimizer,
            "config_sha256": c.fingerprint(),
            "stateful": {"prompts": stream},
            "generators": {"sampling": generator},
        }
        if sharded:
            checkpoint_args["stateful"]["ema"] = shadow
            checkpoint_args["distributed_stateful"] = {"scores": parts.scores}
        else:
            checkpoint_args["replicated_stateful"] = {"ema": shadow, "scores": parts.scores}
        eval_weights = _EvaluationWeights(shadow, a.evaluation_weights == "ema")
        progress = Progress()
        if resume:
            progress = load_checkpoint(resume, **checkpoint_args)
            if evaluate_only:
                fail_if(validation is None, "checkpoint evaluation requires a validation manifest")
                assert validation is not None
                family.evaluate(
                    session, c, parts, wrapped, validation, progress.optimizer_steps, root, eval_weights
                )
                return
            session.primary(
                "resume history rollback",
                lambda: prepare_resume_history(c, root, progress, receipt=resume, rewind=resume_rewind),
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
                        "algorithm": "pond",
                        "strategy": "fsdp2_fp32_masters" if sharded else "ddp",
                        "generator_replay_noise_strategy": a.generator_replay_noise_strategy,
                        "generator_replay_version": 3 if c.model.name == "wan_causal" else 2,
                        "config_sha256": c.fingerprint(),
                        "parameters": parameter_inventory(raw),
                        "score_parameters": {
                            n: sum(param.numel() for param in g)
                            for n, g in parts.scores.parameters.items()
                        },
                        "teacher": parts.teacher is not None,
                        "device": str(device),
                        "data_sha256": data.sha256,
                        "dp_world_size": world,
                        "local_prompts": p,
                        "candidates_per_prompt": c.sampling.samples_per_prompt,
                    },
                )

            session.primary("run identity", publish_run)
        clock = CostClock(progress, gpu_count=world if device.type == "cuda" else 0)
        log = session.primary("metrics open", lambda: resources.enter_context(open_metrics(c, root)))
        samples_log: TextIO | None = None
        if a.sample_log:
            (root / "pond").mkdir(exist_ok=True)
            samples_log = resources.enter_context(
                (root / "pond" / f"samples-rank-{rank:05d}.jsonl").open("a")
            )
        if validation and not resume:
            family.evaluate(session, c, parts, wrapped, validation, 0, root, eval_weights)
        ctx = Context(
            session,
            c,
            a,
            parts,
            wrapped,
            family,
            generator,
            family.sigmas(c, device),
            optimizer,
            shadow,
            stream,
            p,
        )
        pending = None
        try:
            while progress.optimizer_steps < c.training.max_updates:
                with clock.training_phase():
                    progress.attempts += 1
                    step = progress.optimizer_steps + 1
                    report, pending = _step(ctx, step, pending)
                    progress.optimizer_steps += 1
                    progress.completed_rollouts += 1
                # Cost and progress counters describe the end of this step's training.
                pending = replace(
                    pending, metrics={**pending.metrics, **distributed_cost(session, clock)}
                )
                if report is not None:
                    _publish(session, log, samples_log, *report)
                evaluate_now = bool(validation and c.evaluation.due(step, c.training.max_updates))
                checkpoint_now = c.runtime.checkpoint_due(step, c.training.max_updates)
                if evaluate_now or checkpoint_now or step == c.training.max_updates:
                    # Evaluations, checkpoints and completion follow a complete metrics history.
                    _publish(session, log, samples_log, *_finish_online(ctx, pending))
                    pending = None
                if evaluate_now:
                    assert validation is not None
                    family.evaluate(session, c, parts, wrapped, validation, step, root, eval_weights)
                if checkpoint_now:
                    clock.tick()
                    save_checkpoint(
                        root / "checkpoints",
                        progress=progress,
                        keep_last=c.runtime.checkpoint_keep,
                        **checkpoint_args,
                    )
                publish_distributed_cost(session, c, root, clock)
        finally:
            if pending is not None:
                pending.resources.close()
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


def _distribute(
    session: DistributedSession, c: Experiment, family: Family, parts: Components
) -> tuple[torch.nn.Module, Shadow, torch.optim.Optimizer, CheckpointLoader, CheckpointSaver]:
    """Wrap the generator for data parallelism; return it with its EMA, optimizer and checkpoint I/O."""
    device, raw = session.device, parts.adapter.trainable_module
    wrapped: torch.nn.Module
    shadow: Shadow
    load_checkpoint: CheckpointLoader
    save_checkpoint: CheckpointSaver
    if c.runtime.distributed == "fsdp":
        wrapped = family.shard(c, parts, session)
        shadow = FSDPPolicyShadow(wrapped, exclude=parts.scores.score_parameter_ids(), device=device)
        load_checkpoint, save_checkpoint = load_fsdp_checkpoint, save_fsdp_checkpoint
    else:
        for parameter in raw.parameters():
            if parameter.requires_grad:
                dist.broadcast(parameter.data, src=0)
        parts.scores.broadcast()
        wrapped = DistributedDataParallel(
            raw,
            broadcast_buffers=False,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
        shadow = PolicyShadow(raw, trainable_only=True, device=device)
        load_checkpoint, save_checkpoint = load_ddp_checkpoint, save_ddp_checkpoint
    parts.adapter.transformer = wrapped
    score_ids = parts.scores.score_parameter_ids()
    optimizer = torch.optim.AdamW(
        [p for p in wrapped.parameters() if p.requires_grad and id(p) not in score_ids],
        lr=c.training.learning_rate,
        betas=c.training.betas,
        eps=c.training.epsilon,
        weight_decay=c.training.weight_decay,
    )
    return wrapped, shadow, optimizer, load_checkpoint, save_checkpoint


def _publish(
    session: DistributedSession,
    log: TextIO | None,
    samples_log: TextIO | None,
    step: int,
    metrics: dict[str, float],
    records: list[dict[str, object]],
) -> None:
    """Append one step's rank-local sample records and, on rank zero, its global metrics."""
    if samples_log is not None:
        rank = session.identity.rank
        samples_log.writelines(
            json.dumps({"step": step, "rank": rank, **r}, sort_keys=True) + "\n" for r in records
        )
        samples_log.flush()

    def write_log() -> None:
        assert log is not None
        log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n")
        log.flush()

    session.primary("metrics publication", write_log)
