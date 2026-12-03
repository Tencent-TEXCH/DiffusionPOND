"""Replicated data-parallel image training with explicit global batches.

Shares algorithm objectives, loaders and evaluation with the single-device runner.
"""

from __future__ import annotations

import fcntl
import json
import os
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from visual_rl.backends.image_ddp_ops import collect_ddp_rollout, prepare_ddp_objective
from visual_rl.backends.image_eval import ImageBackend, ImageComponents, evaluate_distributed
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import PromptDataset, PromptStream
from visual_rl.models.finetune import parameter_inventory
from visual_rl.rewards.image_factory import validate_reward_prompts
from visual_rl.training.checkpoint_io import Stateful, atomic_json
from visual_rl.training.distributed import DistributedSession, distributed_session, launch_identity
from visual_rl.training.distributed_checkpoint import load_ddp_checkpoint, save_ddp_checkpoint
from visual_rl.training.grpo import ALGORITHMS as GRPO_ALGORITHMS, GRPOState
from visual_rl.training.image_contracts import prompt_advantages, tf32_policy
from visual_rl.training.nft import NFTState
from visual_rl.training.no_signal import NoSignalGuard
from visual_rl.training.resume import (
    prepare_resume_config,
    prepare_resume_history,
    validate_resume_request,
)
from visual_rl.training.runtime import (
    check_run_identity,
    distributed_cost,
    gather_scores,
    publish_distributed_cost,
    restore_cost,
    reward_metrics,
)
from visual_rl.training.state import CostClock, Progress
from visual_rl.training.update import accumulated_step
from visual_rl.wandb_export import open_metrics


def run(
    c: Experiment,
    *,
    backend: ImageBackend,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    c, resume_path = prepare_resume_config(c, resume)
    validate_resume_request(resume_path, resume_rewind, evaluate_only)
    identity = launch_identity("ddp")
    p = identity.local_prompt_count(c.sampling.prompts_per_rollout)
    k = c.sampling.samples_per_prompt
    if c.algorithm.name == "diffusionart" and p * k % c.algorithm.options.get(
        "updates_per_rollout", 2
    ):
        raise ConfigError("DDP ART requires local rows divisible by its disjoint windows")
    if c.algorithm.name == "diffusionnft" and p * k % c.algorithm.options.get(
        "updates_per_rollout", 1
    ):
        raise ConfigError("DDP NFT requires local rows divisible by its disjoint windows")
    if c.algorithm.name in GRPO_ALGORITHMS:
        if p * k % c.algorithm.options["training_batches"]:
            raise ConfigError("DDP GRPO logical training batches must divide local rows")
        if p * k % c.sampling.options["logical_batch_size"]:
            raise ConfigError("DDP GRPO logical sampling batch must divide local rows")
    timeout = float(os.environ.get("VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS", "300"))
    with distributed_session("ddp", device=c.runtime.device, timeout_seconds=timeout) as session:
        session.require_same_digest(c.execution_fingerprint())
        session.agree(
            {
                "resume": None if resume_path is None else str(Path(resume_path).absolute()),
                "rewind": resume_rewind,
                "evaluate_only": evaluate_only,
            }
        )
        return _run(
            session, c, p, k, resume_path,
            backend=backend, resume_rewind=resume_rewind, evaluate_only=evaluate_only,
        )


def _run(
    session: DistributedSession,
    c: Experiment,
    p: int,
    k: int,
    resume: Path | None,
    *,
    backend: ImageBackend,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    rank, world = session.identity.rank, session.identity.world_size
    root = Path(c.runtime.output_dir)

    def datasets() -> tuple[PromptDataset, PromptDataset | None]:
        assert c.data is not None
        data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2i")
        validation = (
            PromptDataset.load(
                c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i"
            )
            if c.evaluation.enabled
            else None
        )
        for dataset in (data, validation):
            if dataset is not None:
                validate_reward_prompts(
                    c.reward,
                    [r.text for r in dataset.rows],
                    metadata=[r.metadata for r in dataset.rows],
                )
        return data, validation

    data, validation = session.local("data validation", datasets)
    with ExitStack() as resources:

        def acquire() -> None:
            if resume is None:
                root.mkdir(parents=True, exist_ok=False)
            elif not root.is_dir():
                raise ConfigError("resume requires the original output directory")
            lock = resources.enter_context((root / ".owner.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume:
                check_run_identity(c, root)

        session.primary("output ownership", acquire)
        resources.enter_context(tf32_policy(c.training.allow_tf32))
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)

        def components() -> ImageComponents:
            parts = backend.load_components(c)
            for scorer in parts.scorer.modules():
                close = getattr(scorer, "close", None)
                if callable(close):
                    resources.callback(close)
            return parts

        parts = session.local("component loading", components)
        raw = parts.adapter.trainable_module
        wrapped = DistributedDataParallel(
            raw,
            broadcast_buffers=False,
            device_ids=[session.device.index] if session.device.type == "cuda" else None,
        )
        parts.adapter.transformer = wrapped
        optimizer = torch.optim.AdamW(
            [parameter for parameter in raw.parameters() if parameter.requires_grad],
            lr=c.training.learning_rate, betas=c.training.betas,
            eps=c.training.epsilon, weight_decay=c.training.weight_decay,
        )
        # Parameters/scorers initialize identically; subsequent data-parallel
        # stochastic work is rank-local and fully checkpointed.
        torch.manual_seed(c.seed + rank)
        random.seed(c.seed + rank)
        np.random.seed((c.seed + rank) % 2**32)
        generator = torch.Generator(device=session.device).manual_seed(c.seed + rank)
        assert c.data is not None
        stream = PromptStream(data, seed=c.seed, shuffle=c.data.shuffle)
        nft = session.local(
            "algorithm state",
            lambda: NFTState(raw, c.algorithm.options) if c.algorithm.name == "diffusionnft" else None,
        )
        grpo = session.local(
            "GRPO state",
            lambda: GRPOState(raw, c.algorithm.options) if c.algorithm.name in GRPO_ALGORITHMS else None,
        )
        algorithm_state = nft or grpo
        updates = (
            c.algorithm.options["updates_per_rollout"] if grpo
            else c.algorithm.options.get("updates_per_rollout", 1) if nft
            else c.algorithm.options.get("updates_per_rollout", 2)
        )
        scaler = backend._scaler(c, session.device)
        replicated: dict[str, Stateful] = algorithm_state.stateful() if algorithm_state else {}
        if scaler is not None:
            replicated["grad_scaler"] = scaler
        checkpoint_args = dict(
            model=wrapped, optimizer=optimizer, config_sha256=c.fingerprint(),
            stateful={"prompts": stream}, replicated_stateful=replicated,
            generators={"sampling": generator},
        )
        progress = Progress()
        if resume:
            progress = load_ddp_checkpoint(resume, **checkpoint_args)

            def check_resume() -> None:
                if progress.optimizer_steps % updates or progress.optimizer_steps > c.training.max_updates:
                    raise ConfigError("resume requires an in-budget completed rollout boundary")

            session.local("resume boundary", check_resume)
            if evaluate_only:
                if validation is None:
                    raise ConfigError("checkpoint evaluation requires a validation manifest")
                return evaluate_distributed(
                    session, c, parts, wrapped, validation, progress.optimizer_steps,
                    root, algorithm_state, backend=backend,
                )
            session.primary(
                "resume history rollback",
                lambda: prepare_resume_history(c, root, progress, receipt=resume, rewind=resume_rewind),
            )
            session.local("resume cost", lambda: restore_cost(c, root, progress))
            done = session.local(
                "resume completion",
                lambda: progress.optimizer_steps == c.training.max_updates and (root / "status.json").exists(),
            )
            session.agree(done)
            if done:
                return None
        else:

            def publish_run() -> None:
                atomic_json(root / "resolved-config.json", c.to_dict())
                atomic_json(
                    root / "run.json",
                    {
                        "kind": f"{c.model.name}_native_development",
                        "config_sha256": c.fingerprint(),
                        "parameters": parameter_inventory(raw),
                        "device": str(session.device),
                        "data_sha256": data.sha256,
                        "dp_world_size": world,
                        "local_prompts": p,
                        "samples_per_prompt": k,
                        "ordering": "global-prompt-stream/rank-local-seed-and-disjoint-windows-v1",
                    },
                )

            session.primary("run identity", publish_run)
        clock = CostClock(progress, gpu_count=world if session.device.type == "cuda" else 0)
        log = session.primary("metrics open", lambda: resources.enter_context(open_metrics(c, root)))
        if validation and not resume:
            evaluate_distributed(
                session, c, parts, wrapped, validation, 0, root, algorithm_state, backend=backend
            )
        sigmas = backend._schedule(c, c.sampling.steps)
        selected = tuple(c.sampling.options.get("train_timesteps", ()))
        empty_rollouts = 0
        no_signal = NoSignalGuard(c.runtime.max_consecutive_no_signal_rollouts)
        while progress.optimizer_steps < c.training.max_updates:
            with clock.training_phase():
                progress.attempts += 1
                global_rows, predict, endpoints, cache, result = session.local(
                    "rollout/scoring",
                    lambda: collect_ddp_rollout(
                        c, backend, parts, wrapped, stream,
                        rank=rank, p=p, k=k, sigmas=sigmas, selected=selected,
                        generator=generator, device=session.device, nft=nft, grpo=grpo,
                    ),
                )
                scores = gather_scores(session, result.scores)
                prompts = [row.text for row in global_rows for _ in range(k)]
                objective_fn, windows, algorithm_metrics = session.local(
                    "objective preparation",
                    lambda: prepare_ddp_objective(
                        c, backend, parts, wrapped,
                        rank=rank, world=world, p=p, k=k, predict=predict, endpoints=endpoints,
                        cache=cache, result=result, scores=scores, prompts=prompts,
                        sigmas=sigmas, selected=selected, generator=generator,
                        device=session.device, nft=nft, grpo=grpo,
                        prompt_advantages_fn=prompt_advantages,
                    ),
                )
                if c.algorithm.name == "diffusionart":
                    active = session.local(
                        "scalar ART activity",
                        lambda: torch.tensor(
                            int(getattr(objective_fn, "has_guidance")),
                            dtype=torch.int32, device=session.device,
                        ),
                    )
                    dist.all_reduce(active, op=dist.ReduceOp.MAX)
                    if not active.item():
                        metrics = {
                            **algorithm_metrics,
                            **reward_metrics(scores, "train"),
                            **distributed_cost(session, clock),
                            "system/skipped_zero_guidance": 1,
                        }
                        session.primary(
                            "inactive scalar ART publication",
                            lambda: (log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n"), log.flush()),
                        )
                        publish_distributed_cost(session, c, root, clock)
                        no_signal.skipped(warn=rank == 0)
                        continue
                if not windows:
                    empty_rollouts += 1
                    metrics = {
                        **algorithm_metrics,
                        **reward_metrics(scores, "train"),
                        **distributed_cost(session, clock),
                        "system/skipped_zero_advantage": 1,
                    }
                    session.primary(
                        "skip publication",
                        lambda: (log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n"), log.flush()),
                    )
                    publish_distributed_cost(session, c, root, clock)
                    if empty_rollouts >= c.algorithm.options["max_empty_rollouts"]:
                        raise RuntimeError(
                            "configured consecutive zero-advantage rollout limit reached; no optimizer/EMA updates applied"
                        )
                    continue
                empty_rollouts = 0
                for items in windows:
                    if grpo:
                        session.local(
                            "GRPO pre-update EMA", lambda: grpo.before_update(progress.optimizer_steps)
                        )
                    metrics = accumulated_step(
                        wrapped, optimizer, items, objective_fn,
                        microbatch=c.training.microbatch, denominator=len(items),
                        max_grad_norm=c.training.grad_clip, scaler=scaler,
                    )
                    progress.optimizer_steps += 1
                    no_signal.updated()
                    if nft:
                        metrics.update(
                            session.local(
                                "policy shadow update",
                                lambda: nft.after_update(
                                    progress.optimizer_steps,
                                    refresh_old=progress.optimizer_steps % updates == 0,
                                ),
                            )
                        )
                    elif grpo:
                        session.local(
                            "GRPO post-update EMA",
                            lambda: grpo.after_update(progress.optimizer_steps),
                        )
                    if progress.optimizer_steps % updates == 0:
                        progress.completed_rollouts += 1
                    metrics.update(algorithm_metrics)
                    metrics.update(reward_metrics(scores, "train"))
                    metrics.update(distributed_cost(session, clock))
                    session.primary(
                        "metrics publication",
                        lambda: (log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n"), log.flush()),
                    )
            step = progress.optimizer_steps
            if validation and c.evaluation.due(step, c.training.max_updates):
                evaluate_distributed(
                    session, c, parts, wrapped, validation, step, root, algorithm_state, backend=backend
                )
            if c.runtime.checkpoint_due(step, c.training.max_updates):
                clock.tick()
                save_ddp_checkpoint(
                    root / "checkpoints", progress=progress,
                    keep_last=c.runtime.checkpoint_keep, **checkpoint_args,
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
    return None


__all__ = [
    "accumulated_step",
    "distributed_session",
    "evaluate_distributed",
    "gather_scores",
    "prompt_advantages",
    "run",
    "save_ddp_checkpoint",
]
