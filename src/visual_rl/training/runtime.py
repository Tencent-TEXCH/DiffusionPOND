"""Shared run identity, metrics and distributed inference lifecycle."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from visual_rl.config import ConfigError, Experiment, config_fingerprint
from visual_rl.models.base import VelocityAdapter
from visual_rl.rewards.geneval import summarize_diagnostics
from visual_rl.rewards.scalar import ScoreResult, weighted_score
from visual_rl.training.checkpoint_io import atomic_json
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.resume import match_resume_config
from visual_rl.training.state import CostClock, Progress


def publish_cost(c: Experiment, root: Path, clock: CostClock) -> None:
    clock.tick()
    atomic_json(
        root / "cost.json",
        {"config_sha256": c.fingerprint(), "progress": clock.progress.state_dict()},
    )


def restore_cost(c: Experiment, root: Path, progress: Progress) -> None:
    for name in ("cost.json", "status.json"):
        path = root / name
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record.get("config_sha256") != c.fingerprint():
            raise ConfigError("stored cost/status belongs to a different run/config")
        saved = Progress.from_state_dict(
            record["progress"]
            if name == "cost.json"
            else {k: record[k] for k in Progress.__dataclass_fields__}
        )
        if saved.optimizer_steps > progress.optimizer_steps:
            raise ConfigError(
                "stored cost/status is newer than checkpoint; refuse history splicing"
            )
        progress.elapsed_seconds = max(progress.elapsed_seconds, saved.elapsed_seconds)
        progress.training_seconds = max(progress.training_seconds, saved.training_seconds)


def check_run_identity(c: Experiment, root: Path) -> None:
    try:
        record = json.loads((root / "run.json").read_text())
        resolved = json.loads((root / "resolved-config.json").read_text())
    except (OSError, ValueError) as exc:
        raise ConfigError("resume output is missing valid run identity/config") from exc
    digest = config_fingerprint(resolved)
    if (
        record.get("kind") != f"{c.model.name}_native_development"
        or record.get("config_sha256") != c.fingerprint()
        or digest != record.get("config_sha256")
    ):
        raise ConfigError("resume output belongs to a different run/config")

    match_resume_config(c, resolved, record, root)


def reward_metrics(scores: ScoreResult, prefix: str) -> dict[str, float]:
    metrics = {f"{prefix}/reward": float(scores.weighted.mean())}
    for space in ("raw", "fixed_normalized"):
        values = getattr(scores, space)
        if values is not None:
            metrics.update(
                {f"{prefix}/reward/{space}/{k}": float(v.mean()) for k, v in values.items()}
            )
    if scores.diagnostics is not None:
        metrics.update({f"{prefix}/diagnostics/{k}": v
                        for k, v in summarize_diagnostics(scores.diagnostics).items()})
    return metrics


def publish_distributed_cost(
    session: DistributedSession, c: Experiment, root: Path, clock: CostClock
) -> dict[str, object]:
    metrics = distributed_cost(session, clock)
    progress = {**clock.progress.state_dict(), "elapsed_seconds": metrics["cost/elapsed_seconds"],
                "training_seconds": metrics["cost/training_seconds"]}
    session.primary("cost publication", lambda: atomic_json(root / "cost.json", {
        "config_sha256": c.fingerprint(), "progress": progress,
    }))
    return progress


def distributed_cost(
    session: DistributedSession, clock: CostClock
) -> dict[str, float | int]:
    metrics = clock.metrics()
    times = torch.tensor([metrics["cost/elapsed_seconds"], metrics["cost/training_seconds"]],
                         dtype=torch.float64, device=session.device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    elapsed, training = times.cpu().tolist()
    gpu_count = session.identity.world_size if session.device.type == "cuda" else 0
    metrics.update({"cost/elapsed_seconds": elapsed, "cost/training_seconds": training,
                    "cost/elapsed_gpu_hours": elapsed * gpu_count / 3600,
                    "cost/training_gpu_hours": training * gpu_count / 3600,
                    "cost/gpu_count": gpu_count, "system/dp_world_size": session.identity.world_size})
    return metrics


def gather_scores(session: DistributedSession, scores: ScoreResult) -> ScoreResult:
    def contract() -> dict[str, object]:
        values = {**{f"raw/{k}": v for k, v in scores.raw.items()},
                  **{f"diag/{k}": v for k, v in (scores.diagnostics or {}).items()}}
        return {"weights": dict(scores.weights), "space": scores.space,
                "normalization": None if scores.normalization is None else {
                    key: asdict(value) for key, value in scores.normalization.items()
                },
                "values": {key: [list(value.shape), str(value.dtype)] for key, value in values.items()}}

    session.agree(session.local("reward contract", contract))

    def gather(value: torch.Tensor) -> torch.Tensor:
        value = value.detach().to(session.device).contiguous()
        received = [torch.empty_like(value) for _ in range(session.identity.world_size)]
        dist.all_gather(received, value)
        return torch.cat(received).cpu()

    raw = {key: gather(scores.raw[key]) for key in sorted(scores.raw)}
    diagnostics = None if scores.diagnostics is None else {
        key: gather(scores.diagnostics[key]) for key in sorted(scores.diagnostics)
    }
    return weighted_score(raw, scores.weights, space=scores.space,
                          normalization=scores.normalization, diagnostics=diagnostics)


@contextmanager
def inference_policy(
    adapter: VelocityAdapter, wrapped: torch.nn.Module
) -> Iterator[None]:
    # Only replicated DDP inference can bypass collectives. Sharded video
    # callers retain FSDP2 hooks and provide equal forward counts on all ranks.
    adapter.transformer = wrapped.module if isinstance(wrapped, DistributedDataParallel) else wrapped
    try:
        yield
    finally:
        adapter.transformer = wrapped
