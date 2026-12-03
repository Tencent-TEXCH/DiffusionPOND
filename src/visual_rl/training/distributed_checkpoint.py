"""Coordinated DDP checkpoint publication writing shared parameters once and rank-local RNG/buffers/state per rank."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed._composable.fsdp import FSDPModule

from visual_rl.training.checkpoint import restore_rng, rng_state
from visual_rl.training.checkpoint_group import (
    CheckpointGroup,
    DistributedCheckpointError as DistributedCheckpointError,
)
from visual_rl.training.checkpoint_io import Stateful, atomic_json, file_digest, write_state
from visual_rl.training.checkpoint_retention import enqueue_retention, validate_keep_last
from visual_rl.training.state import Progress


def _validate(
    model: torch.nn.Module,
    progress: Progress | None,
    config_sha256: str,
    stateful: dict[str, Stateful],
    replicated_stateful: dict[str, Stateful],
    generators: dict[str, torch.Generator],
) -> None:
    if any(isinstance(module, FSDPModule) for module in model.modules()):
        raise ValueError("FSDP requires a shard-aware checkpoint adapter")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("checkpoint requires cleared gradient buffers")
    if not isinstance(config_sha256, str) or len(config_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in config_sha256
    ):
        raise ValueError("config_sha256 must be a SHA256 digest")
    if progress is not None:
        Progress.from_state_dict(progress.state_dict())
    for components in (stateful, replicated_stateful, generators):
        if not isinstance(components, dict) or any(not isinstance(key, str) or not key for key in components):
            raise ValueError("checkpoint component names must be nonempty strings")
    if set(stateful) & set(replicated_stateful):
        raise ValueError("local and replicated stateful component names overlap")


def _read(root: Path, record: object, filename: str) -> dict[str, object]:
    if not isinstance(record, dict) or record.get("file") != filename:
        raise ValueError("checkpoint file identity differs")
    path = root / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError("checkpoint requires regular, non-symlink files")
    if path.stat().st_size != record.get("bytes") or file_digest(path) != record.get("sha256"):
        raise ValueError("checkpoint integrity check failed")
    return torch.load(path, map_location="cpu", weights_only=True)


def save_ddp_checkpoint(
    root: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    progress: Progress,
    config_sha256: str,
    stateful: dict[str, Stateful] | None = None,
    replicated_stateful: dict[str, Stateful] | None = None,
    generators: dict[str, torch.Generator] | None = None,
    keep_last: int | None = None,
) -> Path:
    """Save a coordinated DDP checkpoint at a synchronized optimizer boundary with shared weights, rank-local state, and advisory retention."""
    group = CheckpointGroup.for_ddp(model)
    group.local("retention preflight", lambda: validate_keep_last(keep_last))
    stateful, replicated_stateful, generators = stateful or {}, replicated_stateful or {}, generators or {}
    group.local("preflight", lambda: _validate(model, progress, config_sha256, stateful, replicated_stateful, generators))
    root = group.local("root path", lambda: Path(root).absolute())
    counts = {key: progress.state_dict()[key] for key in ("attempts", "completed_rollouts", "optimizer_steps")}
    group.agree({"root": str(root), "config": config_sha256, "counts": counts,
                 "world": group.world, "stateful": sorted(stateful),
                 "replicated": sorted(replicated_stateful), "generators": sorted(generators),
                 "keep_last": keep_last})
    directory = root / f"step-{progress.optimizer_steps:09d}-{group.token()}"
    group.local("directory creation", lambda: directory.mkdir(parents=True, exist_ok=False) if group.rank == 0 else None)

    def publish_local() -> None:
        common = {"schema_version": 1, "config_sha256": config_sha256, "counts": counts, "world_size": group.world}
        model_state = model.module.state_dict()
        parameters = dict(model.module.named_parameters(remove_duplicate=False))
        local = {
            **common, "rank": group.rank, "progress": progress.state_dict(),
            "model_local": {key: value for key, value in model_state.items() if key not in parameters},
            "model_metadata": getattr(model_state, "_metadata", None),
            "rng": rng_state(cuda_device=group.device),
            "stateful": {key: value.state_dict() for key, value in stateful.items()},
            "generators": {key: value.get_state() for key, value in generators.items()},
        }
        if group.rank == 0:
            shared = write_state(directory / "shared.pt", {
                **common, "model": model_state, "optimizer": optimizer.state_dict(),
                "replicated_stateful": {key: value.state_dict() for key, value in replicated_stateful.items()},
            })
            atomic_json(directory / "shared.record.json", shared)
        record = write_state(directory / f"rank-{group.rank:05d}.pt", local)
        atomic_json(directory / f"rank-{group.rank:05d}.record.json", record)

    group.local("state serialization", publish_local)
    receipt = directory / "manifest.json"

    def publish_manifest() -> None:
        if group.rank != 0:
            return
        records = [json.loads((directory / f"rank-{rank:05d}.record.json").read_text()) for rank in range(group.world)]
        shared = json.loads((directory / "shared.record.json").read_text())
        # Records are read only after every writer acknowledged fsync/rename.
        record = {"schema_version": 1, "kind": "ddp", "config_sha256": config_sha256,
                  "world_size": group.world, "counts": counts, "shared": shared, "ranks": records}
        atomic_json(receipt, record)
        atomic_json(root / "latest.json", {"manifest": f"{directory.name}/manifest.json"})

    group.local("manifest publication", publish_manifest)
    if group.rank == 0:
        enqueue_retention(
            root, receipt, identity={"kind": "ddp", "config_sha256": config_sha256,
                                    "topology": {"world_size": group.world,
                                                 "global_world_size": dist.get_world_size(),
                                                 "members": dist.get_process_group_ranks(group.group),
                                                 "device_type": group.device.type}}, keep_last=keep_last)
    return receipt


def load_ddp_checkpoint(
    receipt: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config_sha256: str,
    stateful: dict[str, Stateful] | None = None,
    replicated_stateful: dict[str, Stateful] | None = None,
    generators: dict[str, torch.Generator] | None = None,
) -> Progress:
    """Stage and verify all DDP checkpoint payloads across ranks before mutating live model, optimizer, or RNG state."""
    group = CheckpointGroup.for_ddp(model)
    stateful, replicated_stateful, generators = stateful or {}, replicated_stateful or {}, generators or {}
    group.local("preflight", lambda: _validate(model, None, config_sha256, stateful, replicated_stateful, generators))
    receipt = group.local("receipt path", lambda: Path(receipt).absolute())
    group.agree({"receipt": str(receipt), "config": config_sha256, "world": group.world,
                 "stateful": sorted(stateful), "replicated": sorted(replicated_stateful), "generators": sorted(generators)})

    def stage() -> tuple[dict[str, object], dict[str, object], dict[str, object], Progress]:
        manifest = json.loads(receipt.read_text())
        if (manifest.get("schema_version") != 1 or manifest.get("kind") != "ddp"
                or manifest.get("config_sha256") != config_sha256 or manifest.get("world_size") != group.world
                or len(manifest.get("ranks", [])) != group.world):
            raise ValueError("checkpoint manifest config/topology differs")
        shared = _read(receipt.parent, manifest["shared"], "shared.pt")
        local = _read(receipt.parent, manifest["ranks"][group.rank], f"rank-{group.rank:05d}.pt")
        for state in (shared, local):
            if (state.get("schema_version") != 1 or state.get("config_sha256") != config_sha256
                    or state.get("world_size") != group.world or state.get("counts") != manifest["counts"]):
                raise ValueError("checkpoint payload identity differs")
        progress = Progress.from_state_dict(local["progress"])
        if local.get("rank") != group.rank or any(progress.state_dict()[key] != manifest["counts"][key]
                                                  for key in ("attempts", "completed_rollouts", "optimizer_steps")):
            raise ValueError("checkpoint rank/step differs")
        if (set(local["stateful"]) != set(stateful) or set(shared["replicated_stateful"]) != set(replicated_stateful)
                or set(local["generators"]) != set(generators)):
            raise ValueError("checkpoint component names differ")
        parameters = dict(model.module.named_parameters(remove_duplicate=False))
        live = model.module.state_dict()
        expected_local = set(live) - set(parameters)
        if set(local["model_local"]) != expected_local:
            raise ValueError("checkpoint rank-local model state differs")
        merged = {**shared["model"], **local["model_local"]}
        if set(merged) != set(live):
            raise ValueError("checkpoint model keys differ")
        for key, tensor in live.items():
            if isinstance(tensor, torch.Tensor) and (
                not isinstance(merged[key], torch.Tensor) or tensor.shape != merged[key].shape
                or tensor.dtype != merged[key].dtype
            ):
                raise ValueError(f"checkpoint model shape/dtype differs: {key}")
        return manifest, shared, local, progress

    manifest, shared, local, progress = group.local("integrity validation", stage)
    group.agree(manifest)

    def apply() -> None:
        merged = OrderedDict(shared["model"])
        merged.update(local["model_local"])
        # Versioned modules consult state_dict metadata during loading. Plain
        # dict expansion would silently turn current state into legacy state.
        if local["model_metadata"] is not None:
            merged._metadata = local["model_metadata"]
        model.module.load_state_dict(merged, strict=True)
        optimizer.load_state_dict(shared["optimizer"])
        for key, value in replicated_stateful.items():
            value.load_state_dict(shared["replicated_stateful"][key])
        for key, value in stateful.items():
            value.load_state_dict(local["stateful"][key])
        for key, value in generators.items():
            value.set_state(local["generators"][key])
        restore_rng(local["rng"], cuda_device=group.device)

    group.local("state restoration (terminal on error)", apply)
    return progress
