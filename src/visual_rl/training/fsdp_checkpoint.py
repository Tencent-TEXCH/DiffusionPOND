"""FSDP2 checkpointing via PyTorch DCP for sharded weights/optimizer plus rank-local RNG, prompt, and EMA files."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

from visual_rl.training.checkpoint import restore_rng, rng_state
from visual_rl.training.checkpoint_format import DCP_MODEL_FORMATS
from visual_rl.training.checkpoint_group import (
    CheckpointGroup,
    DistributedCheckpointError as DistributedCheckpointError,
)
from visual_rl.training.checkpoint_io import Stateful, atomic_json, file_digest, write_state
from visual_rl.training.checkpoint_retention import enqueue_retention, validate_keep_last
from visual_rl.training.fsdp_layout import model_layout, type_name
from visual_rl.training.state import Progress

_COUNTS = ("attempts", "completed_rollouts", "optimizer_steps")
_LEGACY_MODEL_FORMAT, _MODEL_FORMAT = DCP_MODEL_FORMATS


def _state_options(model_format: str) -> StateDictOptions:
    """Build PyTorch DCP StateDictOptions, excluding frozen base weights in trainable-only checkpoint formats."""
    return StateDictOptions(ignore_frozen_params=model_format != _LEGACY_MODEL_FORMAT)


def _layout(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, group: CheckpointGroup
) -> dict[str, object]:
    layout = model_layout(model, group)
    names = {id(p): name for name, p in model.named_parameters()}
    groups = [[names[id(p)] for p in entry["params"]] for entry in optimizer.param_groups]
    if len({name for entry in groups for name in entry}) != sum(map(len, groups)):
        raise ValueError("optimizer has duplicate parameters")
    return {**layout, "optimizer": type_name(optimizer), "optimizer_groups": groups}


def _preflight(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    progress: Progress | None,
    config: str,
    stateful: dict[str, Stateful],
    generators: dict[str, torch.Generator],
    group: CheckpointGroup,
) -> dict[str, object]:
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("checkpoint requires cleared gradient buffers")
    if not isinstance(config, str) or len(config) != 64 or any(c not in "0123456789abcdef" for c in config):
        raise ValueError("config_sha256 must be a SHA256 digest")
    if progress is not None:
        Progress.from_state_dict(progress.state_dict())
    for components in (stateful, generators):
        if not isinstance(components, dict) or any(not isinstance(k, str) or not k for k in components):
            raise ValueError("checkpoint component names must be nonempty strings")
    return _layout(model, optimizer, group)


def save_fsdp_checkpoint(
    root: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    progress: Progress,
    config_sha256: str,
    stateful: dict[str, Stateful] | None = None,
    generators: dict[str, torch.Generator] | None = None,
    keep_last: int | None = None,
    distributed_stateful: dict[str, object] | None = None,
) -> Path:
    group = CheckpointGroup.for_fsdp(model)
    stateful, generators = stateful or {}, generators or {}
    distributed_stateful = distributed_stateful or {}
    group.local("retention preflight", lambda: validate_keep_last(keep_last))
    layout = group.local("preflight", lambda: _preflight(
        model, optimizer, progress, config_sha256, stateful, generators, group))
    root = Path(root).absolute()
    identity = {"schema_version": 2, "kind": "fsdp-local", "model_format": _MODEL_FORMAT,
                "config_sha256": config_sha256, "layout": layout,
                "counts": {key: progress.state_dict()[key] for key in _COUNTS},
                "stateful": sorted(stateful), "generators": sorted(generators),
                "distributed_stateful": sorted(distributed_stateful)}
    group.agree({"root": str(root), "keep_last": keep_last, **identity})
    directory = root / f"step-{progress.optimizer_steps:09d}-{group.token()}"
    group.local("directory creation", lambda: directory.mkdir(parents=True) if group.rank == 0 else None)
    model_state, optim_state = get_state_dict(model, optimizer, options=_state_options(_MODEL_FORMAT))
    dcp.save({"model": model_state, "optimizer": optim_state, **{f"component/{key}": value for key, value in distributed_stateful.items()}},
             checkpoint_id=directory / "distributed", process_group=group.group)

    def write_rank() -> None:
        payload = {**identity, "rank": group.rank, "progress": progress.state_dict(),
                   "buffers": {name: b.detach().cpu() for name, b in model.named_buffers()},
                   "rng": rng_state(cuda_device=group.device),
                   "stateful": {key: value.state_dict() for key, value in stateful.items()},
                   "generators": {key: value.get_state() for key, value in generators.items()}}
        record = write_state(directory / f"rank-{group.rank:05d}.pt", payload)
        atomic_json(directory / f"rank-{group.rank:05d}.record.json", record)
    group.local("state serialization", write_rank)
    receipt = directory / "manifest.json"

    def publish() -> None:
        if group.rank != 0:
            return
        records = [json.loads((directory / f"rank-{rank:05d}.record.json").read_text())
                   for rank in range(group.world)]
        files = [{"file": str(p.relative_to(directory)), "bytes": p.stat().st_size, "sha256": file_digest(p)}
                 for p in sorted((directory / "distributed").iterdir()) if p.is_file()]
        atomic_json(receipt, {**identity, "ranks": records, "distributed_files": files})
        atomic_json(root / "latest.json", {"manifest": f"{directory.name}/manifest.json"})
    group.local("manifest publication", publish)
    if group.rank == 0:
        enqueue_retention(root, receipt, identity={"kind": "fsdp-local", "config_sha256": config_sha256,
                                                  "topology": layout}, keep_last=keep_last)
    return receipt


def load_fsdp_checkpoint(
    receipt: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config_sha256: str,
    stateful: dict[str, Stateful] | None = None,
    generators: dict[str, torch.Generator] | None = None,
    distributed_stateful: dict[str, object] | None = None,
) -> Progress:
    group = CheckpointGroup.for_fsdp(model)
    stateful, generators = stateful or {}, generators or {}
    distributed_stateful = distributed_stateful or {}
    layout = group.local("preflight", lambda: _preflight(
        model, optimizer, None, config_sha256, stateful, generators, group))
    receipt = Path(receipt).absolute()
    group.agree({"receipt": str(receipt), "layout": layout, "config": config_sha256,
                 "stateful": sorted(stateful), "generators": sorted(generators),
                "distributed_stateful": sorted(distributed_stateful)})

    def check_file(record: dict[str, object]) -> Path:
        name = record["file"]
        if (not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts
                or len(Path(name).parts) > 2):
            raise ValueError("invalid checkpoint filename")
        path = receipt.parent / name
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != record["bytes"]
                or file_digest(path) != record["sha256"]):
            raise ValueError("checkpoint integrity check failed")
        return path

    def read() -> tuple[dict[str, object], dict[str, object], Progress]:
        manifest = json.loads(receipt.read_text())
        if (manifest.get("schema_version") != 2 or manifest.get("kind") != "fsdp-local"
                or manifest.get("model_format") not in DCP_MODEL_FORMATS
                or manifest.get("config_sha256") != config_sha256 or manifest.get("layout") != layout
                or manifest.get("stateful") != sorted(stateful) or manifest.get("generators") != sorted(generators)
                or manifest.get("distributed_stateful") != sorted(distributed_stateful)
                or len(manifest.get("ranks", [])) != group.world):
            raise ValueError("checkpoint manifest format/config/topology/components differ")
        if group.rank == 0:
            if not manifest.get("distributed_files"):
                raise ValueError("missing distributed checkpoint records")
            for record in manifest["distributed_files"]:
                check_file(record)
        record = manifest["ranks"][group.rank]
        if record.get("file") != f"rank-{group.rank:05d}.pt":
            raise ValueError("checkpoint file identity differs")
        payload = torch.load(check_file(record), map_location="cpu", weights_only=True)
        for key in ("schema_version", "kind", "model_format", "config_sha256", "layout", "counts"):
            if payload.get(key) != manifest[key]:
                raise ValueError("checkpoint payload identity differs")
        progress = Progress.from_state_dict(payload["progress"])
        if (payload.get("rank") != group.rank
                or {key: progress.state_dict()[key] for key in _COUNTS} != manifest["counts"]
                or set(payload["stateful"]) != set(stateful) or set(payload["generators"]) != set(generators)):
            raise ValueError("checkpoint rank/progress/components differ")
        buffers = dict(model.named_buffers())
        if set(payload["buffers"]) != set(buffers) or any(
                payload["buffers"][name].shape != b.shape for name, b in buffers.items()):
            raise ValueError("checkpoint buffers differ")
        return manifest, payload, progress
    manifest, payload, progress = group.local("integrity validation", read)
    group.agree(manifest)
    model_format = manifest["model_format"]
    model_state, optim_state = get_state_dict(model, optimizer, options=_state_options(model_format))
    state = {"model": model_state, "optimizer": optim_state, **{f"component/{key}": value for key, value in distributed_stateful.items()}}
    dcp.load(state, checkpoint_id=receipt.parent / "distributed", process_group=group.group)
    # strict loading would demand the frozen parameters a trainable-only checkpoint
    # omits; get_state_dict above already listed exactly the keys it must restore.
    loaded = set_state_dict(model, optimizer, model_state_dict=state["model"],
                            optim_state_dict=state["optimizer"],
                            options=StateDictOptions(strict=model_format == _LEGACY_MODEL_FORMAT))
    if model_format != _LEGACY_MODEL_FORMAT:
        frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
        if loaded.unexpected_keys or set(loaded.missing_keys) - frozen:
            raise ValueError("trainable-only checkpoint does not match the model's trainable state")

    def apply() -> None:
        with torch.no_grad():
            for name, buffer in model.named_buffers():
                buffer.copy_(payload["buffers"][name])
        for key, component in stateful.items():
            component.load_state_dict(payload["stateful"][key])
        for key, generator in generators.items():
            generator.set_state(payload["generators"][key])
        restore_rng(payload["rng"], cuda_device=group.device)
    group.local("state restoration (terminal on error)", apply)
    return progress
