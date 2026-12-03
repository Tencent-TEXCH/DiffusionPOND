"""Read inference policy tensors from published video checkpoints on CPU."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader, load

from visual_rl.training.checkpoint_format import DCP_MODEL_FORMATS, is_score_adapter_parameter
from visual_rl.training.checkpoint_io import file_digest


def checked_file(root: Path, record: Mapping[str, object]) -> Path:
    path = root / record["file"]
    if (
        path.is_symlink()
        or not path.resolve().is_relative_to(root.resolve())
        or not path.is_file()
        or path.stat().st_size != record["bytes"]
        or file_digest(path) != record["sha256"]
    ):
        raise ValueError(f"checkpoint integrity check failed: {path}")
    return path


def load_policy(
    model: torch.nn.Module, receipt: str | Path, *, config_sha256: str, weights: str = "online"
) -> None:
    """Load policy or 1D Shard(0) EMA weights from a published DCP checkpoint via CPU resharding without loading optimizer state."""
    if weights not in ("online", "ema"):
        raise ValueError("weights must be online or ema")
    receipt = Path(receipt)
    meta = json.loads(receipt.read_text())
    if meta["config_sha256"] != config_sha256:
        raise ValueError("checkpoint and experiment config differ")
    if (
        (meta.get("kind"), meta.get("schema_version")) != ("fsdp-local", 2)
        or meta.get("model_format") not in DCP_MODEL_FORMATS
    ):
        raise ValueError("offline video loading currently requires a published FSDP2 checkpoint")
    root = receipt.parent
    # Check publication inventory before asking PyTorch to read its metadata.
    for record in meta["distributed_files"]:
        path = root / record["file"]
        if (
            not path.resolve().is_relative_to(root.resolve())
            or path.stat().st_size != record["bytes"]
        ):
            raise ValueError(f"incomplete distributed checkpoint: {path}")
    reader = FileSystemReader(root / "distributed")
    metadata = reader.read_metadata()
    state = model.state_dict()
    saved = {
        k.removeprefix("model."): v
        for k, v in metadata.state_dict_metadata.items()
        if k.startswith("model.")
    }
    # Shared-base POND checkpoints also contain the two training-only score LoRAs.
    # Keep strict matching for every generator tensor and every other extra key.
    saved = {k: v for k, v in saved.items() if not (
        k not in state and is_score_adapter_parameter(k)
    )}
    # Trainable-only checkpoints omit frozen parameters; the configured model,
    # whose config digest matched above, loaded them from the same base checkpoint.
    frozen = (
        {name for name, p in model.named_parameters() if not p.requires_grad}
        if meta["model_format"] != DCP_MODEL_FORMATS[0]
        else set()
    )
    state = {k: v for k, v in state.items() if k not in frozen}
    if saved.keys() != state.keys() or any(
        tuple(saved[k].size) != tuple(v.shape) or saved[k].properties.dtype != v.dtype
        for k, v in state.items()
    ):
        raise ValueError("checkpoint policy names/shapes/dtypes differ from configured model")
    load({"model": state}, storage_reader=reader)
    result = model.load_state_dict(state, strict=not frozen)
    if frozen and (set(result.missing_keys) != frozen or result.unexpected_keys):
        raise ValueError("checkpoint policy does not cover the configured trainable parameters")
    if weights == "ema":
        _load_ema(model, root, meta)
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite policy tensor: {name}")


def _ema_parameter_names(layout: Mapping[str, object]) -> dict[str, str]:
    # Rank-local shadows keep wrapper-qualified names, whereas PyTorch DCP
    # exports unwrapped names. Strip only wrappers identified by the saved
    # topology, not arbitrary user modules with a similarly named child.
    children = {"CheckpointWrapper": "_checkpoint_wrapped_module",
                "FSDPCheckpointWrapper": "_checkpoint_wrapped_module",
                "OptimizedModule": "_orig_mod", "FSDPOptimizedModule": "_orig_mod"}
    # PyTorch 2.6 may synthesize the FSDP subclass in abc when the wrapped
    # module is compiled. Its recorded child layout is otherwise unchanged.
    generated = {"abc.FSDPCheckpointWrapper", "abc.FSDPOptimizedModule"}
    wrappers = {path: children[kind.rsplit(".", 1)[-1]]
                for path, kind in layout.get("modules", [])
                if (kind.startswith("torch.") or kind in generated)
                and kind.rsplit(".", 1)[-1] in children}
    names = {}
    for name, _, _, trainable, _ in layout["parameters"]:
        if not trainable or is_score_adapter_parameter(name):
            continue
        parts = name.split(".")
        names[name] = ".".join(part for i, part in enumerate(parts)
                               if wrappers.get(".".join(parts[:i])) != part)
    if len(set(names.values())) != len(names):
        raise ValueError("EMA parameter names collide after unwrapping")
    return names


def _load_ema(model: torch.nn.Module, root: Path, meta: Mapping[str, object]) -> None:
    if "ema" not in meta["stateful"]:
        raise ValueError("checkpoint has no generator EMA (NFT old policy is not evaluation EMA)")
    layout = meta["layout"]
    records = meta["ranks"]
    if len(records) != layout["world_size"]:
        raise ValueError("incomplete EMA rank inventory")
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    names = _ema_parameter_names(layout)
    specs = {
        names[n]: (shape, dtype, placement)
        for n, shape, dtype, trainable, placement in layout["parameters"]
        if n in names
    }
    if specs.keys() != parameters.keys() or any(
        shape != list(parameters[n].shape) or dtype != str(parameters[n].dtype) or placement != ["S(0)"]
        for n, (shape, dtype, placement) in specs.items()
    ):
        raise ValueError("EMA requires the original one-dimensional Shard(0) parameter layout")
    pieces = {name: [] for name in parameters}
    expected_layout = {
        k: v for k, v in layout.items() if k not in ("optimizer", "optimizer_groups")
    }
    for rank, record in enumerate(records):
        if record["file"] != f"rank-{rank:05d}.pt":
            raise ValueError("EMA rank order differs")
        payload = torch.load(checked_file(root, record), map_location="cpu", weights_only=True)
        if any(payload.get(k) != meta[k] for k in ("counts", "config_sha256", "layout")):
            raise ValueError("EMA rank identity differs")
        shadow = payload["stateful"]["ema"]
        if (
            payload["rank"] != rank
            or shadow["rank"] != rank
            or shadow["schema_version"] != 1
            or shadow["parameters"].keys() != names.keys()
        ):
            raise ValueError("EMA shadow identity differs")
        if shadow["layout"] != expected_layout:
            raise ValueError("EMA shadow layouts differ")
        for saved_name, tensor in shadow["parameters"].items():
            name = names[saved_name]
            shape = list(parameters[name].shape)
            chunk = (shape[0] + len(records) - 1) // len(records)
            shape[0] = max(0, min(chunk, shape[0] - rank * chunk))
            if list(tensor.shape) != shape or tensor.dtype != parameters[name].dtype:
                raise ValueError(f"EMA shard shape/dtype differs: {name}")
            pieces[name].append(tensor)
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(torch.cat(pieces[name], dim=0))
