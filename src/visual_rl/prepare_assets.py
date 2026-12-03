"""Prepare declared, pinned assets before starting distributed GPU workers."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from visual_rl.config import Experiment
from visual_rl.prepare_assets_transforms import (
    MAX_SOURCE_BYTES as _MAX_SOURCE_BYTES,
    bind_hash as _bind_hash_with,
    check_files as _check_files_with,
    check_text_view as _check_text_view,
    fixed_images as _fixed_images_with,
    prepare_transformation as _prepare_transformation_with,
    progress_rows as _progress_rows,
    required_path as _required_path,
    vidprom_manifest as _vidprom_manifest,
    write_jsonl as _write_jsonl,
)
from visual_rl.prepare_data import prepare
from visual_rl.schema import ConfigError
from visual_rl.schema.assets import validate_assets
from visual_rl.schema.document import read_document

logger = logging.getLogger(__name__)
AssetEntry = tuple[dict[str, object], Path]
AssetPlan = tuple[list[AssetEntry], list[AssetEntry]]


def plan_environment(path: str | Path) -> AssetPlan:
    """Plan asset bindings without downloads or preprocessing."""
    document = read_document(Path(path))
    spec = document.get("assets", {})
    validate_assets(spec)
    root = Path(os.environ.get("VISUAL_RL_ASSET_ROOT", "~/.cache/visual-rl")).expanduser().absolute()
    supplied = set(os.environ)
    for name, value in spec.get("defaults", {}).items():
        os.environ.setdefault(name, value)
    snapshots: list[AssetEntry] = []
    prompts: list[AssetEntry] = []
    for entry in spec.get("snapshots", []):
        if (
            document.get("model", {}).get("options", {}).get("reference_mode") == "fixed_images"
            and entry["env"] == "FLUX_REFERENCE_MODEL"
        ):
            continue
        if entry.get("for_env") in supplied:
            continue
        name = entry["env"]
        if name not in os.environ:
            category = "datasets" if entry.get("repo_type") == "dataset" else "models"
            destination = root / category / name.lower() / entry["revision"]
            os.environ[name] = str(
                destination / entry["manifest_file"] if "manifest_file" in entry else destination
            )
            snapshots.append((entry, destination))
    for entry in spec.get("prompts", []):
        if entry.get("for_env") in supplied:
            continue
        name, sha_name = entry["env"], entry["sha_env"]
        if name in os.environ:
            if sha_name not in os.environ:
                prompts.append(({"action": "manifest_binding", **entry}, Path(os.environ[name])))
            continue
        if sha_name in os.environ and os.environ[sha_name] != entry["sha256"]:
            raise ConfigError(f"{sha_name} differs from the automatic dataset")
        destination = root / "prompts" / entry["sha256"] / "prompts.jsonl"
        os.environ[name] = str(destination)
        os.environ[sha_name] = entry["sha256"]
        prompts.append((entry, destination))
    transformations = spec.get("transformations", [])
    for entry in transformations:
        name = entry["env"]
        if name in supplied:
            if "sha_env" in entry and entry["sha_env"] not in os.environ:
                prompts.append(
                    (
                        {"action": "manifest_binding", "env": name, "sha_env": entry["sha_env"]},
                        Path(os.environ[name]),
                    )
                )
            continue
        if entry["action"] == "hunyuan_text_view":
            consumers = [
                e
                for e in transformations
                if e["action"] == "hunyuan_conditioning" and e["model_env"] == name
            ]
            if consumers and all(e["env"] in supplied for e in consumers):
                continue
        inputs = {
            key: os.environ.get(value)
            for key, value in entry.items()
            if key.endswith("_env") and key != "sha_env"
        }
        identity = hashlib.sha256(
            json.dumps({"recipe": entry, "inputs": inputs}, sort_keys=True).encode()
        ).hexdigest()
        directory = root / "prepared" / entry["action"] / identity
        destination = directory / "prompts.jsonl" if "sha_env" in entry else directory
        os.environ[name] = str(destination)
        prompts.append((entry, destination))
    evaluation = document.get("evaluation", {})
    if evaluation.get("every_updates") == 0 and not evaluation.get("at_updates", []):
        # A training-only check keeps the planned evaluation binding dormant.
        # Missing historical eval images must not prevent online-reference I2V
        # training; re-enabling cadence restores the required fixed-image gate.
        deferred = {
            entry["env"]
            for entry in transformations
            if entry["action"] == "fixed_images"
            and evaluation.get("manifest") == "${" + entry["env"] + "}"
        }
        if deferred:
            prompts = [
                (entry, destination)
                for entry, destination in prompts
                if entry.get("env") not in deferred
            ]
            logger.info(
                f"Evaluation paused; deferring fixed eval assets: {', '.join(sorted(deferred))}"
            )
    return snapshots, prompts


def environment_bindings(spec: dict[str, object]) -> dict[str, str]:
    """Deterministic, credential-free bindings for the parent launcher's shared record."""
    validate_assets(spec)
    names = set(spec.get("defaults", {}))
    for kind in ("snapshots", "prompts", "transformations"):
        for entry in spec.get(kind, []):
            names.update(
                value for key, value in entry.items() if key == "env" or key.endswith("_env")
            )
    return {name: os.environ[name] for name in sorted(names) if name in os.environ}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_bindings(config: Experiment, plan: AssetPlan) -> None:
    """A local download path must not hide a conflicting configured revision."""
    revisions = {str(destination): entry["revision"] for entry, destination in plan[0]}
    revisions.update(
        {
            str(destination): entry["revision"]
            for entry, destination in plan[1]
            if entry.get("action") == "wan_transformer"
        }
    )
    components: list[object] = [config.model, config.reward]
    if config.reward.name == "composite":
        components.extend(
            SimpleNamespace(**spec) for spec in config.reward.options["components"].values()
        )
    for component in components:
        pairs = [(component.checkpoint, component.revision)]
        for path_key, revision_key in (
            ("processor", "processor_revision"),
            ("base_checkpoint", "base_revision"),
            ("reference_checkpoint", "reference_revision"),
        ):
            pairs.append((component.options.get(path_key), component.options.get(revision_key)))
        for path, revision in pairs:
            if not isinstance(path, str):
                continue
            for destination, pin in revisions.items():
                if Path(path).is_relative_to(destination) and revision != pin:
                    raise ConfigError(
                        "configured component revision differs from its automatic asset pin"
                    )


def _snapshot_options(entry: dict[str, object]) -> dict[str, object]:
    if "allow_patterns" in entry:
        return {"allow_patterns": entry["allow_patterns"]}
    # CLIPProcessor/PIL preprocessing needs tokenizer/config bytes here.
    # PickScore's CLIPModel loads its separate pinned model snapshot.
    if (entry.get("env"), entry.get("repo_id"), entry.get("revision")) == (
        "PICKSCORE_PROCESSOR",
        "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
    ):
        return {
            "allow_patterns": [
                "*.json",
                "*.txt",
                "*.model",
                "README*",
                "LICENSE*",
                ".gitattributes",
            ]
        }
    return {}


def prepare_assets(plan: AssetPlan) -> None:
    snapshots, prompts = plan
    # Reject missing inputs before downloading large weights.
    for entry, _ in prompts:
        if entry.get("action") == "fixed_images" and entry["source_env"] not in os.environ:
            raise ConfigError(
                f"no public fixed Wan evaluation images are declared; bind {entry['env']} "
                f"or {entry['source_env']} to an existing fixed-image manifest; "
                "never substitute newly generated FLUX images"
            )
    planned_paths = {str(path) for _, path in [*snapshots, *prompts]}
    planned_paths.update(
        str(path / str(entry["manifest_file"]))
        for entry, path in snapshots
        if "manifest_file" in entry
    )
    for entry, destination in prompts:
        if entry.get("action") == "manifest_binding":
            if not destination.is_file():
                raise ConfigError(f"custom manifest does not exist: {destination}")
        elif "action" in entry:
            for key in entry:
                if key.endswith("_env") and key not in {"sha_env", "source_sha_env"}:
                    path = _required_path(entry, key)
                    if str(path) not in planned_paths and not path.exists():
                        raise ConfigError(f"{entry['action']} input does not exist: {path}")
                    if (
                        key == "source_env"
                        and entry["action"] in {"fixed_images", "hunyuan_conditioning"}
                        and str(path) not in planned_paths
                        and not path.is_file()
                    ):
                        raise ConfigError(f"{entry['action']} requires a raw manifest file: {path}")
    if snapshots:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ConfigError("asset downloads require the diffusers extra") from exc
        for entry, destination in snapshots:
            logger.info(f"Preparing {entry['repo_id']}@{entry['revision']}")
            try:
                snapshot_download(
                    repo_id=entry["repo_id"],
                    revision=entry["revision"],
                    local_dir=str(destination),
                    max_workers=4,
                    **({"repo_type": entry["repo_type"]} if "repo_type" in entry else {}),
                    **_snapshot_options(entry),
                )
            except Exception as exc:
                # HTTP exception text can expose signed URLs or credentials.
                raise ConfigError(
                    f"download failed for {entry['repo_id']} ({type(exc).__name__}); "
                    "check HF_TOKEN/login, model license access and cache space"
                ) from None
            if "manifest_file" in entry and not (destination / str(entry["manifest_file"])).is_file():
                raise ConfigError(f"dataset snapshot lacks its manifest: {entry['manifest_file']}")
    for entry, destination in prompts:
        if "action" in entry:
            _prepare_transformation(entry, destination)
            continue
        if destination.exists():
            if _hash(destination) != entry["sha256"]:
                raise ConfigError(f"prepared prompt manifest is corrupted: {destination}")
            continue
        logger.info(f"Preparing {entry['env']}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temporary:
            source = Path(temporary) / "source"
            try:
                with (
                    urllib.request.urlopen(str(entry["url"]), timeout=30) as response,
                    source.open("wb") as out,
                ):
                    total = 0
                    while block := response.read(1024 * 1024):
                        total += len(block)
                        if total > _MAX_SOURCE_BYTES:
                            raise ConfigError("prompt download exceeds 16 MiB")
                        out.write(block)
            except OSError as exc:
                raise ConfigError(f"prompt download failed ({type(exc).__name__})") from None
            if _hash(source) != entry["source_sha256"]:
                raise ConfigError("downloaded prompt source SHA256 differs")
            staged = Path(temporary) / "prompts.jsonl"
            if entry["format"] == "vidprom_ids":
                _vidprom_manifest(source, staged, entry["ids"])
                record: dict[str, object] = {"sha256": _hash(staged)}
            else:
                record = prepare(
                    source, staged, format=str(entry["format"]), prefix=str(entry["prefix"])
                )
            if record["sha256"] != entry["sha256"]:
                raise ConfigError("converted prompt manifest SHA256 differs")
            try:
                os.link(staged, destination)
            except FileExistsError:
                if _hash(destination) != entry["sha256"]:
                    raise ConfigError(
                        "concurrent prompt preparation published a different manifest"
                    )


def _bind_hash(entry: dict[str, object], path: Path) -> str:
    return _bind_hash_with(entry, path, hash_fn=_hash)


def _check_files(directory: Path, files: object, *, hashes: bool = True) -> None:
    _check_files_with(directory, files, hashes=hashes, hash_fn=_hash)


def _fixed_images(
    source: Path, stage: Path, format: str, *, image_root: str | Path | None = None
) -> None:
    _fixed_images_with(source, stage, format, image_root=image_root, hash_fn=_hash)


def _prepare_transformation(entry: dict[str, object], destination: Path) -> None:
    _prepare_transformation_with(entry, destination, hash_fn=_hash)


__all__ = [
    "AssetEntry",
    "AssetPlan",
    "_bind_hash",
    "_check_files",
    "_check_text_view",
    "_fixed_images",
    "_hash",
    "_prepare_transformation",
    "_progress_rows",
    "_required_path",
    "_vidprom_manifest",
    "_write_jsonl",
    "environment_bindings",
    "plan_environment",
    "prepare_assets",
    "validate_assets",
    "validate_bindings",
]
