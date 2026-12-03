"""Transformation, manifest extraction, and verification helpers for asset preparation."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
import tempfile
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from visual_rl.data import Prompt, PromptDataset
from visual_rl.models import convert_wan, hunyuan_assets
from visual_rl.models.prepare_hunyuan import prepare_text_encoder_view
from visual_rl.schema import ConfigError
from visual_rl.schema.assets import relative_asset_path

logger = logging.getLogger(__name__)
MAX_SOURCE_BYTES = 16 * 1024 * 1024


class HashFn(Protocol):
    """SHA256 digest function injectable for tests."""

    def __call__(self, path: Path) -> str: ...


def write_jsonl(output: Path, rows: Sequence[dict[str, object]]) -> None:
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n"
            )


def vidprom_manifest(source: Path, output: Path, ids: Sequence[str]) -> None:
    """Extract the already-frozen UUID order, never rerun data selection."""
    selected: dict[str, dict[str, str]] = {}
    with source.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("uuid") in ids:
                if row["uuid"] in selected or not row.get("prompt", "").strip():
                    raise ConfigError("duplicate or empty selected VidProM source row")
                text = " ".join(row["prompt"].split())
                normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
                selected[row["uuid"]] = {
                    "sample_id": hashlib.sha256(normalized.encode()).hexdigest(),
                    "prompt": text,
                }
    if set(selected) != set(ids):
        raise ConfigError("pinned VidProM source lacks frozen evaluation UUIDs")
    write_jsonl(output, [selected[i] for i in ids])


def required_path(entry: dict[str, object], key: str) -> Path:
    name = entry[key]
    assert isinstance(name, str)
    if name not in os.environ:
        raise ConfigError(f"{entry['action']} requires {name}")
    return Path(os.environ[name]).expanduser().absolute()


def bind_hash(entry: dict[str, object], path: Path, *, hash_fn: HashFn) -> str:
    digest = hash_fn(path)
    name = entry["sha_env"]
    assert isinstance(name, str)
    if name in os.environ and os.environ[name] != digest:
        raise ConfigError(f"{name} differs from the prepared/custom manifest: {path}")
    os.environ[name] = digest
    return digest


def check_files(
    directory: Path, files: object, *, hashes: bool = True, hash_fn: HashFn
) -> None:
    if not isinstance(files, list) or not files:
        raise ConfigError(f"missing preparation inventory: {directory}")
    seen: set[str] = set()
    for index, row in enumerate(files):
        if index % 100 == 0:
            logger.info(f"Validating prepared files {index}/{len(files)}: {directory}")
        if (
            not isinstance(row, dict)
            or not relative_asset_path(row.get("path"))
            or row["path"] in seen
        ):
            raise ConfigError(f"invalid preparation inventory: {directory}")
        seen.add(row["path"])
        path = directory / row["path"]
        if path.stat().st_size != row["size"] or (hashes and hash_fn(path) != row["sha256"]):
            raise ConfigError(f"prepared asset is corrupted: {path}")


def check_text_view(directory: Path, model: Path) -> None:
    receipt = json.loads((directory / "asset-view.json").read_text())
    if receipt["source"] != str(model.resolve(strict=True)) or receipt["weights_copied"] is not False:
        raise ConfigError("native text view source differs")
    for encoder, files in receipt["files"].items():
        if encoder not in {"text_encoder", "text_encoder_2"}:
            raise ConfigError("invalid native text view inventory")
        for name, target in files.items():
            link = directory / encoder / name
            if (
                not relative_asset_path(name)
                or not link.is_symlink()
                or link.resolve(strict=True) != Path(target)
            ):
                raise ConfigError(f"native text view link differs: {link}")


def fixed_images(
    source: Path,
    stage: Path,
    format: str,
    *,
    image_root: str | Path | None = None,
    hash_fn: HashFn,
) -> None:
    """Copy fixed bytes and preserve prompt IDs/order; no image synthesis or recoding."""
    if source.stat().st_size > MAX_SOURCE_BYTES:
        raise ConfigError("fixed-image manifest exceeds 16 MiB")
    if format == "wan_validation":
        payload = json.loads(source.read_text())
        checksum = hashlib.sha256(
            json.dumps(
                {k: v for k, v in payload.items() if k != "checksum"},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode()
        ).hexdigest()
        if (
            payload.get("schema_version") != "wan-i2v-formal-validation/v1"
            or payload.get("checksum") != checksum
        ):
            raise ConfigError("Wan validation provenance checksum differs")
        rows: list[dict[str, object]] = [
            {
                "sample_id": row["id"],
                "prompt": row["prompt"],
                "image": str(
                    (
                        Path(image_root) / Path(row["image"]).name
                        if image_root is not None
                        else source.parent / row["image"]
                    ).resolve()
                ),
                "image_sha256": row["image_sha256"],
            }
            for row in payload["samples"]
        ]
        converted = stage / "raw.jsonl"
        write_jsonl(converted, rows)
        dataset = PromptDataset.load(converted, expected_sha256=hash_fn(converted), task="i2v")
        converted.unlink()
    else:
        if image_root is not None:
            raise ConfigError("image_root relocation requires a checksummed Wan validation manifest")
        dataset = PromptDataset.load(source, expected_sha256=hash_fn(source), task="i2v")
    images = stage / "images"
    images.mkdir()
    records: list[dict[str, object]] = []
    for index, row in enumerate(dataset.rows):
        assert row.image is not None
        target = images / f"{index:06d}{row.image.suffix.lower()}"
        shutil.copyfile(row.image, target)
        # Source could change during copy; validate against the loaded dataset, not fresh source bytes.
        expected = row.image_sha256
        if hash_fn(target) != expected:
            raise ConfigError("fixed reference image changed during copying")
        record: dict[str, object] = {
            "sample_id": row.sample_id,
            "prompt": row.text,
            "image": f"images/{target.name}",
            "image_sha256": expected,
        }
        if row.metadata is not None:
            record["metadata"] = row.metadata
        records.append(record)
    write_jsonl(stage / "prompts.jsonl", records)
    PromptDataset.load(
        stage / "prompts.jsonl", expected_sha256=hash_fn(stage / "prompts.jsonl"), task="i2v"
    )


def progress_rows(rows: Sequence[Prompt]) -> Iterator[Prompt]:
    for index, row in enumerate(rows):
        if index % 100 == 0:
            logger.info(f"Hunyuan conditioning {index}/{len(rows)}")
        yield row
    logger.info(f"Hunyuan conditioning {len(rows)}/{len(rows)}")


def prepare_transformation(
    entry: dict[str, object], destination: Path, *, hash_fn: HashFn
) -> None:
    action = entry["action"]
    if action == "manifest_binding":
        bind_hash(entry, destination, hash_fn=hash_fn)
        return
    directory = destination.parent if "sha_env" in entry else destination
    logger.info(f"Preparing {action}: {destination}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        if action == "hunyuan_text_view":
            model = required_path(entry, "model_env")
            if not os.path.lexists(directory):
                prepare_text_encoder_view(model, directory)
            check_text_view(directory, model)
            return
        if action == "wan_transformer":
            source = required_path(entry, "source_env") / str(entry["source_file"])
            config = required_path(entry, "config_env") / str(entry["config_file"])
            if not os.path.lexists(directory):
                convert_wan.convert_checkpoint(
                    source, config, directory, expected_source_sha256=str(entry["source_sha256"])
                )
            receipt = json.loads((directory / "conversion-receipt.json").read_text())
            if (
                receipt.get("schema_version") != "wan-checkpoint-conversion/v1"
                or receipt["source"]["sha256"] != entry["source_sha256"]
                or receipt["config"]["sha256"] != hash_fn(config)
                or receipt["config"]["sha256"] != hash_fn(directory / "config.json")
                or receipt.get("converter", {}).get("diffusers") != convert_wan.DIFFUSERS_VERSION
                or receipt["value_transform"] != "none"
                or receipt["dtype_transform"] != "none"
            ):
                raise ConfigError("Wan conversion receipt differs from pinned source/config")
            # Initial conversion verifies source/tensor bytes. Cached model startup
            # checks inventory/size, not another multi-GB weight scan.
            check_files(directory, receipt["files"], hashes=False, hash_fn=hash_fn)
            return
        source = required_path(entry, "source_env")
        source_digest = hash_fn(source)
        identity: dict[str, object] = {
            "recipe": entry,
            "source": str(source),
            "source_sha256": source_digest,
        }
        model: Path | None = None
        native: Path | None = None
        if action == "hunyuan_conditioning":
            sha_name = str(entry["source_sha_env"])
            if sha_name in os.environ and os.environ[sha_name] != source_digest:
                raise ConfigError(f"{sha_name} differs from raw conditioning input")
            os.environ[sha_name] = source_digest
            model, native = required_path(entry, "model_env"), required_path(entry, "native_env")
            identity.update(
                model=str(model.resolve(strict=True)),
                native=str(native),
                native_revision=hunyuan_assets.NATIVE_REVISION,
            )
        receipt_path = directory / "preparation-receipt.json"
        if os.path.lexists(directory):
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("schema_version") != "video-assets/v1" or receipt["identity"] != identity:
                raise ConfigError(
                    f"prepared asset inputs differ: {directory}; select a new cache/raw path"
                )
            check_files(directory, receipt["files"], hash_fn=hash_fn)
            bind_hash(entry, destination, hash_fn=hash_fn)
            return
        stage = Path(tempfile.mkdtemp(prefix=f".{directory.name}.staging-", dir=directory.parent))
        try:
            if action == "hunyuan_conditioning":
                assert model is not None and native is not None
                dataset = PromptDataset.load(source, expected_sha256=source_digest, task="t2v")
                # Existing preparer creates its own output directory exclusively.
                stage.rmdir()
                hunyuan_assets.prepare_conditioning(
                    SimpleNamespace(rows=progress_rows(dataset.rows)),
                    source_manifest=source,
                    model_root=model,
                    native_root=native,
                    output=stage,
                    device=str(entry["device"]),
                )
            else:
                fixed_images(source, stage, str(entry["format"]), hash_fn=hash_fn)
            if hash_fn(source) != source_digest:
                raise ConfigError("raw manifest changed during preparation")
            files = [
                {
                    "path": str(file.relative_to(stage)),
                    "size": file.stat().st_size,
                    "sha256": hash_fn(file),
                }
                for file in sorted(stage.rglob("*"))
                if file.is_file()
            ]
            receipt = {
                "schema_version": "video-assets/v1",
                "identity": identity,
                "output": str(destination),
                "files": files,
            }
            (stage / receipt_path.name).write_text(
                json.dumps(receipt, sort_keys=True, indent=2) + "\n"
            )
            directory.symlink_to(stage.name, target_is_directory=True)
        except BaseException:
            logger.warning(f"Unpublished video preparation preserved at {stage}")
            raise
        bind_hash(entry, destination, hash_fn=hash_fn)
    except ConfigError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise ConfigError(
            f"{action} failed ({type(exc).__name__}): {destination}; "
            "check input files, native environment and preparation receipts"
        ) from exc
