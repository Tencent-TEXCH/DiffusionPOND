"""Offline CPU-only Wan checkpoint converter to sharded Diffusers 0.33.1 safetensors without tensor math or full state-dict loads.

Publishes atomically via a relative directory symlink without overwriting existing paths; failed staging directories are preserved and reported.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator, KeysView, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

import torch

DIFFUSERS_VERSION = "0.33.1"
SOURCE: dict[str, object] = {
    "repo_id": "lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v",
    "revision": "fef288b326f4fed6d2983b9800c35363da31fcfe",
    "filename": "distill_models/distill_model.safetensors",
    "sha256": "12869d6856085d97cbf502fecbed85d1a67ce108174f95d82547497522479599",
    "size": 32789894024,
}
INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"
RECEIPT_NAME = "conversion-receipt.json"


class TensorSlice(Protocol):
    """Metadata handle returned by safe_open.get_slice."""

    def get_shape(self) -> Sequence[int]: ...


class TensorReader(Protocol):
    """Subset of safe_open used during checkpoint conversion."""

    def keys(self) -> Iterable[str]: ...
    def get_slice(self, name: str) -> TensorSlice: ...
    def get_tensor(self, name: str) -> torch.Tensor: ...


class KeyConverter(Protocol):
    """Diffusers state-dict key renaming helper."""

    __module__: str
    __name__: str

    def __call__(self, state: dict[str, str]) -> dict[str, str]: ...


class MetaModelClass(Protocol):
    """Diffusers model class supporting meta-device instantiation from config."""

    @classmethod
    def from_config(cls, config: dict[str, object]) -> torch.nn.Module: ...


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _write_json(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(_json_bytes(value) + b"\n")


class _ShardedTensors:
    """The safe_open subset this module uses, over an index's shards."""

    def __init__(self, owners: dict[str, TensorReader]) -> None:
        self._owners = owners  # tensor name -> open shard handle

    def keys(self) -> KeysView[str]:
        return self._owners.keys()

    def get_slice(self, name: str) -> TensorSlice:
        return self._owners[name].get_slice(name)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._owners[name].get_tensor(name)


def source_files(source: str | Path) -> list[Path]:
    """Return safetensors shard paths for a single-file or indexed sharded source directory."""
    source_path = Path(source)
    if source_path.is_file():
        return [source_path]
    index = source_path / INDEX_NAME
    if not index.is_file():
        raise ValueError(f"sharded source requires {INDEX_NAME}: {source_path}")
    weight_map = json.loads(index.read_text())["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("sharded source index has no weight map")
    shards = sorted({name for name in weight_map.values()})
    if any(not isinstance(name, str) or Path(name).name != name for name in shards):
        raise ValueError("sharded source index must name plain sibling files")
    return [index, *(source_path / name for name in shards)]


def source_digest(files: Sequence[Path]) -> str:
    """One digest over every source file's name and contents, in a fixed order."""
    if len(files) == 1:
        return file_sha256(files[0])
    return hashlib.sha256(_json_bytes([[f.name, file_sha256(f)] for f in files])).hexdigest()


@contextlib.contextmanager
def open_tensors(source: str | Path, files: Sequence[Path]) -> Iterator[TensorReader]:
    """Open a single file, or every shard of an indexed directory, for reading."""
    from safetensors import safe_open

    if len(files) == 1:
        with safe_open(str(files[0]), framework="pt", device="cpu") as handle:
            yield handle
        return
    weight_map = json.loads(files[0].read_text())["weight_map"]
    with contextlib.ExitStack() as stack:
        handles: dict[str, TensorReader] = {
            path.name: stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for path in files[1:]
        }
        owners: dict[str, TensorReader] = {}
        for name, shard in weight_map.items():
            handle = handles[shard]
            if name not in handle.keys():
                raise ValueError(f"sharded source index points {name} at the wrong shard")
            owners[name] = handle
        stored = {key for handle in handles.values() for key in handle.keys()}
        if stored != set(owners):
            raise ValueError("sharded source shards and index disagree")
        yield _ShardedTensors(owners)


def _native_converter() -> tuple[MetaModelClass, KeyConverter]:
    import diffusers

    if diffusers.__version__ != DIFFUSERS_VERSION:
        raise RuntimeError(
            f"conversion requires diffusers=={DIFFUSERS_VERSION}; installed {diffusers.__version__}"
        )
    from diffusers import WanTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    return WanTransformer3DModel, convert_wan_transformer_to_diffusers


def rename_keys(keys: Iterable[str], converter: KeyConverter) -> dict[str, str]:
    """Use the official converter on name tokens, including norm2/norm3 swaps."""
    key_list = list(keys)
    converted = converter({key: key for key in key_list})
    if (
        len(set(key_list)) != len(key_list)
        or not isinstance(converted, dict)
        or len(converted) != len(key_list)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in converted.items())
        or set(converted.values()) != set(key_list)
    ):
        raise ValueError("lossy/colliding Wan conversion map")
    return converted


def _expected_shapes(
    model_cls: MetaModelClass, config: dict[str, object]
) -> dict[str, tuple[int, ...]]:
    with torch.device("meta"):
        model = model_cls.from_config(config)
    state = model.state_dict()
    if not state or any(value.device.type != "meta" for value in state.values()):
        raise ValueError("Wan architecture validation requires all parameters/buffers on meta")
    return {key: tuple(value.shape) for key, value in state.items()}


def convert_checkpoint(
    source: str | Path,
    original_config: str | Path,
    output_dir: str | Path,
    *,
    expected_source_sha256: str,
    shard_bytes: int = 1024**3,
) -> dict[str, object]:
    """Convert Wan weights into sharded Diffusers format and publish a portable provenance receipt without modifying existing targets."""
    if type(shard_bytes) is not int or shard_bytes <= 0:
        raise ValueError("shard_bytes must be a positive integer")
    if (
        not isinstance(expected_source_sha256, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_source_sha256)
    ):
        raise ValueError("expected_source_sha256 must be a 64-digit SHA256")
    source_path, config_path = Path(source), Path(original_config)
    # Do not resolve the final component: a dangling destination link exists too.
    output = Path(os.path.abspath(output_dir))
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite output: {output}")
    files = source_files(source_path)
    before = [f.stat() for f in files]
    digest = source_digest(files)
    if digest != expected_source_sha256.lower():
        raise ValueError("source SHA256 mismatch; conversion not started")
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    if not isinstance(config, dict):
        raise ValueError("original config must be a Diffusers transformer JSON object")
    model_cls, converter = _native_converter()
    expected = _expected_shapes(model_cls, config)
    converter_identity = {
        "diffusers": DIFFUSERS_VERSION,
        "name": f"{converter.__module__}.{converter.__name__}",
        "source_sha256": hashlib.sha256(inspect.getsource(converter).encode()).hexdigest(),
        "implementation_sha256": file_sha256(__file__),
    }
    from safetensors.torch import save_file

    # Parent must already exist; never create unrelated directory trees.
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    marker = stage / "INCOMPLETE"
    print(f"Wan conversion staging: {stage}", file=sys.stderr, flush=True)
    try:
        marker.write_text("Unpublished conversion. Preserve for inspection; do not load.\n")
        (stage / "config.json").write_bytes(config_bytes)
        weight_map: dict[str, str] = {}
        chunk: dict[str, torch.Tensor] = {}
        total, chunk_bytes, shard = 0, 0, 0

        def flush() -> None:
            nonlocal chunk, chunk_bytes, shard
            if not chunk:
                return
            shard += 1
            filename = f"diffusion_pytorch_model-{shard:05d}.safetensors"
            save_file(chunk, str(stage / filename), metadata={"format": "pt"})
            weight_map.update({key: filename for key in chunk})
            print(f"Wan shard {shard}: {chunk_bytes} tensor bytes", file=sys.stderr, flush=True)
            chunk, chunk_bytes = {}, 0

        with open_tensors(source_path, files) as checkpoint:
            mapping = rename_keys(checkpoint.keys(), converter)
            missing, extra = set(expected) - set(mapping), set(mapping) - set(expected)
            if missing or extra:
                raise ValueError(
                    f"Wan architecture key mismatch: missing={sorted(missing)} extra={sorted(extra)}"
                )
            # Validate ALL shapes from metadata before loading the first tensor.
            for name, old in mapping.items():
                shape = tuple(checkpoint.get_slice(old).get_shape())
                if shape != expected[name]:
                    raise ValueError(
                        f"Wan shape mismatch: {old} -> {name}: {shape} != {expected[name]}"
                    )
            for name, old in sorted(mapping.items()):
                tensor = checkpoint.get_tensor(old)
                size = tensor.numel() * tensor.element_size()
                if chunk and chunk_bytes + size > shard_bytes:
                    flush()
                chunk[name] = tensor
                chunk_bytes += size
                total += size
                del tensor
                if chunk_bytes >= shard_bytes:
                    flush()
            flush()

        def identity(stats: Sequence[os.stat_result]) -> list[tuple[int, int, int, int, int]]:
            return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats]

        if identity(before) != identity([f.stat() for f in files]):
            raise ValueError("source changed during conversion; output not published")
        _write_json(
            stage / INDEX_NAME,
            {"metadata": {"total_size": total}, "weight_map": weight_map},
        )
        # Distinct from total, which counts converted tensor bytes.
        source_size = sum(s.st_size for s in before)
        source_identity: dict[str, object] = {"sha256": digest, "size": source_size}
        if len(files) > 1:
            source_identity["files"] = [f.name for f in files]
        if digest == SOURCE["sha256"] and source_size == SOURCE["size"]:
            source_identity.update(SOURCE)
        receipt: dict[str, object] = {
            "schema_version": "wan-checkpoint-conversion/v1",
            "source": source_identity,
            "config": {
                "sha256": hashlib.sha256(config_bytes).hexdigest(),
                "size": len(config_bytes),
            },
            "converter": converter_identity,
            "mapping_sha256": hashlib.sha256(_json_bytes(mapping)).hexdigest(),
            "value_transform": "none",
            "dtype_transform": "none",
            "tensor_count": len(weight_map),
            "tensor_bytes": total,
            "shard_bytes": shard_bytes,
            "files": [
                {"path": file.name, "size": file.stat().st_size, "sha256": file_sha256(file)}
                for file in sorted(stage.iterdir())
                if file.name != "INCOMPLETE"
            ],
        }
        _write_json(stage / RECEIPT_NAME, receipt)
        marker.unlink()
        # symlink() is atomic and exclusive, unlike rename() over an empty dir.
        os.symlink(stage.name, output, target_is_directory=True)
    except BaseException:
        # The staging name and stderr still identify an incomplete attempt.
        with suppress(OSError):
            marker.write_text("Unpublished conversion. Preserve for inspection; do not load.\n")
        print(
            f"Wan conversion failed; unpublished staging preserved at {stage}",
            file=sys.stderr,
            flush=True,
        )
        raise
    return receipt


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--original-config", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-bytes", type=int, default=1024**3)
    args = parser.parse_args(argv)
    receipt = convert_checkpoint(
        args.source,
        args.original_config,
        args.output_dir,
        expected_source_sha256=args.expected_source_sha256,
        shard_bytes=args.shard_bytes,
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
