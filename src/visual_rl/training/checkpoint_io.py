"""Atomic, checksummed file IO shared by checkpoint and artifact publishers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Protocol

import torch


class Stateful(Protocol):
    """Serializable training component with state_dict checkpoint hooks."""

    def state_dict(self) -> dict[str, object]: ...
    def load_state_dict(self, state: dict[str, object]) -> None: ...


def atomic_json(path: Path, value: dict[str, object]) -> None:
    """Publish JSON, confirming ambiguous NFS rename failures by exact readback."""
    payload = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, path)
        except FileNotFoundError:
            # NFS may commit rename, lose the reply, then retry a missing source.
            # An existing file alone is insufficient: require the exact payload.
            if not path.is_file() or path.read_bytes() != payload:
                raise
    finally:
        Path(temporary).unlink(missing_ok=True)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_state(path: Path, state: dict[str, object]) -> dict[str, object]:
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        checksum = file_digest(Path(temporary))
        size = Path(temporary).stat().st_size
        try:
            os.replace(temporary, path)
        except FileNotFoundError:
            # As with atomic_json, NFS may commit rename before losing its
            # reply. Accept only the exact state we already checksummed.
            if (not path.is_file() or path.stat().st_size != size
                    or file_digest(path) != checksum):
                raise
        return {"file": path.name, "sha256": checksum, "bytes": size}
    finally:
        Path(temporary).unlink(missing_ok=True)
