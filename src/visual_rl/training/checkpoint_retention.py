"""Conservative advisory retention of explicitly registered checkpoints under a dedicated per-root flock."""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from visual_rl.training.checkpoint_format import DCP_MODEL_FORMATS
from visual_rl.training.checkpoint_io import atomic_json, file_digest

_STEM = re.compile(r"step-[0-9]{9,}-[0-9a-f]{32}\Z")
_REGISTRY = ".checkpoint-retention.json"
_LOCK = ".checkpoint-retention.lock"
# FSDP2 DCP model states: every parameter (v1), or trainable parameters and
# buffers only, with frozen parameters supplied by the configured base model.


class _CleanupWorker:
    """Single permanent daemon thread holding one replaceable retention job so filesystem stalls never block training ranks."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._pending: dict[str, object] | None = None
        self._busy = False

    def enqueue(self, job: dict[str, object]) -> None:
        with self._condition:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="checkpoint-retention", daemon=True)
                self._thread.start()
            self._pending = job
            self._condition.notify()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None)
                job, self._pending = self._pending, None
                self._busy = True
            try:
                assert job is not None
                retain_checkpoints(job["root"], job["receipt"], identity=job["identity"],
                                   keep_last=job["keep_last"])
            except Exception as exc:
                _warn(exc)
            finally:
                with self._condition:
                    self._busy = False
                    self._condition.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        """Bounded observation for tests only; save/exit never waits for IO."""
        with self._condition:
            return self._condition.wait_for(lambda: not self._busy and self._pending is None,
                                            timeout=timeout)


_WORKER = _CleanupWorker()


def enqueue_retention(
    root: str | Path,
    receipt: str | Path,
    *,
    identity: dict[str, object],
    keep_last: int | None,
) -> None:
    """Best-effort enqueue with no IO, tensor/model ownership or collective."""
    if keep_last is None:
        return
    try:
        # JSON roundtrip accepts only metadata and detaches mutable layout lists.
        job = json.loads(json.dumps({"root": str(root), "receipt": str(receipt),
                                    "identity": identity, "keep_last": keep_last}, allow_nan=False))
        _WORKER.enqueue(job)
    except Exception as exc:
        _warn(exc)


def validate_keep_last(keep_last: object) -> None:
    if keep_last is not None and (type(keep_last) is not int or keep_last <= 0):
        raise ValueError("keep_last must be None or a positive integer")


def _safe_path(path: Path) -> Path:
    path = path.absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("retention rejects symlink paths")
    return path


def _json(path: Path) -> dict[str, object]:
    _safe_path(path)
    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("retention metadata is not a bounded regular file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("retention metadata must be an object")
    return value


def _checked_file(path: Path, record: object) -> None:
    _safe_path(path)
    if (not isinstance(record, dict) or record.get("file") != path.name
            or not path.is_file() or path.stat().st_size != record.get("bytes")
            or file_digest(path) != record.get("sha256")):
        raise ValueError("retention payload integrity differs")


def _snapshot(root: Path, entry: dict[str, object]) -> tuple[Path, list[Path]]:
    """Return only exact owned files, after validating the entire snapshot."""
    identity = entry["identity"]
    name = entry["receipt"]
    if not isinstance(name, str):
        raise ValueError("invalid retention receipt")
    if identity["kind"] == "local":
        stem = name.removesuffix(".json")
        if name != stem + ".json" or not _STEM.fullmatch(stem):
            raise ValueError("invalid local retention receipt")
        receipt = root / name
    else:
        stem = name.removesuffix("/manifest.json")
        if name != stem + "/manifest.json" or not _STEM.fullmatch(stem):
            raise ValueError("invalid distributed retention receipt")
        receipt = root / stem / "manifest.json"
    record = _json(receipt)
    schema = 2 if record.get("model_format") in DCP_MODEL_FORMATS else 1
    if (file_digest(receipt) != entry["sha256"] or record.get("schema_version") != schema
            or record.get("config_sha256") != identity["config_sha256"]):
        raise ValueError("retention receipt identity differs")
    if identity["kind"] == "local":
        payload = root / (stem + ".pt")
        if record.get("optimizer_step") != int(stem.split("-")[1]):
            raise ValueError("retention step differs")
        _checked_file(payload, record)
        return receipt, [payload, receipt]
    kind = identity["kind"]
    if kind not in {"ddp", "fsdp-local"} or record.get("kind") != kind:
        raise ValueError("retention kind differs")
    topology = identity["topology"]
    world = topology["world_size"]
    if type(world) is not int or world <= 0:
        raise ValueError("invalid retention topology")
    if kind == "ddp" and record.get("world_size") != world:
        raise ValueError("retention topology differs")
    if kind == "fsdp-local" and record.get("layout") != topology:
        raise ValueError("retention layout differs")
    if (record["counts"]["optimizer_steps"] != int(stem.split("-")[1])
            or len(record["ranks"]) != world):
        raise ValueError("retention rank/step differs")
    pairs = [(f"rank-{rank:05d}", value) for rank, value in enumerate(record["ranks"])]
    if kind == "ddp":
        pairs.append(("shared", record["shared"]))
    files = [receipt]
    for prefix, value in pairs:
        payload = receipt.parent / (prefix + ".pt")
        metadata = receipt.parent / (prefix + ".record.json")
        _checked_file(payload, value)
        if _json(metadata) != value:
            raise ValueError("retention rank receipt differs")
        files.extend([payload, metadata])
    if schema == 2:
        directory = _safe_path(receipt.parent / "distributed")
        records = record.get("distributed_files", [])
        if not records:
            raise ValueError("missing DCP retention records")
        for item in records:
            name = item["file"]
            if not isinstance(name, str) or Path(name).parts != ("distributed", Path(name).name):
                raise ValueError("invalid DCP retention filename")
            payload = directory / Path(name).name
            _checked_file(payload, {**item, "file": payload.name})
            files.append(payload)
        if set(directory.iterdir()) != {p for p in files if p.parent == directory}:
            raise ValueError("DCP directory contains unowned artifacts")
    if {p.name for p in receipt.parent.iterdir()} != {p.relative_to(receipt.parent).parts[0] for p in files}:
        raise ValueError("retention directory contains unowned artifacts")
    return receipt, files


def _warn(exc: Exception) -> None:
    # Cleanup is advisory even when a caller promotes warnings to exceptions.
    with suppress(RuntimeWarning):
        warnings.warn(f"checkpoint retention skipped: {exc}", RuntimeWarning, stacklevel=3)


@contextmanager
def _retention_lock(root: Path) -> Iterator[None]:
    """Acquire a nonblocking per-root flock without unlinking the lock inode so stalled workers cannot be bypassed."""
    path = _safe_path(root / _LOCK)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("retention lock requires a regular, non-hardlinked file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def retain_checkpoints(
    root: str | Path,
    receipt: str | Path,
    *,
    identity: dict[str, object],
    keep_last: int | None,
) -> None:
    """Perform advisory checkpoint retention under a nonblocking per-root flock, skipping roots whose lock is already held."""
    if keep_last is None:
        return
    try:
        root = _safe_path(Path(root).absolute())
        with _retention_lock(root):
            _retain_locked(root, receipt, identity=identity, keep_last=keep_last)
    except Exception as exc:
        _warn(exc)


def _retain_locked(
    root: str | Path,
    receipt: str | Path,
    *,
    identity: dict[str, object],
    keep_last: int | None,
) -> None:
    """Prune registered snapshots by publication order while always protecting the current receipt and active latest pointer."""
    if keep_last is None:
        return
    try:
        root = _safe_path(Path(root).absolute())
        receipt = _safe_path(Path(receipt).absolute())
        registry = root / _REGISTRY
        if registry.exists() or registry.is_symlink():
            state = _json(registry)
            if state.get("schema_version") != 1 or state.get("root") != str(root):
                raise ValueError("foreign retention registry")
            entries = state["entries"]
            if not isinstance(entries, list):
                raise ValueError("invalid retention entries")
        else:
            entries = []
        latest = _json(root / "latest.json")
        current = receipt.relative_to(root).as_posix()
        latest_name = latest.get("receipt", latest.get("manifest"))
        if latest_name != current:
            raise ValueError("current checkpoint is not published latest")
        entry = {"receipt": current, "sha256": file_digest(receipt), "identity": identity}
        _snapshot(root, entry)
        entries = [item for item in entries if item["receipt"] != current] + [entry]
        state = {"schema_version": 1, "root": str(root), "entries": entries}
        atomic_json(registry, state)
        eligible = []
        for item in entries:
            if item["identity"] != identity:
                continue
            try:
                candidate, files = _snapshot(root, item)
                eligible.append((item, candidate, files))
            except Exception as exc:
                _warn(exc)
        for item, candidate, files in eligible[:-keep_last]:
            latest = _json(root / "latest.json")
            if item["receipt"] in {current, latest.get("receipt"), latest.get("manifest")}:
                continue
            try:
                # Revalidate immediately before exact-file unlink; never recurse.
                candidate, files = _snapshot(root, item)
                # Hashing can be slow while training publishes a newer latest.
                latest = _json(root / "latest.json")
                if item["receipt"] in {current, latest.get("receipt"), latest.get("manifest")}:
                    continue
                for path in files:
                    _safe_path(path).unlink()
                if identity["kind"] != "local":
                    for directory in {path.parent for path in files if path.parent != candidate.parent}:
                        _safe_path(directory).rmdir()
                    candidate.parent.rmdir()
                entries.remove(item)
            except Exception as exc:
                _warn(exc)
        atomic_json(registry, state)
    except Exception as exc:
        _warn(exc)
