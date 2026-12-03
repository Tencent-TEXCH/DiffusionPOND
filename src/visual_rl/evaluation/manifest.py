"""Content-addressed evaluation records with explicit expected sample identities."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from visual_rl.rewards.scalar import ScoreResult, finite_number


def relative_path(value: object, *, allow_empty: bool = False) -> str:
    """Validate canonical, decoded POSIX paths. URLs and traversal are not paths."""
    if value == "" and allow_empty:
        return value
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or ":" in value
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
        or any(p in ("", ".", "..") for p in value.split("/"))
    ):
        raise ValueError("expected canonical relative POSIX path without traversal")
    return value


def _integer(value: object, name: str, minimum: int = 0) -> None:
    # Keep JSON identities exact in browsers, including seeds.
    if type(value) is not int or not minimum <= value <= 2**53 - 1:
        raise ValueError(f"{name} must be a JavaScript-safe integer >= {minimum}")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")


def canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )


def file_digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def resolve_media(root: str | Path, path: str) -> Path:
    relative_path(path)
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("media root must be a directory")
    candidate = root.joinpath(*path.split("/"))
    # Refuse links, including dangling links; publish only files under this root.
    current = root
    for part in path.split("/"):
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink media paths are not allowed")
    candidate.resolve().relative_to(root)
    return candidate


def file_sha256(path: str | Path, *, max_bytes: int = 256 * 1024 * 1024) -> str:
    """Bound bytes read; callers must isolate I/O for hung remote filesystems."""
    _integer(max_bytes, "max_bytes", 1)
    info = Path(path).stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0 or info.st_size > max_bytes:
        raise ValueError("media must be a nonempty regular file within max_bytes")
    digest, size = hashlib.sha256(), 0
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(min(1024 * 1024, max_bytes + 1 - size))
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise ValueError("media exceeds max_bytes")
            digest.update(chunk)
    after = Path(path).stat()
    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ) or size != info.st_size:
        raise ValueError("media changed during hashing")
    return digest.hexdigest()


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    prompt: str
    seed: int
    optimizer_step: int
    framecount: int
    fps: float
    path: str
    content_sha256: str | None
    scores: ScoreResult | None = None

    def __post_init__(self) -> None:
        _text(self.sample_id, "sample_id")
        _text(self.prompt, "prompt")
        for key in ("seed", "optimizer_step", "framecount"):
            _integer(getattr(self, key), key, 1 if key == "framecount" else 0)
        object.__setattr__(self, "fps", finite_number(self.fps, "fps"))
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        relative_path(self.path)
        if self.content_sha256 is not None and (
            not isinstance(self.content_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.content_sha256)
        ):
            raise ValueError("content_sha256 must be a lowercase SHA-256 or None")
        if self.scores is not None:
            # Snapshot scalar provenance; tensors and inconsistent hand-built results fail closed.
            object.__setattr__(self, "scores", ScoreResult.from_dict(self.scores.to_dict()))

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    def _payload(self) -> dict[str, object]:
        return {
            k: getattr(self, k)
            for k in (
                "sample_id",
                "prompt",
                "seed",
                "optimizer_step",
                "framecount",
                "fps",
                "path",
                "content_sha256",
            )
        }

    def to_dict(self) -> dict[str, object]:
        data = dict(
            self._payload(),
            prompt_sha256=self.prompt_sha256,
            scores=None if self.scores is None else self.scores.to_dict(),
        )
        return dict(data, record_sha256=file_digest(data))

    @classmethod
    def from_file(
        cls, *, media_root: str | Path, max_bytes: int = 256 * 1024 * 1024, **fields: object
    ) -> SampleRecord:
        path = resolve_media(media_root, fields["path"])
        return cls(content_sha256=file_sha256(path, max_bytes=max_bytes), **fields)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SampleRecord:
        fields = dict(data)
        fields.pop("prompt_sha256", None)
        fields.pop("record_sha256", None)
        if fields.get("scores") is not None:
            fields["scores"] = ScoreResult.from_dict(fields["scores"])
        record = cls(**fields)
        if record.to_dict() != data:
            raise ValueError("sample content/identity/provenance hash mismatch")
        return record


@dataclass(frozen=True)
class EvaluationManifest:
    optimizer_step: int
    expected_sample_ids: tuple[str, ...]
    samples: tuple[SampleRecord, ...]

    def __post_init__(self) -> None:
        _integer(self.optimizer_step, "optimizer_step")
        if isinstance(self.expected_sample_ids, str):
            raise ValueError("expected_sample_ids must be a sequence, not text")
        object.__setattr__(self, "expected_sample_ids", tuple(self.expected_sample_ids))
        object.__setattr__(self, "samples", tuple(self.samples))
        for key in self.expected_sample_ids:
            _text(key, "expected sample_id")
        if not self.expected_sample_ids or len(set(self.expected_sample_ids)) != len(
            self.expected_sample_ids
        ):
            raise ValueError("expected sample IDs must be nonempty and unique")
        ids = [s.sample_id for s in self.samples]
        if len(ids) != len(set(ids)) or not set(ids) <= set(self.expected_sample_ids):
            raise ValueError("duplicate or unexpected sample identity")
        if any(s.optimizer_step != self.optimizer_step for s in self.samples):
            raise ValueError("sample optimizer_step differs from manifest")

    def to_dict(self) -> dict[str, object]:
        # Order is presentation only, never identity or digest input.
        return {
            "schema_version": 1,
            "optimizer_step": self.optimizer_step,
            "expected_sample_ids": sorted(self.expected_sample_ids),
            "samples": [s.to_dict() for s in sorted(self.samples, key=lambda s: s.sample_id)],
        }

    @property
    def sha256(self) -> str:
        return file_digest(self.to_dict())

    def to_json(self) -> str:
        return canonical_json(dict(self.to_dict(), manifest_sha256=self.sha256)) + "\n"

    @classmethod
    def from_json(cls, text: str) -> EvaluationManifest:
        def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result

        data = json.loads(text, object_pairs_hook=unique)
        if set(data) != {
            "schema_version",
            "optimizer_step",
            "expected_sample_ids",
            "samples",
            "manifest_sha256",
        }:
            raise ValueError("invalid manifest schema")
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("unsupported manifest schema version")
        if not isinstance(data["expected_sample_ids"], list) or not isinstance(
            data["samples"], list
        ):
            raise ValueError("manifest identities and samples must be arrays")
        result = cls(
            data["optimizer_step"],
            tuple(data["expected_sample_ids"]),
            tuple(SampleRecord.from_dict(s) for s in data["samples"]),
        )
        if result.sha256 != data["manifest_sha256"]:
            raise ValueError("manifest hash mismatch")
        return result


@dataclass(frozen=True)
class SampleAudit:
    sample_id: str
    media_status: str
    scores_present: bool
    detail: str = ""

    @property
    def complete(self) -> bool:
        return self.media_status == "verified" and self.scores_present


@dataclass(frozen=True)
class EvaluationAudit:
    manifest_sha256: str
    samples: tuple[SampleAudit, ...]

    @property
    def complete(self) -> bool:
        return bool(self.samples) and all(s.complete for s in self.samples)

    @property
    def completed_count(self) -> int:
        return sum(s.complete for s in self.samples)


def audit_manifest(
    manifest: EvaluationManifest, *, media_root: str | Path, max_bytes: int = 256 * 1024 * 1024
) -> EvaluationAudit:
    """Audit all expected evaluation manifest samples and file digests without invoking a video decoder."""
    by_id = {s.sample_id: s for s in manifest.samples}
    audits = []
    for sample_id in manifest.expected_sample_ids:
        s = by_id.get(sample_id)
        if s is None:
            audits.append(SampleAudit(sample_id, "missing_record", False))
            continue
        status, detail = "verified", ""
        try:
            actual = file_sha256(resolve_media(media_root, s.path), max_bytes=max_bytes)
            if s.content_sha256 is None:
                status = "missing_hash"
            elif actual != s.content_sha256:
                status = "hash_mismatch"
        except FileNotFoundError:
            status = "missing_file"
        except (OSError, ValueError) as exc:
            status, detail = "unreadable_file", str(exc)
        audits.append(SampleAudit(sample_id, status, s.scores is not None, detail))
    return EvaluationAudit(manifest.sha256, tuple(audits))
