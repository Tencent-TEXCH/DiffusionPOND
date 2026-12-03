"""Strict, composable experiment configuration without executable config files."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from visual_rl.data import PromptDataset, file_sha256
from visual_rl.schema import ConfigError as ConfigError
from visual_rl.schema.assets import validate_assets
from visual_rl.schema.document import canonical_pond_options, merge_documents, read_document
from visual_rl.schema.sections import (
    Component,
    Data,
    Evaluation,
    Reward,
    Runtime,
    Sampling,
    Training,
    _artifact_due,
    _finite,
    _positive_int,
    _update_steps,
)
from visual_rl.schema.wan import canonical_options


def _expand(value: object) -> object:
    if isinstance(value, str):

        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ConfigError(f"required environment variable is unset: {name}")
            return os.environ[name]

        return re.sub(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}", substitute, value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, item in value.items():
            optional_hash = (
                re.fullmatch(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}", item)
                if key in {"sha256", "manifest_sha256"} and isinstance(item, str)
                else None
            )
            result[key] = (
                None if optional_hash and optional_hash[1] not in os.environ else _expand(item)
            )
        return result
    return value


def _parse(cls: type[object], data: object) -> object:
    if not isinstance(data, dict):
        raise ConfigError(f"{cls.__name__} must be a mapping")
    extra = set(data) - {f.name for f in fields(cls)}
    if extra:
        raise ConfigError(f"unknown {cls.__name__} keys: {sorted(extra)}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"invalid {cls.__name__}: {exc}") from exc


@dataclass(frozen=True)
class Experiment:
    name: str
    task: str
    algorithm: Component
    model: Component
    reward: Reward
    sampling: Sampling
    training: Training
    evaluation: Evaluation
    runtime: Runtime
    seed: int = 42
    schema_version: int = 1
    provenance: dict[str, object] = field(default_factory=dict)
    data: Data | None = None
    assets: dict[str, object] = field(default_factory=dict)
    _checkpoint_identity: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.name
        ):
            raise ConfigError("name must be a filesystem-safe experiment identifier")
        if self.task not in ("t2i", "t2v", "i2v"):
            raise ConfigError("task must be t2i, t2v or i2v")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ConfigError("unsupported schema_version")
        _positive_int(self.seed, "seed", zero=True)
        if self.seed >= 2**32:
            raise ConfigError("seed must be smaller than 2**32")
        if not isinstance(self.provenance, dict):
            raise ConfigError("provenance must be a mapping")
        validate_assets(self.assets)
        if self.algorithm.name == "refl" and self.sampling.samples_per_prompt != 1:
            raise ConfigError("the supported ReFL recipe requires K=1")
        if self.task == "t2i" and self.sampling.frames != 1:
            raise ConfigError("T2I requires sampling.frames=1")
        if any(
            step > self.training.max_updates
            for step in (*self.evaluation.at_updates, *self.runtime.checkpoint_at_updates)
        ):
            raise ConfigError("explicit artifact steps must not exceed training.max_updates")

    def to_dict(self) -> dict[str, object]:
        document = asdict(self)
        document.pop("_checkpoint_identity")
        if not self.assets:
            document.pop("assets")
        if not self.runtime.wandb:
            document["runtime"].pop("wandb")
        if self.runtime.max_consecutive_no_signal_rollouts is None:
            document["runtime"].pop("max_consecutive_no_signal_rollouts")
        return document

    def fingerprint(self) -> str:
        return self._checkpoint_identity or config_fingerprint(self.to_dict())

    def execution_fingerprint(self) -> str:
        document = self.to_dict()
        document.pop("assets", None)
        return hashlib.sha256(
            json.dumps(document, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


def validate_replay_request(c: Experiment, resume: str | Path | None) -> None:
    if (
        resume is None
        and c.algorithm.name == "pond"
        and "generator_replay_clean_step" in c.algorithm.options
    ):
        raise ConfigError(
            "generator_replay_clean_step is legacy and can only be used to resume an old run"
        )


def pond_replay_options(
    options: dict[str, object], model_name: str | None
) -> dict[str, object]:
    return {
        "generator_renoise_time_strategy": "last",
        "generator_replay_noise_strategy": "exact" if model_name == "wan_causal" else "random",
        **canonical_pond_options(options),
    }


def resume_signature(document: dict[str, object]) -> str:
    """Compare training semantics separately from explicitly operational choices."""
    document = dict(document)
    document.pop("assets", None)
    document["runtime"] = dict(document.get("runtime", {}))
    for key in (
        "output_dir",
        "checkpoint_keep",
        "checkpoint_every",
        "checkpoint_at_updates",
        "log",
        "wandb",
        "max_consecutive_no_signal_rollouts",
    ):
        document["runtime"].pop(key, None)
    document["training"] = dict(document.get("training", {}))
    document["training"].pop("max_updates", None)
    algorithm = document.get("algorithm", {})
    if algorithm.get("name") == "pond":
        options = pond_replay_options(
            algorithm.get("options", {}), document.get("model", {}).get("name")
        )
        document["algorithm"] = {**algorithm, "options": options}
    model = document.get("model", {})
    if model.get("name") in ("wan_t2v", "wan_causal"):
        document["model"] = {**model, "options": canonical_options(model.get("options", {}))}
    document["evaluation"] = dict(document.get("evaluation", {}))
    for key in ("every_updates", "at_updates", "retain_all"):
        document["evaluation"].pop(key, None)
    return config_fingerprint(document)


def config_fingerprint(document: dict[str, object]) -> str:
    """Exclude retention and liveness budgets, including for legacy checkpoints."""
    document = dict(document)
    document.pop("assets", None)
    document["runtime"] = dict(document.get("runtime", {}))
    document["runtime"].pop("checkpoint_keep", None)
    document["runtime"].pop("max_consecutive_no_signal_rollouts", None)
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def load_config(path: str | Path, overrides: dict[str, object] | None = None) -> Experiment:
    expanded = _expand(merge_documents(read_document(Path(path)), overrides or {}))
    assert isinstance(expanded, dict)
    data = expanded

    for section, path_key, sha_key in (
        ("data", "manifest", "sha256"),
        ("evaluation", "manifest", "manifest_sha256"),
    ):
        spec = data.get(section)
        if (
            isinstance(spec, dict)
            and spec.get(path_key)
            and not spec.get(sha_key)
            and Path(spec[path_key]).is_file()
        ):
            spec[sha_key] = (
                PromptDataset.load(spec[path_key], task="i2v").sha256
                if section == "evaluation" and data.get("task") == "i2v"
                else file_sha256(spec[path_key])
            )
    for name, cls in (("algorithm", Component), ("model", Component), ("reward", Reward)):
        value = data.get(name)
        if isinstance(value, str) and cls is Component:
            value = {"name": value}
        data[name] = _parse(cls, value)
    for name, cls in (
        ("sampling", Sampling),
        ("training", Training),
        ("evaluation", Evaluation),
        ("runtime", Runtime),
    ):
        data[name] = _parse(cls, data.get(name, {}))
    if data.get("data") is not None:
        data["data"] = _parse(Data, data["data"])
    result = _parse(Experiment, data)
    assert isinstance(result, Experiment)
    try:
        result.fingerprint()
    except (ValueError, TypeError, RecursionError) as exc:
        raise ConfigError("configuration must contain finite JSON-compatible values") from exc
    return result


__all__ = [
    "Component",
    "ConfigError",
    "Data",
    "Evaluation",
    "Experiment",
    "Reward",
    "Runtime",
    "Sampling",
    "Training",
    "_artifact_due",
    "_finite",
    "_positive_int",
    "_update_steps",
    "pond_replay_options",
    "config_fingerprint",
    "load_config",
    "resume_signature",
    "validate_replay_request",
]
