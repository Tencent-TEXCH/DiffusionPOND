"""Validate asset recipes without downloads, model imports or environment mutation."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from visual_rl.schema import ConfigError

_ENV = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_TRANSFORMS = {
    "hunyuan_text_view": {"model_env"},
    "hunyuan_conditioning": {"sha_env", "source_env", "source_sha_env", "model_env", "native_env", "device"},
    "wan_transformer": {"source_env", "source_file", "config_env", "config_file", "source_sha256", "revision"},
    "fixed_images": {"sha_env", "source_env", "format"},
}


def relative_asset_path(value: object) -> bool:
    return (isinstance(value, str) and bool(value) and not Path(value).is_absolute()
            and ".." not in Path(value).parts and value != ".")


def validate_assets(spec: object) -> None:
    if not isinstance(spec, dict) or set(spec) - {"defaults", "snapshots", "prompts", "transformations"}:
        raise ConfigError("assets supports defaults, snapshots, prompts and transformations")
    defaults = spec.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ConfigError("assets.defaults must be a mapping")
    names = set()
    for name, value in defaults.items():
        if (not isinstance(name, str) or not _ENV.fullmatch(name) or not isinstance(value, str) or not value
                or any(secret in name for secret in ("TOKEN", "API_KEY", "PASSWORD"))):
            raise ConfigError("asset defaults require nonempty environment values")
        names.add(name)
    schemas = {
        "snapshots": {"env", "repo_id", "revision"},
        "prompts": {"env", "sha_env", "url", "source_sha256", "sha256", "prefix", "format"},
    }
    optional = {"snapshots": {"allow_patterns", "for_env", "repo_type", "manifest_file"},
                "prompts": {"ids", "for_env"}}
    for kind, fields in schemas.items():
        entries = spec.get(kind, [])
        if not isinstance(entries, list):
            raise ConfigError(f"assets.{kind} must be a list")
        for entry in entries:
            if (not isinstance(entry, dict) or not fields <= set(entry)
                    or set(entry) - fields - optional[kind]
                    or any(not isinstance(entry[key], str) or not entry[key] for key in fields)):
                raise ConfigError(f"invalid assets.{kind} entry")
            variables = [entry["env"]] + ([entry["sha_env"]] if kind == "prompts" else [])
            for name in variables:
                if not _ENV.fullmatch(name) or name in names or any(
                    secret in name for secret in ("TOKEN", "API_KEY", "PASSWORD")
                ):
                    raise ConfigError("asset bindings require unique, non-secret environment names")
                names.add(name)
            if kind == "snapshots":
                if (not isinstance(entry.get("repo_type", "model"), str)
                        or entry.get("repo_type", "model") not in {"model", "dataset"}):
                    raise ConfigError("asset snapshot repo_type must be model or dataset")
                if "manifest_file" in entry and (
                    entry.get("repo_type") != "dataset" or not relative_asset_path(entry["manifest_file"])
                ):
                    raise ConfigError("dataset manifest_file must be a relative file path")
                if not re.fullmatch(r"[0-9a-f]{40}", entry["revision"]):
                    raise ConfigError("asset snapshot revision must be a full commit SHA")
                if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", entry["repo_id"]):
                    raise ConfigError("asset snapshot requires a Hub repository ID")
                if "allow_patterns" in entry and (
                    not isinstance(entry["allow_patterns"], list) or not entry["allow_patterns"]
                    or any(not relative_asset_path(p) for p in entry["allow_patterns"])
                ):
                    raise ConfigError("snapshot allow_patterns must be relative file patterns")
            else:
                url = urlsplit(entry["url"])
                if (url.scheme != "https" or not url.hostname or url.username or url.password
                        or url.query or url.fragment):
                    raise ConfigError("prompt sources must be credential-free HTTPS URLs")
                if any(not re.fullmatch(r"[0-9a-f]{64}", entry[key])
                       for key in ("sha256", "source_sha256")):
                    raise ConfigError("prompt sources and manifests require SHA256 pins")
                if (entry["format"] not in {"text", "geneval", "vidprom_ids"}
                        or not re.fullmatch(r"[A-Za-z0-9_.-]+", entry["prefix"])):
                    raise ConfigError("invalid prompt conversion format or prefix")
                if entry["format"] == "vidprom_ids":
                    ids = entry.get("ids")
                    if (not isinstance(ids, list) or not ids or len(ids) > 10000
                            or any(not isinstance(i, str) or not re.fullmatch(r"[0-9a-f-]{36}", i) for i in ids)
                            or len(set(ids)) != len(ids)):
                        raise ConfigError("vidprom_ids requires unique ordered source UUIDs")
                elif "ids" in entry:
                    raise ConfigError("ids is only supported for vidprom_ids")
            if "for_env" in entry and (not isinstance(entry["for_env"], str)
                                       or not _ENV.fullmatch(entry["for_env"])):
                raise ConfigError("for_env must name a transformation output")
    transformations = spec.get("transformations", [])
    if not isinstance(transformations, list):
        raise ConfigError("assets.transformations must be a list")
    for entry in transformations:
        if (not isinstance(entry, dict) or not isinstance(entry.get("action"), str)
                or entry["action"] not in _TRANSFORMS
                or set(entry) != {"env", "action"} | _TRANSFORMS[entry["action"]]
                or any(not isinstance(v, str) or not v for v in entry.values())):
            raise ConfigError("invalid or unsupported asset transformation")
        for key, value in entry.items():
            if key == "env" or key.endswith("_env"):
                if not _ENV.fullmatch(value) or any(s in value for s in ("TOKEN", "API_KEY", "PASSWORD")):
                    raise ConfigError("transformations require non-secret environment names")
                if key in {"env", "sha_env"}:
                    if value in names:
                        raise ConfigError("asset bindings require unique environment names")
                    names.add(value)
        if entry["action"] == "hunyuan_conditioning" and entry["device"] not in {"cuda", "cpu"}:
            raise ConfigError("conditioning device must be cuda or cpu")
        if entry["action"] == "fixed_images" and entry["format"] not in {"jsonl", "wan_validation"}:
            raise ConfigError("fixed_images requires jsonl or wan_validation")
        if entry["action"] == "wan_transformer" and (
            not re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
            or not re.fullmatch(r"[0-9a-f]{64}", entry["source_sha256"])
            or not all(relative_asset_path(entry[k]) for k in ("source_file", "config_file"))
        ):
            raise ConfigError("Wan transformation requires pinned source and relative files")
    outputs = {e["env"] for e in transformations}
    for kind in schemas:
        for entry in spec.get(kind, []):
            if "for_env" in entry and entry["for_env"] not in outputs:
                raise ConfigError("for_env must name a transformation output")
    available = set(defaults) | {e["env"] for k in schemas for e in spec.get(k, [])}
    for entry in transformations:
        references = {v for k, v in entry.items() if k.endswith("_env") and k != "sha_env"}
        if references & (outputs - available):
            raise ConfigError("transformations must be in dependency order, without cycles")
        available.add(entry["env"])
