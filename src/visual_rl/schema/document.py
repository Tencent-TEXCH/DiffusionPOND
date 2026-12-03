"""Read declarative configuration inheritance without preparing any assets."""

from __future__ import annotations

from pathlib import Path

import yaml

from visual_rl.schema import ConfigError


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(
    loader: _UniqueLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[str, object]:
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ConfigError("configuration keys must be strings")
        if key in result:
            raise ConfigError(f"duplicate configuration key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


_TIME_KEY = "generator_renoise_time_strategy"
_LEGACY_TIME_KEY = "generator_replay_time_strategy"
_TIME_KEYS = {_TIME_KEY, _LEGACY_TIME_KEY}


def canonical_pond_options(options: dict[str, object]) -> dict[str, object]:
    """Read the former replay-time key without changing saved run fingerprints."""
    if _LEGACY_TIME_KEY not in options:
        return options
    result = dict(options)
    legacy = result.pop(_LEGACY_TIME_KEY)
    if result.setdefault(_TIME_KEY, legacy) != legacy:
        raise ConfigError("generator_renoise_time_strategy conflicts with generator_replay_time_strategy")
    return result


def _drop_overridden_time_policy(parent: dict[str, object], child: dict[str, object]) -> dict[str, object]:
    """A child setting the time policy overrides either spelling in its parent."""
    inherited, override = parent.get("options"), child.get("options")
    if (child.get("name", parent.get("name")) not in (None, "pond")
            or not isinstance(inherited, dict) or not isinstance(override, dict)
            or _TIME_KEYS.isdisjoint(inherited) or _TIME_KEYS.isdisjoint(override)):
        return parent
    canonical_pond_options(inherited)
    canonical_pond_options(override)
    # Keep the winning layer's spelling so historical resolved configs retain their fingerprint.
    return {**parent, "options": {k: v for k, v in inherited.items() if k not in _TIME_KEYS}}


def merge_documents(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    result = dict(base)
    for key, value in override.items():
        if key == "weights":
            result[key] = value
            continue
        if (
            key in ("algorithm", "model", "reward")
            and isinstance(value, dict)
            and "name" in value
            and isinstance(result.get(key), dict)
            and result[key].get("name") != value["name"]
        ):
            result[key] = value
            continue
        parent = result.get(key)
        if isinstance(parent, dict) and isinstance(value, dict):
            if key == "algorithm":
                parent = _drop_overridden_time_policy(parent, value)
            result[key] = merge_documents(parent, value)
        else:
            result[key] = value
    return result


def read_document(path: Path, stack: tuple[Path, ...] = ()) -> dict[str, object]:
    path = path.resolve()
    if path in stack or len(stack) >= 16:
        raise ConfigError(f"cyclic or excessive config inheritance: {path.name}")
    if path.stat().st_size > 1024 * 1024:
        raise ConfigError("configuration exceeds 1 MiB")
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML: {path.name}") from exc
    if not isinstance(document, dict):
        raise ConfigError("configuration must be a mapping")
    parents = document.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or any(not isinstance(p, str) for p in parents):
        raise ConfigError("extends must be a path or list of paths")
    result: dict[str, object] = {}
    for parent in parents:
        result = merge_documents(result, read_document(path.parent / parent, (*stack, path)))
    return merge_documents(result, document)
