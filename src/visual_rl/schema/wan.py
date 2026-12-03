"""Wan execution choices, with read compatibility for the former boolean switches."""

from __future__ import annotations

from visual_rl.schema import ConfigError


def attention_backend(options: dict[str, object]) -> str:
    legacy = options.get("cudnn_attention", True)
    if type(legacy) is not bool:
        raise ConfigError("model.options.cudnn_attention must be boolean")
    backend = options.get("attention_backend", "cudnn" if legacy else "native")
    if backend not in ("native", "cudnn", "fa3"):
        raise ConfigError("attention_backend must be native, cudnn or fa3")
    if "cudnn_attention" in options and legacy != (backend != "native"):
        raise ConfigError("attention_backend conflicts with cudnn_attention")
    return backend


def activation_checkpoint_policy(options: dict[str, object]) -> str:
    legacy = options.get("gradient_checkpointing", True)
    if type(legacy) is not bool:
        raise ConfigError("model.options.gradient_checkpointing must be boolean")
    policy = options.get("activation_checkpoint_policy", "block")
    if policy not in ("none", "block", "attention", "mm"):
        raise ConfigError("activation_checkpoint_policy must be none, block, attention or mm")
    if "gradient_checkpointing" in options:
        # The old disabled switch ignored the default block policy.
        if not legacy and policy in ("none", "block"):
            return "none"
        if legacy != (policy != "none"):
            raise ConfigError("activation_checkpoint_policy conflicts with gradient_checkpointing")
    return policy


def canonical_options(options: dict[str, object]) -> dict[str, object]:
    """Compare equivalent old/new configurations without mutating saved run identities."""
    result = {**options, "attention_backend": attention_backend(options),
              "activation_checkpoint_policy": activation_checkpoint_policy(options)}
    result.pop("cudnn_attention", None)
    result.pop("gradient_checkpointing", None)
    return result
