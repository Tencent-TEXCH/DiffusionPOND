"""Prompt-group normalization before combining fixed reward objectives."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

import numpy as np
import torch
from torch import Tensor


def _positive_scalar(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be finite and positive")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return value


def combined_group_advantages(
    rewards_by_name: dict[str, Tensor],
    prompts: Sequence[str],
    weights: dict[str, float],
    *,
    eps: float = 1e-4,
    renormalize_combined: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute detached CPU FP64 per-component and weight-normalized combined prompt-group advantages, rejecting nonfinite values."""
    eps = _positive_scalar(eps, "eps")
    if type(renormalize_combined) is not bool:
        raise ValueError("renormalize_combined must be a bool")
    if not isinstance(rewards_by_name, dict) or not rewards_by_name:
        raise ValueError("rewards_by_name must be a nonempty dict")
    if any(not isinstance(name, str) or not name.strip() for name in rewards_by_name):
        raise ValueError("reward names must be nonempty strings")
    if not isinstance(weights, dict) or set(weights) != set(rewards_by_name):
        raise ValueError("weight keys must match reward keys")
    if (
        isinstance(prompts, (str, bytes))
        or not isinstance(prompts, Sequence)
        or not prompts
        or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
    ):
        raise ValueError("prompts must be a nonempty sequence of nonempty strings")

    names = sorted(rewards_by_name)
    numeric_weights = {name: _positive_scalar(weights[name], "weights") for name in names}
    weight_sum = sum(numeric_weights.values())
    if not math.isfinite(weight_sum):
        raise ValueError("weight sum must be finite")
    normalized_weights = {name: value / weight_sum for name, value in numeric_weights.items()}
    rewards = {}
    shape = None
    for name in names:
        value = rewards_by_name[name]
        if (
            not isinstance(value, Tensor)
            or value.layout != torch.strided
            or value.is_complex()
            or value.dtype == torch.bool
        ):
            raise ValueError("rewards must be real, dense tensors")
        if value.ndim not in (1, 2) or value.numel() == 0 or value.shape[0] != len(prompts):
            raise ValueError("rewards must have nonempty shape [B] or [B, T], one row per prompt")
        if shape is not None and value.shape != shape:
            raise ValueError("all rewards must have matching shapes")
        shape = value.shape
        raw = value.detach().to(device="cpu", dtype=torch.float64).resolve_neg().numpy()
        if not np.isfinite(raw).all():
            raise ValueError("rewards must be finite")
        rewards[name] = raw

    groups = np.asarray(prompts)
    masks = [groups == group for group in np.unique(groups)]
    per_component = {}
    combined = np.zeros(shape, dtype=np.float64)
    for name in names:
        advantages = np.zeros(shape, dtype=np.float64)
        for mask in masks:
            group_rewards = rewards[name][mask]
            mean = np.mean(group_rewards, axis=0, keepdims=True)
            std = np.std(group_rewards, axis=0, keepdims=True)
            if not np.isfinite(mean).all() or not np.isfinite(std).all():
                raise ValueError("calculated advantages must be finite")
            advantages[mask] = (group_rewards - mean) / (std + eps)
        per_component[name] = advantages
        combined += normalized_weights[name] * advantages
    if renormalize_combined:
        combined = combined - combined.mean(axis=0, keepdims=True)
        combined = combined / (combined.std(axis=0, keepdims=True) + eps)
    if not np.isfinite(combined).all() or any(
        not np.isfinite(value).all() for value in per_component.values()
    ):
        raise ValueError("calculated advantages must be finite")

    return (
        torch.from_numpy(combined),
        {name: torch.from_numpy(value) for name, value in per_component.items()},
    )
