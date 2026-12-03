"""Continuous RGB contract only; no codec surrogate or model-specific preprocessing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from visual_rl.rewards.scalar import ScoreResult, finite_number


@dataclass(frozen=True)
class ContinuousRGBInput:
    frames: torch.Tensor
    prompts: Sequence[str]
    fps: float
    value_range: str
    source: str = "continuous_rgb"

    def validate(self, *, require_grad: bool = True) -> ContinuousRGBInput:
        """Validate continuous BTCHW RGB inputs without copying, clamping, detaching, or codec encoding."""
        if self.source != "continuous_rgb":
            raise ValueError("only continuous RGB is allowed; no MP4/uint8/PIL STE")
        x = self.frames
        if (
            not isinstance(x, torch.Tensor)
            or not x.is_floating_point()
            or x.ndim != 5
            or x.shape[2] != 3
            or any(n <= 0 for n in x.shape)
        ):
            raise ValueError("frames must be nonempty floating BTCHW RGB")
        if (
            isinstance(self.prompts, str)
            or len(self.prompts) != x.shape[0]
            or any(not isinstance(p, str) or not p.strip() for p in self.prompts)
        ):
            raise ValueError("one nonempty prompt per batch item is required")
        if finite_number(self.fps, "fps") <= 0:
            raise ValueError("fps must be positive")
        ranges = {"zero_one": (0, 1), "minus_one_one": (-1, 1)}
        if self.value_range not in ranges:
            raise ValueError("value_range must be zero_one or minus_one_one")
        low, high = ranges[self.value_range]
        if not torch.isfinite(x).all().item() or (x < low).any().item() or (x > high).any().item():
            raise ValueError("frames are nonfinite or outside the declared range")
        if require_grad and not x.requires_grad:
            raise ValueError("differentiable reward requires input gradients")
        return self


class DifferentiableReward(Protocol):
    """Protocol for frozen differentiable reward models preserving input gradients and returning [B] scores."""

    def __call__(self, inputs: ContinuousRGBInput) -> ScoreResult: ...
