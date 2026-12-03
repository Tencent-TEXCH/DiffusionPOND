"""Portable reward contracts; importing this package does not load a model."""

from visual_rl.rewards.inputs import ContinuousRGBInput, DifferentiableReward
from visual_rl.rewards.scalar import FixedNormalization, ScoreResult, weighted_score

__all__ = [
    "ContinuousRGBInput",
    "DifferentiableReward",
    "FixedNormalization",
    "ScoreResult",
    "weighted_score",
]
