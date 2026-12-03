"""DiffusionPOND kernels for positive-negative selection and distribution matching.

Velocities follow x0 = z - sigma * v with z = (1 - sigma) x0 + sigma * noise.
"""

from collections.abc import Mapping, Sequence

import torch


def flow_pair(
    clean: torch.Tensor, *, shift: float, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Noised state, UniformShift(shift) time and FM target velocity."""
    clean = clean.detach().float()
    noise = torch.randn(clean.shape, device=clean.device, generator=generator)
    u = torch.rand(clean.shape[0], device=clean.device, generator=generator)
    time = shift * u / (1 + (shift - 1) * u)
    t = time.view(-1, *([1] * (clean.ndim - 1)))
    return (1 - t) * clean + t * noise, time, noise - clean


def dmd_target(
    generated: torch.Tensor,
    noisy: torch.Tensor,
    time: torch.Tensor,
    fake_velocity: torch.Tensor,
    real_velocity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return DMD pseudo-target and score-gap RMS normalized by 1/mean|x - x0_real|, moving the generator toward the real score."""
    t = time.float().view(-1, *([1] * (generated.ndim - 1)))
    real_x0 = noisy.float() - t * real_velocity.float()
    weight = (
        (generated.detach().float() - real_x0)
        .abs()
        .mean(dim=tuple(range(1, generated.ndim)), keepdim=True)
        .add(1e-6)
        .reciprocal()
    )
    direction = t * (fake_velocity.float() - real_velocity.float()) * weight
    return generated.detach().float() + direction.detach(), direction.square().mean().sqrt()


def batch_std(
    raw: Mapping[str, torch.Tensor], weights: Mapping[str, float]
) -> dict[str, float]:
    """Population std of each enabled raw component over all candidates, +1e-4."""
    return {
        name: float(raw[name].double().std(unbiased=False)) + 1e-4
        for name, weight in weights.items()
        if weight > 0
    }


def score_against(
    raw: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    reference: Mapping[str, tuple[float, float]],
) -> torch.Tensor:
    """Weighted mean of (raw - mean) / std over enabled components."""
    total = sum(weight for weight in weights.values() if weight > 0)
    score = sum(
        weights[name] * (raw[name].double() - mean) / std
        for name, (mean, std) in reference.items()
    )
    return (score / total).float()


def subset_scores(
    raw: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    std: Mapping[str, float],
) -> torch.Tensor:
    """Center each reward within the sampled subset; divide by the batch std."""
    reference = {name: (float(raw[name].double().mean()), std[name]) for name in std}
    return score_against(raw, weights, reference)


def ranked(scores: torch.Tensor, top_k: int, bottom_k: int) -> tuple[list[int], list[int]]:
    """Stable best/worst positions; ties keep the first index."""
    return (
        torch.argsort(scores, descending=True, stable=True)[:top_k].tolist(),
        torch.argsort(scores, stable=True)[:bottom_k].tolist(),
    )


def optimality_weights(
    scores: torch.Tensor, top: Sequence[int], bottom: Sequence[int]
) -> tuple[list[float], list[float]]:
    """Map the existing normalized ranking scores to selected-set FM weights."""
    scores = scores.detach().double()
    q = (
        torch.full_like(scores, 0.5)
        if scores.max() == scores.min()
        else 0.5 + 0.5 * scores.clamp(-1, 1)
    )
    positive, negative = q[list(top)], 1 - q[list(bottom)]
    return (positive / positive.sum()).tolist(), (negative / negative.sum()).tolist()


def fake_fm_samples(
    online: torch.Tensor,
    bottom: Sequence[torch.Tensor],
    rho: float,
    weights: Sequence[float] | None = None,
) -> list[tuple[torch.Tensor, float]]:
    """(sample, weight) pairs whose weights sum to one per prompt."""
    samples: list[tuple[torch.Tensor, float]] = [(online, 1 - rho)] if rho < 1 else []
    if rho > 0:
        samples += (
            [(sample, rho / len(bottom)) for sample in bottom]
            if weights is None
            else [(sample, rho * weight) for sample, weight in zip(bottom, weights)]
        )
    return samples


def bon_fm_samples(
    top: Sequence[torch.Tensor], weights: Sequence[float] | None = None
) -> list[tuple[torch.Tensor, float]]:
    """Top-k samples, defaulting to equal weights summing to one per prompt."""
    resolved = [1.0 / len(top)] * len(top) if weights is None else list(weights)
    return list(zip(top, resolved))


__all__ = [
    "batch_std",
    "bon_fm_samples",
    "dmd_target",
    "fake_fm_samples",
    "flow_pair",
    "optimality_weights",
    "ranked",
    "score_against",
    "subset_scores",
]
