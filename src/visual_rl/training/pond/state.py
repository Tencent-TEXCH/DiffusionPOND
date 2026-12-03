"""POND per-step state containers, timing, replay gathering, and online metrics."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from visual_rl.algorithms.pond import score_against
from visual_rl.config import Experiment
from visual_rl.data import PromptStream
from visual_rl.models.replay import ReplayTrace
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.pond.family import Components, Family, MetricEntry, Policy, Scoring, Shadow
from visual_rl.training.pond.options import Options


@dataclass
class Rollout:
    """One step's local prompts, conditioning and scored EMA-source candidates."""

    prompts: list[str]
    metadata: list[dict[str, object]]
    conditioning: object
    candidates: torch.Tensor  # [P, K, C, H, W] final clean latents
    trajectory: torch.Tensor | None  # [P, K, steps, ...], only for early-exit training
    raw: dict[str, torch.Tensor]  # component -> [P, K] raw rewards
    components: dict[str, torch.Tensor]  # family ranking components (calibrated or raw)
    weighted: torch.Tensor  # [P, K] configured weighted reward
    std: dict[str, float] | None  # batch std per component for group normalization


@dataclass(frozen=True)
class OnlineBatch:
    """One detached sample per prompt in the online buffer, never EMA candidates."""

    depth: int
    latents: torch.Tensor
    replay_clean: torch.Tensor | None
    replay_indices: torch.Tensor | None = None


@dataclass(frozen=True)
class RewardReference:
    """Candidate reward data for delayed metrics; owns no training latents."""

    prompts: list[str]
    raw: dict[str, torch.Tensor]
    components: dict[str, torch.Tensor]
    weighted: torch.Tensor
    std: dict[str, float] | None


@dataclass(frozen=True)
class Context:
    """Objects every step function of one run shares."""

    session: DistributedSession
    c: Experiment
    a: Options
    parts: Components
    wrapped: torch.nn.Module
    family: Family
    generator: torch.Generator
    sigmas: torch.Tensor
    optimizer: torch.optim.Optimizer
    shadow: Shadow
    stream: PromptStream
    local_prompts: int


@dataclass(frozen=True)
class CachedReplay:
    inputs: torch.Tensor  # All selected sources, in replay-major order.
    endpoints: torch.Tensor  # One original rollout endpoint per prompt for reward.
    indices: torch.Tensor | None


@dataclass(frozen=True)
class _Pending:
    """Pending metrics record for a trained step whose reported online-generator rewards are scored asynchronously."""

    step: int
    metrics: dict[str, float]
    records: list[dict[str, object]]
    reference: RewardReference
    rollout_steps: int
    scoring: Scoring
    resources: ExitStack


@contextmanager
def _timed(timer: dict[str, float], key: str) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        timer[key] = time.monotonic() - started


def _gather_replays(
    values: Sequence[torch.Tensor], choices: list[list[int]] | None
) -> torch.Tensor:
    batches = (
        list(values)
        if choices is None
        else [
            torch.stack([values[index][row] for row, index in enumerate(indices)])
            for indices in choices
        ]
    )
    return batches[0] if len(batches) == 1 else torch.cat(batches)


def _select_replay(
    buffer: Sequence[OnlineBatch], count: int, prompts: int, rng: torch.Generator
) -> CachedReplay | None:
    """Choose trajectories once, then release the unselected video latents before backward."""
    if not count or not buffer or buffer[0].replay_clean is None:
        return None
    count = min(count, len(buffer))
    device = buffer[0].latents.device
    choices: list[list[int]] | None
    if count == 1:
        choices = [torch.randint(len(buffer), (prompts,), generator=rng, device=device).tolist()]
    elif count < len(buffer):
        weights = torch.ones(prompts, len(buffer), device=device)
        choices = torch.multinomial(weights, count, replacement=False, generator=rng).T.tolist()
    else:
        choices = None  # All trajectories in rollout order.
    inputs = _gather_replays([b.replay_clean for b in buffer if b.replay_clean is not None], choices)
    endpoints = (
        buffer[0].latents
        if choices is None
        else _gather_replays([b.latents for b in buffer], choices[:1])
    )
    indices = (
        None
        if buffer[0].replay_indices is None
        else _gather_replays(
            [b.replay_indices for b in buffer if b.replay_indices is not None], choices
        )
    )
    return CachedReplay(inputs, endpoints, indices)


def _fresh_generator_sample(
    ctx: Context, policy: Policy, rows: torch.Tensor, depth: int, indices: torch.Tensor | None
) -> torch.Tensor:
    noise = ctx.family.noise(ctx.c, len(rows), ctx.generator, ctx.sigmas.device)
    if indices is None or depth == 1:
        return ctx.family.rollout(
            policy, noise, ctx.sigmas, rows, steps=depth, grad=True, generator=ctx.generator
        )
    # Spend the first depth-1 calls on a clean prediction. A flow map needs an
    # explicit zero target here; its ordinary intermediate state is still noisy.
    clean_grid = torch.cat((ctx.sigmas[: depth - 1], ctx.sigmas[-1:]))
    trace = (
        ReplayTrace(indices, fresh_noise=True)
        if ctx.a.generator_replay_clean_step is None
        else None
    )
    clean = ctx.family.rollout(
        policy, noise, clean_grid, rows, steps=depth - 1, generator=ctx.generator, history=trace
    )
    if trace is not None:
        # The prefix ends just before the final input. Its output is that node's predecessor.
        clean = trace.select(trace.source, clean, depth - 1, depth)
    return ctx.family.replay(policy, clean, ctx.sigmas[indices], rows, generator=ctx.generator)


def _online_metrics(
    ctx: Context, rollout: RewardReference, online: ScoreResult, rollout_steps: int
) -> tuple[list[MetricEntry], list[dict[str, object]]]:
    """Online-vs-candidate rewards, normalized against each prompt's candidate buffer."""
    p, k = rollout.weighted.shape
    weights, components = ctx.c.reward.weights, ctx.family.ranking_components(online)
    entries: list[MetricEntry] = []
    records: list[dict[str, object]] = []
    for row in range(p):
        for name, value in online.raw.items():
            candidates = rollout.raw[name][row]
            entries += [
                (f"pond/online/raw/{name}", value[row], 1),
                (f"pond/candidate/raw/{name}", candidates.mean(), 1),
                (f"pond/candidate_std/raw/{name}", candidates.std(unbiased=False), 1),
                (f"pond/online_minus_candidate/raw/{name}", value[row] - candidates.mean(), 1),
            ]
        if rollout.std is not None:
            reference = {
                n: (float(rollout.components[n][row].double().mean()), rollout.std[n])
                for n in rollout.std
            }
            entries.append(
                (
                    "pond/online_normalized",
                    score_against({n: v[row] for n, v in components.items()}, weights, reference),
                    1,
                )
            )
        entries.append(
            ("pond/candidate_unique_fraction", len(set(rollout.weighted[row].tolist())) / k, 1)
        )
        records.append(
            {
                "kind": "online",
                "prompt": rollout.prompts[row],
                "rollout_steps": rollout_steps,
                "candidate_raw": {n: v[row].tolist() for n, v in rollout.raw.items()},
                "online_raw": {n: float(v[row]) for n, v in online.raw.items()},
            }
        )
    return entries, records
