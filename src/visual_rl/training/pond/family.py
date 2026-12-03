"""POND model-family hooks and scoring/shadow protocols."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from visual_rl.config import Experiment
from visual_rl.data import PromptDataset
from visual_rl.models.base import VelocityAdapter
from visual_rl.models.replay import ReplayTrace
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.pond.rollout import (
    RolloutHistory,
    euler_rollout,
    predict_replay_clean,
    replay_last_step,
)
from visual_rl.training.pond.updates import ScoreModels

MetricEntry = tuple[str, float | int | bool | torch.Tensor, int]


class ChunkObserver(Protocol):
    """Callback notified when a rollout finishes one latent chunk."""

    def __call__(self, latents: torch.Tensor, start: int) -> None: ...


class Policy(Protocol):
    """Conditioned velocity predictor for one prompt batch."""

    def __call__(
        self, state: torch.Tensor, sigma: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor: ...


class ScorerResources(Protocol):
    """Expose owned reward modules/workers for run-scoped cleanup."""

    def modules(self) -> Iterable[torch.nn.Module]: ...


@dataclass(kw_only=True)
class Components:
    """Shared learner state; conditioning and reward implementation belong to Family."""

    adapter: VelocityAdapter
    scorer: ScorerResources
    scores: ScoreModels
    teacher: VelocityAdapter | None = None


class Scoring(Protocol):
    """Ordered scoring submissions; only result/exit may drain pending work."""

    on_chunk: ChunkObserver | None

    def submit(
        self, endpoints: torch.Tensor, prompts: list[str], metadata: list[dict[str, object]]
    ) -> None: ...
    def result(self) -> ScoreResult: ...
    def __enter__(self) -> Scoring: ...
    def __exit__(self, *exc: object) -> bool | None: ...


class Shadow(Protocol):
    """Generator-only shadow; implementations own replicated or sharded storage."""

    def use(self) -> AbstractContextManager[None]: ...
    def update(self, decay: float) -> None: ...
    def state_dict(self) -> dict[str, object]: ...
    def load_state_dict(self, state: dict[str, object]) -> None: ...


class _EvaluationWeights:
    """image_ddp.evaluate_distributed shadow hook: online weights or the EMA source."""

    def __init__(self, shadow: Shadow, use_ema: bool) -> None:
        self.shadow, self.use_ema = shadow, use_ema

    def evaluation(self) -> AbstractContextManager[None]:
        return self.shadow.use() if self.use_ema else nullcontext()


class Family(ABC):
    """Model-family hooks for the shared POND loop (defaults target DDP Euler rollouts; FSDP families override sharding)."""

    task = "t2i"
    # Families choose the replay cache and reconstruction semantics.
    clean_replay = False
    new_rollout_history = staticmethod(list)

    @abstractmethod
    def validate(self, c: Experiment) -> None: ...

    @abstractmethod
    def load(self, c: Experiment, device: torch.device) -> Components:
        """Components with adapter, scorer, scores and teacher."""

    def check_prompts(self, c: Experiment, dataset: PromptDataset) -> None:
        pass

    @abstractmethod
    def encode(self, c: Experiment, parts: Components, prompts: list[str]) -> object: ...

    @abstractmethod
    def policy(
        self,
        adapter: VelocityAdapter,
        conditioning: object,
        *,
        on_chunk: ChunkObserver | None = None,
    ) -> Policy:
        """Conditioned velocity; streaming policies may observe finished chunks."""

    @abstractmethod
    def noise(
        self,
        c: Experiment,
        rows: int,
        generator: torch.Generator | list[torch.Generator] | None,
        device: torch.device,
    ) -> torch.Tensor: ...

    @abstractmethod
    def sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor: ...

    def rollout(
        self,
        predict: Policy,
        noise: torch.Tensor,
        sigmas: torch.Tensor,
        rows: torch.Tensor,
        *,
        steps: int,
        generator: torch.Generator | None,
        grad: bool = False,
        history: RolloutHistory = None,
    ) -> torch.Tensor:
        return euler_rollout(predict, noise, sigmas, rows, steps=steps, grad=grad, history=history)

    @staticmethod
    def replay_clean(
        sample: torch.Tensor, history: RolloutHistory, step: int | None = None
    ) -> torch.Tensor:
        """Unpack the selected source, or index a legacy run's fixed clean history."""
        if isinstance(history, ReplayTrace):
            if history.source is None:
                raise ValueError("Replay requires a completed rollout trace")
            return history.source
        assert isinstance(history, list)
        if step is None:  # Historical list-based callers omitted the penultimate index.
            step = -2
        index = step - 1 if step > 0 else step
        if not -len(history) <= index < len(history):
            raise ValueError("generator_replay_clean_step is outside the rollout history")
        return history[index].detach()

    def replay_cached(
        self,
        predict: Policy,
        cached: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        exact: bool,
        generator: torch.Generator | None,
        sigmas: torch.Tensor,
        indices: torch.Tensor | None,
        clean_step: int | None,
    ) -> torch.Tensor:
        apply = self.replay_exact if exact else self.replay_random
        return apply(predict, cached, sigma, rows, generator=generator)

    replay = staticmethod(replay_last_step)

    def replay_random(
        self,
        predict: Policy,
        clean: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return self.replay(predict, clean, sigma, rows, generator=generator)

    @staticmethod
    def replay_exact(
        predict: Policy,
        cached: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return predict_replay_clean(predict, cached, sigma, rows)

    @staticmethod
    def replay_metrics(
        clean_step: int | None, sigma: torch.Tensor, *, exact: bool = False
    ) -> list[MetricEntry]:
        if exact:
            return [
                ("pond/replay_exact_input", 1, 1),
                ("pond/replay_input_sigma", sigma.detach().mean(), sigma.numel()),
            ]
        entries: list[MetricEntry] = [
            ("pond/replay_exact_input", 0, 1),
            ("pond/replay_noise_sigma", sigma.detach().mean(), sigma.numel()),
        ]
        if clean_step is not None:
            entries.append(("pond/replay_clean_step", clean_step, 1))
        return entries

    @abstractmethod
    def score(
        self,
        c: Experiment,
        parts: Components,
        latents: torch.Tensor,
        prompts: list[str],
        metadata: list[dict[str, object]],
    ) -> ScoreResult: ...

    def ranking_components(self, scores: ScoreResult) -> Mapping[str, torch.Tensor]:
        """Per-component rewards that BoN normalizes and ranks."""
        return scores.raw

    def scoring(self, c: Experiment, parts: Components, device: torch.device) -> Scoring:
        """Context manager that scores submitted, finished latents in submission order."""
        return SyncScoring(self, c, parts)

    def candidate_scoring(self, c: Experiment, parts: Components, device: torch.device) -> Scoring:
        """scoring for candidates, which may also observe their rollout policy."""
        return self.scoring(c, parts, device)

    def shard(
        self, c: Experiment, parts: Components, session: DistributedSession
    ) -> torch.nn.Module:
        """FSDP-wrap the generator and every other model in parts; return the generator."""
        raise NotImplementedError(f"{type(self).__name__} does not support FSDP")

    @abstractmethod
    def evaluate(
        self,
        session: DistributedSession,
        c: Experiment,
        parts: Components,
        wrapped: torch.nn.Module,
        dataset: PromptDataset,
        step: int,
        root: Path,
        weights: _EvaluationWeights,
    ) -> None: ...


class SyncScoring:
    """Default scoring: collect every submission and score them together."""

    on_chunk: ChunkObserver | None = None

    def __init__(self, family: Family, c: Experiment, parts: Components) -> None:
        self.family, self.c, self.parts = family, c, parts
        self.chunks: list[torch.Tensor] = []
        self.prompts: list[str] = []
        self.metadata: list[dict[str, object]] = []

    def __enter__(self) -> SyncScoring:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def submit(
        self, chunk: torch.Tensor, prompts: list[str], metadata: list[dict[str, object]]
    ) -> None:
        self.chunks.append(chunk)
        self.prompts += prompts
        self.metadata += metadata

    def result(self) -> ScoreResult:
        return self.family.score(
            self.c, self.parts, torch.cat(self.chunks), self.prompts, self.metadata
        )
