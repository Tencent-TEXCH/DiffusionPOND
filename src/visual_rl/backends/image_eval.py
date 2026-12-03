"""Single-rank and distributed image evaluation plus backend protocols."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import torch
import torch.distributed as dist

from visual_rl.config import Experiment
from visual_rl.data import PromptDataset
from visual_rl.evaluation.manifest import SampleRecord
from visual_rl.evaluation.report import publish_evaluation
from visual_rl.models.base import VelocityAdapter
from visual_rl.rewards.pickscore import quantized_rgb
from visual_rl.rewards.scalar import ScoreResult, weighted_score
from visual_rl.training.checkpoint_io import Stateful, atomic_json
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.image import ConditionedImagePolicy, ScoredImages
from visual_rl.training.nft import NFTState
from visual_rl.training.objectives import ARTObjective, NFTObjective
from visual_rl.training.rollout import Rollout, VelocityPredictor
from visual_rl.training.runtime import inference_policy
from visual_rl.training.state import Progress
from visual_rl.training.update import BatchLoss


class EvaluationWeightsContext(Protocol):
    """Algorithm state providing an optional evaluation-weight context manager."""

    def evaluation(self) -> AbstractContextManager[None]: ...


class ImageComponents(Protocol):
    """Loaded image model adapter, text encoder, and reward scorer."""

    adapter: VelocityAdapter
    text: object
    scorer: torch.nn.Module


class ImageEvaluator(Protocol):
    """Single-rank image evaluation helper supporting shard-local sample emission."""

    def evaluate(
        self,
        c: Experiment,
        parts: ImageComponents,
        dataset: PromptDataset,
        step: int,
        root: Path,
        *,
        indices: Sequence[int] | None = None,
        directory: Path | None = None,
        publish: bool = True,
    ) -> tuple[SampleRecord, ...] | dict[str, object]: ...


class ImageBackend(ImageEvaluator, Protocol):
    """Native image backend hooks consumed by single-device and DDP runners."""

    def load_components(self, c: Experiment) -> ImageComponents: ...
    def _scaler(self, c: Experiment, device: torch.device) -> torch.amp.GradScaler | None: ...
    def _schedule(self, c: Experiment, steps: int) -> torch.Tensor: ...
    def _predict(
        self, c: Experiment, parts: ImageComponents, prompts: Sequence[str], repeats: int
    ) -> ConditionedImagePolicy: ...
    def _precision(self, c: Experiment) -> torch.dtype: ...
    def _noise_shape(self, c: Experiment, rows: int) -> tuple[int, int, int, int]: ...
    def _score(
        self,
        c: Experiment,
        parts: ImageComponents,
        endpoints: torch.Tensor,
        prompts: list[str],
        *,
        metadata: list[dict[str, object] | None] | None = None,
        evaluation: bool = False,
    ) -> ScoredImages: ...
    def _policy_advantages(
        self, c: Experiment, scores: ScoreResult, prompts: list[str]
    ) -> torch.Tensor: ...
    def _art_guidance_scores(
        self, c: Experiment, result: ScoredImages, prompts: list[str]
    ) -> tuple[torch.Tensor, dict[str, float]]: ...
    def _art_update(
        self,
        c: Experiment,
        cache: Rollout,
        predict: ConditionedImagePolicy,
        result: ScoredImages,
        groups: torch.Tensor,
        p: int,
        k: int,
        selected: tuple[int, ...],
        generator: torch.Generator,
        device: torch.device,
        *,
        guidance_scores: torch.Tensor | None = None,
    ) -> tuple[ARTObjective, tuple[tuple[tuple[int, int], ...], ...]]: ...


class SingleImageBackend(ImageBackend, Protocol):
    """Single-device backend hooks preserving existing sd3 module patch points."""

    def collect_rollout(
        self,
        predict: VelocityPredictor,
        noise: torch.Tensor,
        sigmas: torch.Tensor,
        *,
        selected: Sequence[int],
        microbatch: int,
        preserve_state_dtype: bool = False,
        unselected_kind: str = "ode",
    ) -> Rollout: ...
    def save_checkpoint(
        self,
        directory: str | Path,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        progress: Progress,
        config_sha256: str,
        keep_last: int,
        stateful: Mapping[str, Stateful],
        generators: Mapping[str, torch.Generator],
    ) -> Path: ...
    def prepare_nft_objective(
        self,
        c: Experiment,
        nft: NFTState,
        predict: ConditionedImagePolicy,
        endpoints: torch.Tensor,
        sigmas: torch.Tensor,
        advantages: torch.Tensor,
        generator: torch.Generator,
        device: torch.device,
    ) -> NFTObjective: ...
    def accumulated_step(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        items: Sequence[int | tuple[int, int]],
        objective: BatchLoss,
        *,
        microbatch: int,
        denominator: int,
        max_grad_norm: float | None,
        scaler: torch.amp.GradScaler | None = None,
    ) -> dict[str, object]: ...


@torch.no_grad()
def evaluate_single(
    c: Experiment,
    parts: ImageComponents,
    dataset: PromptDataset,
    step: int,
    root: Path,
    *,
    backend: SingleImageBackend,
    indices: Sequence[int] | None = None,
    directory: Path | None = None,
    publish: bool = True,
) -> tuple[SampleRecord, ...] | dict[str, object]:
    c = replace(
        c,
        seed=c.seed if c.evaluation.seed is None else c.evaluation.seed,
        sampling=replace(
            c.sampling,
            height=c.evaluation.height or c.sampling.height,
            width=c.evaluation.width or c.sampling.width,
        ),
    )
    directory = directory or root / "evaluation" / f"step-{step:09d}" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=not publish)
    resolved_indices = tuple(range(len(dataset.rows))) if indices is None else tuple(indices)
    if len(set(resolved_indices)) != len(resolved_indices) or any(
        type(i) is not int or not 0 <= i < len(dataset.rows) for i in resolved_indices
    ):
        raise ValueError("evaluation indices must be distinct valid global rows")
    samples: list[SampleRecord] = []
    steps = c.evaluation.sampling_steps or c.sampling.steps
    schedule = backend._schedule(c, steps)
    device = next(parts.adapter.trainable_module.parameters()).device
    for start in range(0, len(resolved_indices), c.sampling.microbatch):
        batch_indices = resolved_indices[start : start + c.sampling.microbatch]
        rows = [dataset.rows[i] for i in batch_indices]
        prompts = [row.text for row in rows]
        predict = backend._predict(c, parts, prompts, 1)
        seeds = [c.seed + i for i in batch_indices]
        noise = torch.cat(
            [
                torch.randn(
                    backend._noise_shape(c, 1),
                    generator=torch.Generator(device=device).manual_seed(seed),
                    device=device,
                    dtype=torch.bfloat16
                    if c.model.name == "flux" and c.training.precision == "bf16"
                    else torch.float32,
                )
                for seed in seeds
            ]
        )
        cache = backend.collect_rollout(
            predict.rollout if c.model.name == "flux" else predict,
            noise,
            schedule,
            selected=(steps - 1,),
            microbatch=c.sampling.microbatch,
            preserve_state_dtype=c.model.name == "flux",
            unselected_kind="cps_zero_noise"
            if c.model.name == "flux" and c.sampling.options.get("transition_kind") == "cps"
            else "ode",
        )
        result = backend._score(
            c,
            parts,
            cache.endpoints,
            prompts,
            metadata=[row.metadata for row in rows],
            evaluation=True,
        )
        for i, image in enumerate(quantized_rgb(result.pixels)):
            path = directory / f"{batch_indices[i]:06d}.png"
            image.save(path, format="PNG")
            score = weighted_score(
                {k: float(v[i]) for k, v in result.scores.raw.items()},
                result.scores.weights,
                space=result.scores.space,
                normalization=result.scores.normalization,
                diagnostics=None
                if result.scores.diagnostics is None
                else {k: float(v[i]) for k, v in result.scores.diagnostics.items()},
            )
            samples.append(
                SampleRecord.from_file(
                    media_root=root,
                    path=path.relative_to(root).as_posix(),
                    sample_id=rows[i].sample_id,
                    prompt=prompts[i],
                    seed=seeds[i],
                    optimizer_step=step,
                    framecount=1,
                    fps=1.0,
                    scores=score,
                )
            )
    if not publish:
        return tuple(samples)
    return publish_evaluation(c, dataset, step, root, directory, samples)


def evaluate_distributed(
    session: DistributedSession,
    c: Experiment,
    parts: ImageComponents,
    wrapped: torch.nn.Module,
    dataset: PromptDataset,
    step: int,
    root: Path,
    nft: EvaluationWeightsContext | None,
    *,
    backend: ImageEvaluator,
) -> None:
    token = torch.tensor(
        list(uuid.uuid4().bytes) if session.identity.rank == 0 else [0] * 16,
        device=session.device,
        dtype=torch.uint8,
    )
    dist.broadcast(token, src=0)
    directory = root / "evaluation" / f"step-{step:09d}" / bytes(token.cpu().tolist()).hex()
    session.primary("evaluation directory", lambda: directory.mkdir(parents=True))
    indices = tuple(range(session.identity.rank, len(dataset.rows), session.identity.world_size))

    def evaluate_local() -> None:
        with inference_policy(parts.adapter, wrapped), nft.evaluation() if nft else nullcontext():
            samples = backend.evaluate(
                c, parts, dataset, step, root, indices=indices, directory=directory, publish=False
            )
        if isinstance(samples, dict):
            raise TypeError("shard evaluation must return a sequence of SampleRecord")
        atomic_json(
            directory / f"rank-{session.identity.rank:05d}.json",
            {
                "samples": [sample.to_dict() for sample in samples],
                "indices": list(indices),
            },
        )

    session.local("evaluation generation/scoring", evaluate_local)

    def publish() -> None:
        indexed: dict[int, SampleRecord] = {}
        for rank in range(session.identity.world_size):
            payload = json.loads((directory / f"rank-{rank:05d}.json").read_text())
            expected = list(range(rank, len(dataset.rows), session.identity.world_size))
            if payload["indices"] != expected or len(payload["samples"]) != len(expected):
                raise ValueError("evaluation shard population differs")
            for index, value in zip(expected, payload["samples"]):
                sample = SampleRecord.from_dict(value)
                row = dataset.rows[index]
                if (
                    sample.sample_id != row.sample_id
                    or sample.prompt != row.text
                    or sample.seed
                    != (c.seed if c.evaluation.seed is None else c.evaluation.seed) + index
                    or sample.optimizer_step != step
                ):
                    raise ValueError("evaluation shard identity differs")
                indexed[index] = sample
        publish_evaluation(
            c, dataset, step, root, directory, [indexed[index] for index in range(len(dataset.rows))]
        )

    session.primary("evaluation manifest", publish)
