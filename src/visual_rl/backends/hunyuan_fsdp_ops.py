"""FSDP video evaluation and objective preparation helpers."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import torch
import torch.distributed as dist

from visual_rl.backends.hunyuan_validation import VideoBackend, VideoCache, VideoComponents
from visual_rl.config import Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.evaluation.manifest import SampleRecord
from visual_rl.evaluation.report import publish_evaluation
from visual_rl.rewards.scalar import ScoreResult, weighted_score
from visual_rl.sampling import shifted_schedule
from visual_rl.training import video_nft, video_pairwise, video_refl
from visual_rl.training.checkpoint_io import atomic_json
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.rollout import VelocityPredictor
from visual_rl.training.update import BatchLoss


class EvaluationSampler(Protocol):
    """Custom video evaluation sampler replacing the default Euler endpoint loop."""

    def __call__(
        self,
        predict: VelocityPredictor,
        shape: tuple[int, int, int, int, int],
        seed: int,
        device: torch.device,
    ) -> torch.Tensor: ...


class PredictFactory(Protocol):
    """Custom conditioning predictor matching VideoBackend._predict."""

    def __call__(
        self,
        c: Experiment,
        parts: VideoComponents,
        rows: Sequence[Prompt],
        manifest: str | Path | None,
        repeats: int,
        device: torch.device,
        *,
        evaluation: bool = False,
    ) -> VelocityPredictor: ...


@torch.no_grad()
def evaluate_fsdp(
    session: DistributedSession,
    c: Experiment,
    parts: VideoComponents,
    dataset: PromptDataset,
    step: int,
    root: Path,
    *,
    backend: VideoBackend,
    sampler: EvaluationSampler | None = None,
    policy: PredictFactory | None = None,
) -> None:
    """Run FSDP evaluation with balanced forward counts across ranks, padding empty trailing shards with unscored dummy trajectories."""
    parts.adapter.transformer.eval()
    rank, world = session.identity.rank, session.identity.world_size
    token = torch.tensor(
        list(uuid.uuid4().bytes) if rank == 0 else [0] * 16,
        dtype=torch.uint8,
        device=session.device,
    )
    dist.broadcast(token, src=0)
    directory = root / "evaluation" / f"step-{step:09d}" / bytes(token.cpu().tolist()).hex()
    session.primary("evaluation directory", lambda: directory.mkdir(parents=True))
    samples: list[SampleRecord] = []
    indices: list[int] = []
    steps = c.evaluation.sampling_steps or c.sampling.steps
    sampler = sampler or getattr(backend, "evaluation_sampler", lambda _cfg: None)(c)
    sigmas = (
        shifted_schedule(steps, c.evaluation.shift or c.sampling.options["shift"])
        if sampler is None
        else None
    )
    shape = backend._shape(c, 1, evaluation=True)
    for offset in range(0, len(dataset.rows), world):
        index = offset + rank
        valid = index < len(dataset.rows)
        actual = index if valid else 0
        row = dataset.rows[actual]
        seed = (c.seed if c.evaluation.seed is None else c.evaluation.seed) + actual

        def prepare() -> tuple[VelocityPredictor, torch.Tensor | None]:
            predict = (policy or backend._predict)(
                c, parts, [row], c.evaluation.manifest, 1, session.device, evaluation=True
            )
            if sampler is not None:
                return predict, None
            noise = torch.randn(
                shape,
                generator=torch.Generator().manual_seed(seed),
                dtype=backend.EVALUATION_NOISE_DTYPE,
            )
            return predict, noise.to(session.device)

        predict, noise = session.local("evaluation conditioning", prepare)
        if sampler is None:
            assert noise is not None and sigmas is not None
            endpoints = backend.evaluation_endpoint(predict, noise, sigmas)
        else:
            endpoints = sampler(predict, shape, seed, session.device)

        def score() -> None:
            if not valid:
                return
            paths, scores = backend.score_videos(
                c,
                parts,
                endpoints,
                [row.text],
                directory / f"sample-{index:06d}",
                session.device,
                evaluation=True,
            )
            value = weighted_score(
                {key: float(tensor[0]) for key, tensor in scores.raw.items()},
                scores.weights,
                space=scores.space,
                normalization=scores.normalization,
            )
            samples.append(
                SampleRecord.from_file(
                    media_root=root,
                    path=paths[0].relative_to(root).as_posix(),
                    sample_id=row.sample_id,
                    prompt=row.text,
                    seed=seed,
                    optimizer_step=step,
                    framecount=c.sampling.frames,
                    fps=c.sampling.fps,
                    scores=value,
                )
            )
            indices.append(index)

        session.local("evaluation decode/scoring", score)
    session.local(
        "evaluation shard publication",
        lambda: atomic_json(
            directory / f"rank-{rank:05d}.json",
            {"indices": indices, "samples": [sample.to_dict() for sample in samples]},
        ),
    )

    def publish() -> None:
        ordered: dict[int, SampleRecord] = {}
        for worker in range(world):
            payload = json.loads((directory / f"rank-{worker:05d}.json").read_text())
            expected = list(range(worker, len(dataset.rows), world))
            if payload["indices"] != expected or len(payload["samples"]) != len(expected):
                raise ValueError("evaluation shard population differs")
            for index, value in zip(expected, payload["samples"]):
                sample = SampleRecord.from_dict(value)
                row = dataset.rows[index]
                seed = (c.seed if c.evaluation.seed is None else c.evaluation.seed) + index
                if (
                    sample.sample_id != row.sample_id
                    or sample.prompt != row.text
                    or sample.seed != seed
                    or sample.optimizer_step != step
                ):
                    raise ValueError("evaluation shard identity differs")
                ordered[index] = sample
        publish_evaluation(
            c, dataset, step, root, directory, [ordered[i] for i in range(len(dataset.rows))]
        )

    session.primary("evaluation manifest", publish)


def prepare_fsdp_objective(
    session: DistributedSession,
    c: Experiment,
    backend: VideoBackend,
    parts: VideoComponents,
    cache: VideoCache,
    predict: VelocityPredictor,
    rows: Sequence[Prompt],
    scores: ScoreResult,
    global_scores: ScoreResult,
    *,
    nft: video_nft.VideoNFTState | None,
    attempt: int,
    p: int,
) -> tuple[
    BatchLoss | None,
    tuple[tuple[int | tuple[int, int], ...], ...],
    dict[str, object],
    str | None,
]:
    """Prepare the FSDP objective; return (loss_fn, windows, extra_metrics, skip_reason)."""
    rank, world = session.identity.rank, session.identity.world_size
    extra_metrics: dict[str, object] = {}
    if nft:
        loss_fn = session.local(
            "NFT state preparation",
            lambda: video_nft.prepare_objective(
                c, cache, predict, scores, global_scores, session.device, attempt=attempt, rank=rank
            ),
        )
        with nft.use_old(session):
            video_nft.predict_old(loss_fn, c.training.microbatch)
        return loss_fn, (tuple(range(len(loss_fn.states))),), extra_metrics, None
    if c.algorithm.name == "refl":
        loss_fn, windows, extra_metrics = session.local(
            "ReFL local VAE/reward VJP",
            lambda: video_refl.prepare_objective(
                c, parts, cache, predict, [row.text for row in rows], session.device
            ),
        )
        keys = sorted(extra_metrics)
        session.agree(keys)
        values = torch.tensor(
            [extra_metrics[key] for key in keys], dtype=torch.float64, device=session.device
        )
        dist.all_reduce(values)
        return loss_fn, windows, dict(zip(keys, (values / world).cpu().tolist())), None
    if video_pairwise.enabled(c):
        parts.adapter.transformer.train()
        feedback = session.local(
            "pairwise frozen feedback",
            lambda: video_pairwise.prepare(
                c, cache, scores, attempt=attempt, group_offset=rank * p
            ),
        )
        flags = session.local(
            "pairwise local activity",
            lambda: video_pairwise.activity(feedback, session.device),
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        loss_fn, windows, extra_metrics = session.local(
            "pairwise objective",
            lambda: video_pairwise.finalize(c, cache, predict, feedback, flags, session.device),
        )
        keys = sorted(extra_metrics)
        values = torch.tensor(
            [extra_metrics[key] for key in keys], dtype=torch.float64, device=session.device
        )
        dist.all_reduce(values)
        reduced = dict(zip(keys, (values / world).cpu().tolist()))
        if loss_fn is None:
            return None, (), reduced, "inactive pairwise publication"
        return loss_fn, windows, reduced, None
    loss_fn, windows = session.local(
        "objective preparation",
        lambda: backend.prepare_objective(
            c, parts, cache, predict, scores, global_scores, session.device
        ),
    )
    if c.algorithm.name == "diffusionart":
        active = session.local(
            "scalar ART activity",
            lambda: torch.tensor(
                int(loss_fn.has_training_signal), dtype=torch.int32, device=session.device
            ),
        )
        dist.all_reduce(active, op=dist.ReduceOp.MAX)
        if not active.item():
            return None, (), {"system/skipped_zero_guidance": 1}, "inactive scalar ART publication"
    return loss_fn, windows, extra_metrics, None
