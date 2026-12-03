"""Publish and audit a complete, ordered evaluation population."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch

from visual_rl.config import Experiment
from visual_rl.data import PromptDataset
from visual_rl.evaluation.manifest import EvaluationManifest, SampleRecord, audit_manifest
from visual_rl.rewards.geneval import summarize_diagnostics
from visual_rl.training.checkpoint_io import atomic_json


def publish_evaluation(
    c: Experiment,
    dataset: PromptDataset,
    step: int,
    root: Path,
    directory: Path,
    samples: Sequence[SampleRecord],
) -> dict[str, object]:
    manifest = EvaluationManifest(
        optimizer_step=step,
        expected_sample_ids=tuple(r.sample_id for r in dataset.rows),
        samples=tuple(samples),
    )
    atomic_json(directory / "manifest.json", json.loads(manifest.to_json()))
    audit = audit_manifest(manifest, media_root=root)
    if not audit.complete:
        raise RuntimeError("evaluation artifacts incomplete")
    summary = {
        "eval/optimizer_step": step,
        "eval/samples": len(samples),
        "eval/reward": sum(s.scores.weighted for s in samples) / len(samples),
        "manifest": str((directory / "manifest.json").resolve()),
    }
    for space in ("raw", "fixed_normalized"):
        values = getattr(samples[0].scores, space)
        if values is not None:
            for key in values:
                summary[f"eval/reward/{space}/{key}"] = sum(
                    getattr(sample.scores, space)[key] for sample in samples
                ) / len(samples)
    if samples[0].scores.diagnostics is not None:
        diagnostics = {key: torch.tensor([s.scores.diagnostics[key] for s in samples])
                       for key in samples[0].scores.diagnostics}
        summary.update({f"eval/diagnostics/{k}": v
                        for k, v in summarize_diagnostics(diagnostics).items()})
    atomic_json(directory / "summary.json", summary)
    atomic_json(root / "evaluation/latest.json", {
        "optimizer_step": step,
        "manifest": (directory / "manifest.json").relative_to(root).as_posix(),
        "summary": (directory / "summary.json").relative_to(root).as_posix(),
    })
    return summary
