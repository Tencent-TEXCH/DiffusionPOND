"""Validation, scoring, aggregation, and indexing helpers for offline VBench."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from visual_rl.training.checkpoint_io import atomic_json, file_digest

QUALITY = (
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
)
SEMANTIC = (
    "object_class",
    "multiple_objects",
    "human_action",
    "color",
    "spatial_relationship",
    "scene",
    "appearance_style",
    "temporal_style",
    "overall_consistency",
)
DIMENSIONS = QUALITY + SEMANTIC

NORMALIZE_BOUNDS: dict[str, tuple[float, float]] = {
    "subject_consistency": (0.1462, 1.0),
    "background_consistency": (0.2615, 1.0),
    "temporal_flickering": (0.6293, 1.0),
    "motion_smoothness": (0.706, 0.9975),
    "dynamic_degree": (0.0, 1.0),
    "aesthetic_quality": (0.0, 1.0),
    "imaging_quality": (0.0, 1.0),
    "object_class": (0.0, 1.0),
    "multiple_objects": (0.0, 1.0),
    "human_action": (0.0, 1.0),
    "color": (0.0, 1.0),
    "spatial_relationship": (0.0, 1.0),
    "scene": (0.0, 0.8222),
    "appearance_style": (0.0009, 0.2855),
    "temporal_style": (0.0, 0.364),
    "overall_consistency": (0.0, 0.364),
}
DIMENSION_WEIGHTS: dict[str, float] = {
    dim: (0.5 if dim == "dynamic_degree" else 1.0) for dim in DIMENSIONS
}
QUALITY_WEIGHT = 4.0
SEMANTIC_WEIGHT = 1.0


def validate_videos(
    directory: Path,
    request: Mapping[str, object],
    prompts: Sequence[Mapping[str, object]],
    *,
    complete: bool,
) -> list[dict[str, object]]:
    info: list[dict[str, object]] = []
    expected: set[str] = set()
    for index, row in enumerate(prompts):
        videos: list[str] = []
        for sample in range(request["samples_per_prompt"]):
            name = f"{index:06d}-{sample}.mp4"
            expected.add(name)
            video = directory / "videos" / name
            receipt = directory / "samples" / f"{Path(name).stem}.json"
            if not receipt.exists():
                if complete or video.exists():
                    raise ValueError(f"missing video receipt: {receipt}")
                continue
            record = json.loads(receipt.read_text())
            if record != {
                "file": name,
                "bytes": video.stat().st_size,
                "sha256": file_digest(video),
                "prompt_index": index,
                "sample": sample,
                "seed": request["seed"] + sample,
            }:
                raise ValueError(f"video changed or sample identity differs: {video}")
            videos.append(str(video))
        info.append(
            {
                "prompt_en": row["prompt"],
                "dimension": row["dimensions"],
                "video_list": videos,
                **({"auxiliary_info": row["auxiliary_info"]} if "auxiliary_info" in row else {}),
            }
        )
    if {p.name for p in (directory / "videos").glob("*.mp4")} - expected:
        raise ValueError("unexpected videos in evaluation directory")
    return info


def summarize(directory: Path, request: Mapping[str, object]) -> dict[str, object]:
    info = json.loads((directory / "vbench_eval_info.json").read_text())
    scores: dict[str, float] = {}
    coverage: dict[str, dict[str, int]] = {}
    for dim in request["dimensions"]:
        result = json.loads((directory / "scores" / f"{dim}_eval_results.json").read_text())
        value, rows = result[dim]
        expected = {p for row in info if dim in row["dimension"] for p in row["video_list"]}
        found = [r["video_path"] for r in rows]
        if (
            not rows
            or len(found) != len(set(found))
            or set(found) - expected
            or (dim != "color" and set(found) != expected)
            or not math.isfinite(float(value))
            or any(not math.isfinite(float(r["video_results"])) for r in rows)
        ):
            raise ValueError(f"incomplete or nonfinite VBench results: {dim}")
        scores[dim] = float(value)
        coverage[dim] = {"scored": len(found), "expected": len(expected)}
    result: dict[str, object] = {
        "dimensions_raw": scores,
        "coverage": coverage,
        "manifest": request,
        "aggregate": None,
        "normalization": "official VBench min/max, no clipping",
    }
    normalized = {
        dim: (value - NORMALIZE_BOUNDS[dim][0])
        / (NORMALIZE_BOUNDS[dim][1] - NORMALIZE_BOUNDS[dim][0])
        for dim, value in scores.items()
    }
    if set(scores) == set(DIMENSIONS) and request["full_suite"]:
        weighted = {dim: normalized[dim] * DIMENSION_WEIGHTS[dim] for dim in DIMENSIONS}
        quality = sum(weighted[dim] for dim in QUALITY) / sum(
            DIMENSION_WEIGHTS[dim] for dim in QUALITY
        )
        semantic = sum(weighted[dim] for dim in SEMANTIC) / sum(
            DIMENSION_WEIGHTS[dim] for dim in SEMANTIC
        )
        total = (quality * QUALITY_WEIGHT + semantic * SEMANTIC_WEIGHT) / (
            QUALITY_WEIGHT + SEMANTIC_WEIGHT
        )
        result["aggregate"] = {
            "quality_x100": 100 * quality,
            "semantic_x100": 100 * semantic,
            "total_x100": 100 * total,
        }
    result["dimensions_normalized"] = normalized
    atomic_json(directory / "summary.json", result)
    return result


def score(directory: Path, request: Mapping[str, object], args: argparse.Namespace) -> None:
    worker = Path(__file__).with_name("vbench_score.py")
    dimensions = iter(request["dimensions"])
    # Each worker has its own process/model lifetime; at most one job per GPU.
    lock = threading.Lock()

    def consume(gpu: str) -> None:
        while True:
            with lock:
                dim = next(dimensions, None)
            if dim is None:
                return
            output = directory / "scores" / f"{dim}_eval_results.json"
            timing = directory / "scores" / f"{dim}_timing.json"
            if output.exists() and timing.exists():
                continue
            with (directory / "logs" / f"{dim}.log").open("a") as log:
                subprocess.run(
                    [
                        str(args.score_python),
                        str(worker),
                        "--request",
                        str(directory / "run.json"),
                        "--dimension",
                        dim,
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(consume, args.gpus))
    summarize(directory, request)


def update_index(parent: Path) -> None:
    results: list[dict[str, object]] = []
    for path in sorted(parent.glob("step-*/summary.json")):
        value = json.loads(path.read_text())
        r = value["manifest"]
        results.append(
            {
                "step": r["optimizer_step"],
                "weights": r["weights"],
                "summary": str(path.relative_to(parent)),
                **(value["aggregate"] or {}),
                **value["dimensions_raw"],
            }
        )
    atomic_json(parent / "index.json", {"evaluations": results})
    if results:
        keys = list(dict.fromkeys(k for row in results for k in row))
        with (parent / "results.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(results)
