"""Offline VBench for experiment checkpoints; outputs stay inside each run."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from visual_rl.config import Experiment, load_config
from visual_rl.evaluation.vbench_report import (
    DIMENSIONS as DIMENSIONS,
    QUALITY as QUALITY,
    SEMANTIC as SEMANTIC,
    score as score,
    summarize as summarize,
    update_index as update_index,
    validate_videos as validate_videos,
)
from visual_rl.evaluation.vbench_score import ensure_opencv
from visual_rl.evaluation.video_checkpoint import checked_file
from visual_rl.training.checkpoint_format import DCP_MODEL_FORMATS
from visual_rl.training.checkpoint_io import atomic_json, file_digest


def load_saved_config(path: str | Path) -> Experiment:
    # JSON numeric literals such as 1e-08 must not pass through YAML's scalar
    # resolver (which treats that spelling as a string).
    return load_config(path, overrides=json.loads(Path(path).read_text()))


def read_prompts(
    path: str | Path, dimensions: Sequence[str], limit: int | None = None
) -> list[dict[str, object]]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("VBench prompts must be a nonempty JSON array")
    result, seen = [], set()
    for row in rows:
        prompt = row.get("prompt", row.get("prompt_en"))
        dims = row.get("dimensions", row.get("dimension"))
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or prompt in seen
            or not isinstance(dims, list)
            or not dims
            or set(dims) - set(DIMENSIONS)
        ):
            raise ValueError("VBench prompts require distinct text and valid dimension metadata")
        seen.add(prompt)
        if not set(dims) & set(dimensions):
            continue
        if "augmented_prompt" in row and (
            not isinstance(row["augmented_prompt"], str) or not row["augmented_prompt"].strip()
        ):
            raise ValueError("empty augmented prompt")
        for dim in (
            set(dims)
            & set(dimensions)
            & {"object_class", "multiple_objects", "color", "spatial_relationship"}
        ):
            if dim not in row.get("auxiliary_info", {}):
                raise ValueError(f"{dim} requires auxiliary_info: {prompt}")
        result.append({**row, "prompt": prompt, "dimensions": dims})
    result = result[:limit] if limit else result
    if not result:
        raise ValueError("no prompts selected")
    if any(not any(dim in row["dimensions"] for row in result) for dim in dimensions):
        raise ValueError("selected prompts do not cover all requested dimensions")
    return result


def checkpoints(experiment: Path, steps: Sequence[str]) -> list[tuple[int, Path | None]]:
    """Only published manifests; never infer completion from checkpoint folders."""
    root = experiment / "checkpoints"
    available = {}
    for receipt in sorted(root.glob("step-*/manifest.json")):
        meta = json.loads(receipt.read_text())
        if meta.get("kind") != "fsdp-local" or meta.get("model_format") not in DCP_MODEL_FORMATS:
            raise ValueError(f"unsupported checkpoint format: {receipt}")
        step = meta["counts"]["optimizer_steps"]
        if step in available:
            raise ValueError(
                f"ambiguous duplicate checkpoint step {step}; select a single run history"
            )
        available[step] = receipt.resolve()
    if steps == ["all"]:
        if not available:
            raise ValueError("no published checkpoints")
        return sorted(available.items())
    if steps == ["latest"]:
        receipt = (root / json.loads((root / "latest.json").read_text())["manifest"]).resolve()
        selected = [(step, p) for step, p in available.items() if p == receipt]
        if not selected:
            raise ValueError("latest.json does not identify a published checkpoint")
        return selected
    if any(s in ("all", "latest") for s in steps):
        raise ValueError("all/latest must be used alone")
    result = []
    for step in sorted(set(map(int, steps))):
        if step == 0:
            result.append((0, None))
        elif step in available:
            result.append((step, available[step]))
        else:
            raise ValueError(f"no published checkpoint at step {step}")
    return result


def immutable_json(path: Path, value: object) -> None:
    # Compare JSON values, not Python tuple/list representations.
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        previous = json.loads(path.read_text())
        # Driver-only fixes may resume existing media. Keep its original hash
        # on disk; sampler, checkpoint loader and scorer hashes remain strict.
        for record in (previous, value):
            if isinstance(record, dict):
                record.get("code_sha256", {}).pop("vbench.py", None)
        if previous != value:
            raise ValueError(
                f"existing evaluation has different settings: {path}; use another --name"
            )
    else:
        atomic_json(path, value)


@contextmanager
def owned(directory: Path, *, blocking: bool = False) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def plan(
    experiment: Path,
    step: int,
    receipt: Path | None,
    args: argparse.Namespace,
    prompts: Sequence[dict[str, object]],
) -> tuple[Path, dict[str, object], Experiment]:
    c = load_saved_config(experiment / "resolved-config.json")
    if c.task != "t2v" or c.model.name not in ("wan_t2v", "wan_causal"):
        raise ValueError("offline sampling currently supports Wan T2V experiments")
    if c.algorithm.name not in ("pond", "diffusionnft", "flow_grpo_fast", "diffusionart"):
        raise ValueError("unsupported Wan T2V sampling method")
    overrides = {key: getattr(args, key, None) for key in ("sampling_steps", "shift", "guidance_scale")}
    if any(value is not None for value in overrides.values()):
        if c.algorithm.name == "pond":
            raise ValueError("sampling overrides apply only to multistep NFT/Fast evaluation")
        evaluation = {key: value for key, value in overrides.items()
                      if key != "guidance_scale" and value is not None}
        options = dict(c.model.options)
        if overrides["guidance_scale"] is not None:
            options["evaluation_guidance_scale"] = overrides["guidance_scale"]
        c = replace(c, evaluation=replace(c.evaluation, **evaluation),
                    model=replace(c.model, options=options))
    identity = json.loads((experiment / "run.json").read_text())["config_sha256"]
    if receipt and json.loads(receipt.read_text())["config_sha256"] != identity:
        raise ValueError("checkpoint does not belong to this experiment")
    weights = args.weights
    if weights == "auto":
        weights = (
            c.algorithm.options.get("evaluation_weights", "online")
            if c.algorithm.name == "pond"
            else "online"
        )
    if receipt and weights == "ema" and "ema" not in json.loads(receipt.read_text())["stateful"]:
        raise ValueError("checkpoint has no generator EMA")
    weights = weights if receipt else "base"
    directory = experiment / "vbench" / args.name / f"step-{step:09d}-{weights}"
    manifest = {
        "schema_version": 1,
        "experiment": str(experiment),
        "optimizer_step": step,
        "checkpoint": str(receipt) if receipt else None,
        "checkpoint_sha256": file_digest(receipt) if receipt else None,
        "config_sha256": identity,
        "resolved_config_sha256": file_digest(experiment / "resolved-config.json"),
        "evaluation_config_sha256": c.fingerprint(),
        "weights": weights,
        "prompts_source": str(args.prompts.resolve()),
        "prompts_source_sha256": file_digest(args.prompts),
        "num_prompts": len(prompts),
        "samples_per_prompt": args.samples_per_prompt,
        "sampling_batch_size": 5,
        "vae_decode_batch_size": getattr(args, "vae_decode_batch_size", 5),
        "seed": args.seed,
        "seed_rule": "seed + sample_index; identical across prompts and ranks (rCM)",
        "augmented": not args.original_prompts,
        "dimensions": args.dimensions,
        "compile": not args.no_compile,
        "multistep_sampling": None if c.algorithm.name == "pond" else {
            "solver": "euler_ode", "steps": c.evaluation.sampling_steps or c.sampling.steps,
            "shift": c.evaluation.shift or c.sampling.options["shift"],
            "guidance_scale": c.model.options.get("evaluation_guidance_scale", 1.0),
            "initial_t": 1.0, "noise": "cuda_float32", "ode_and_cfg_dtype": "float64",
        },
        "code_sha256": {
            name: file_digest(Path(__file__).parent / name)
            for name in ("vbench.py", "vbench_sample.py", "vbench_score.py", "video_checkpoint.py",
                         "video_decode.py", "../backends/wan.py", "../backends/wan_t2v.py",
                         "../sampling.py")
        },
        "score_python": str(args.score_python.absolute()),
        "vbench_root": str(args.vbench_root.resolve()) if args.vbench_root is not None else None,
        "vbench_revision": (
            subprocess.check_output(
                ["git", "-C", str(args.vbench_root), "rev-parse", "HEAD"], text=True
            ).strip()
            if args.vbench_root is not None
            else None
        ),
        "cache_dir": str(args.cache_dir.resolve()),
        "full_suite": len(prompts) == 944
        and args.samples_per_prompt == 5
        and set(args.dimensions) == set(DIMENSIONS),
    }
    return directory, manifest, c


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, nargs="+", required=True)
    p.add_argument(
        "--steps", nargs="+", default=["latest"], help="latest, all, or update numbers (0 = base)"
    )
    p.add_argument("--phase", choices=("plan", "sample", "score", "all"), default="plan")
    p.add_argument("--name", default="default", help="evaluation profile directory")
    p.add_argument(
        "--prompts", type=Path, required=True, help="rCM/VBench JSON with dimension metadata"
    )
    p.add_argument(
        "--vbench-root",
        type=Path,
        default=None,
        help="optional VBench checkout path recorded for provenance",
    )
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--score-python", type=Path, default=Path(sys.executable))
    p.add_argument("--weights", choices=("auto", "online", "ema"), default="auto")
    p.add_argument("--samples-per-prompt", type=int, default=5)
    p.add_argument("--vae-decode-batch-size", type=int, choices=(1, 5), default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dimensions", nargs="+", choices=DIMENSIONS, default=list(DIMENSIONS))
    p.add_argument(
        "--limit-prompts", type=int, help="smoke subset, never publishes a full benchmark total"
    )
    p.add_argument(
        "--original-prompts", action="store_true", help="disable rCM augmented generation prompts"
    )
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--sampling-steps", type=int, help="offline multistep sampling steps")
    p.add_argument("--shift", type=float, help="offline multistep time-grid shift")
    p.add_argument("--guidance-scale", type=float, help="offline multistep CFG scale")
    p.add_argument(
        "--gpus", default="0,1,2,3,4,5,6,7", help="local GPU IDs; replicated inference, no FSDP"
    )
    a = p.parse_args(argv)
    a.gpus = a.gpus.split(",")
    if (
        len(set(a.gpus)) != len(a.gpus)
        or any(not g.isdigit() for g in a.gpus)
        or not 0 <= a.seed < 2**63 - a.samples_per_prompt
        or a.samples_per_prompt < 1
        or (a.limit_prompts is not None and a.limit_prompts < 1)
        or not a.name
        or Path(a.name).name != a.name
        or a.name in (".", "..")
        or len(set(a.dimensions)) != len(a.dimensions)
        or (a.sampling_steps is not None and a.sampling_steps < 1)
        or (a.shift is not None and (not math.isfinite(a.shift) or a.shift <= 0))
        or (a.guidance_scale is not None and
            (not math.isfinite(a.guidance_scale) or a.guidance_scale < 1))
    ):
        p.error("invalid GPU list, seed, sample count, profile name or dimension selection")
    prompts = read_prompts(a.prompts, a.dimensions, a.limit_prompts)
    if a.phase in ("score", "all"):
        ensure_opencv(a.score_python)
    for experiment in a.experiment:
        experiment = experiment.resolve()
        for step, receipt in checkpoints(experiment, a.steps):
            directory, request, c = plan(experiment, step, receipt, a, prompts)
            if a.phase == "plan":
                print(json.dumps({"output": str(directory), **request}, indent=2))
                continue
            with owned(directory.parent, blocking=True):
                immutable_json(
                    directory.parent / "protocol.json",
                    {
                        k: v
                        for k, v in request.items()
                        if k not in ("optimizer_step", "checkpoint", "checkpoint_sha256", "weights")
                    },
                )
            with owned(directory):
                for subdir in ("videos", "samples", "scores", "logs"):
                    (directory / subdir).mkdir(exist_ok=True)
                immutable_json(directory / "run.json", request)
                immutable_json(directory / "config.json", c.to_dict())
                immutable_json(directory / "prompts.json", prompts)
                existing = validate_videos(directory, request, prompts, complete=False)
                missing = sum(len(row["video_list"]) for row in existing) < (
                    len(prompts) * request["samples_per_prompt"]
                )
                if a.phase in ("sample", "all") and missing:
                    if receipt:
                        for record in json.loads(receipt.read_text())["distributed_files"]:
                            checked_file(receipt.parent, record)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(a.gpus))
                    for key in (
                        "RANK",
                        "LOCAL_RANK",
                        "WORLD_SIZE",
                        "LOCAL_WORLD_SIZE",
                        "GROUP_RANK",
                        "ROLE_RANK",
                        "ROLE_WORLD_SIZE",
                        "MASTER_ADDR",
                        "MASTER_PORT",
                        "TORCHELASTIC_RUN_ID",
                    ):
                        env.pop(key, None)
                    with (directory / "logs" / "sampling.log").open("a") as log:
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "torch.distributed.run",
                                "--standalone",
                                f"--nproc_per_node={len(a.gpus)}",
                                "-m",
                                "visual_rl.evaluation.vbench_sample",
                                "--request",
                                str(directory / "run.json"),
                            ],
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                info = validate_videos(directory, request, prompts, complete=True) if missing else existing
                atomic_json(directory / "vbench_eval_info.json", info)
                if a.phase in ("score", "all"):
                    score(directory, request, a)
            with owned(directory.parent, blocking=True):
                update_index(directory.parent)
            print(directory, flush=True)


if __name__ == "__main__":
    main()
