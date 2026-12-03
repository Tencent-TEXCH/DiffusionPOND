"""Isolated official VBench dimension worker (run with the VBench Python)."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import random
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path


def ensure_opencv(python: str | Path, *, lock_path: str = "/tmp/visual-rl-vbench-opencv.lock") -> None:
    """Install missing Ubuntu GL/GLib system libraries if OpenCV fails with a known shared-library error, without changing Python packages."""

    def check() -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(python), "-c", "import cv2"], capture_output=True, text=True)

    result = check()
    if result.returncode == 0:
        return
    libraries = ("libGL.so.1", "libglib-2.0.so.0", "libgthread-2.0.so.0")
    if not any(name in result.stderr for name in libraries):
        raise RuntimeError(f"VBench OpenCV import failed:\n{result.stderr}")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = check()
        if result.returncode == 0:
            return
        apt = shutil.which("apt-get")
        if os.geteuid() != 0 or apt is None:
            raise RuntimeError(
                "VBench needs libgl1 and libglib2.0-0; automatic repair requires "
                "a root Ubuntu/Debian container. Alternatively use headless OpenCV "
                f"in --score-python. Original error:\n{result.stderr}"
            )
        print("VBench: installing missing OpenCV GL/GLib system libraries", flush=True)
        env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
        subprocess.run([apt, "update"], env=env, check=True)
        subprocess.run(
            [apt, "install", "-y", "--no-install-recommends", "libgl1", "libglib2.0-0"],
            env=env,
            check=True,
        )
        result = check()
        if result.returncode:
            raise RuntimeError(
                f"VBench OpenCV import still fails after system repair:\n{result.stderr}"
            )


def human_action_aliases(
    root: Path, rows: Sequence[dict[str, object]], labels: set[str]
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Official UMT reads its target from the filename, not prompt metadata."""
    mapped, originals = [], {}
    for index, row in enumerate(rows):
        prompt = row["prompt_en"]
        label = prompt.lower().split("person is ")[-1]
        if Path(prompt).name != prompt or any(c in prompt for c in "-_") or label not in labels:
            raise ValueError(f"unsupported VBench human-action label: {prompt!r}")
        directory = root / "scores" / "human_action_videos" / f"{index:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        videos = []
        for sample, video in enumerate(row["video_list"]):
            alias = directory / f"{prompt}-{sample}.mp4"
            if alias.is_symlink():
                if alias.resolve() != Path(video).resolve():
                    raise ValueError(f"human-action alias points to different media: {alias}")
            else:
                alias.symlink_to(Path(video).resolve())
            videos.append(str(alias))
            originals[str(alias)] = video
        mapped.append({**row, "video_list": videos})
    return mapped, originals


def score(request_path: str | Path, dimension: str) -> None:
    root = Path(request_path).parent
    request = json.loads(Path(request_path).read_text())
    os.environ["VBENCH_CACHE_DIR"] = request["cache_dir"]
    os.environ["TORCH_HOME"] = str(Path(request["cache_dir"]) / "torch")
    os.environ["HF_HOME"] = str(Path(request["cache_dir"]) / "huggingface")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    import numpy as np
    import torch
    from vbench.utils import init_submodules, save_json

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    rows = [
        r
        for r in json.loads((root / "vbench_eval_info.json").read_text())
        if dimension in r["dimension"]
    ]
    module = importlib.import_module(f"vbench.{dimension}")
    originals = {}
    if dimension == "human_action":
        rows, originals = human_action_aliases(root, rows, set(module.build_dict().values()))
    info = root / "scores" / f"{dimension}_full_info.json"
    save_json(rows, str(info))
    start = time.monotonic()
    modules = init_submodules([dimension], local=True, read_frame=False)[dimension]
    compute = getattr(module, f"compute_{dimension}")
    # Use explicit video_list metadata. VBench's default filename discovery
    # rewrites it and is unsafe for long prompts, slashes and filename collisions.
    result = compute(
        str(info), torch.device("cuda"), modules, imaging_quality_preprocessing_mode="longer"
    )
    if originals:
        for row in result[1]:
            row["video_path"] = originals[row["video_path"]]
    torch.cuda.synchronize()
    save_json({dimension: result}, str(root / "scores" / f"{dimension}_eval_results.json"))
    (root / "scores" / f"{dimension}_timing.json").write_text(
        json.dumps(
            {
                "seconds": time.monotonic() - start,
                "gpu": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", required=True)
    p.add_argument("--dimension", required=True)
    a = p.parse_args()
    score(a.request, a.dimension)
