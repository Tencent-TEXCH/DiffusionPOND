import faulthandler
import json
import os
import shutil
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from fixtures.common import assert_tree_equal
from fixtures.video import Transformer, components, config_file
from fixtures.video_fsdp import fsdp_worker as worker, local_state, wrap

from visual_rl.backends import hunyuan
from visual_rl.evaluation import EvaluationManifest, audit_manifest
from visual_rl.evaluation.manifest import file_sha256
from visual_rl.train import main
from visual_rl.training.sharding import wrap_video_policy


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
@pytest.mark.parametrize("algorithm", ["diffusionart", "flow_grpo_fast", "dancegrpo", "diffusionnft", "refl", "pairwise"])
def test_native_hunyuan_fsdp_eval_and_resume(tmp_path, algorithm):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg/ffprobe required")
    path = config_file(tmp_path, algorithm)
    c = yaml.safe_load(path.read_text())
    c["runtime"]["distributed"] = "fsdp"
    c["runtime"]["device"] = "cuda"
    c["sampling"]["prompts_per_rollout"] = 2
    records = [json.loads(line) for line in Path(c["data"]["manifest"]).read_text().splitlines()]
    records.append({**records[1], "sample_id": "third"})
    validation = tmp_path / "validation.jsonl"
    validation.write_text("".join(json.dumps(row) + "\n" for row in records))
    c["evaluation"].update(manifest=str(validation), manifest_sha256=file_sha256(validation))
    path.write_text(yaml.safe_dump(c))
    family = "pairwise" if algorithm == "pairwise" else "hunyuan"
    context = mp.spawn(worker, args=(str(path), str(tmp_path), family), nprocs=2, join=False)
    deadline = time.monotonic() + 300
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("Hunyuan FSDP regression exceeded 300s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    for rank in range(2):
        assert json.loads((tmp_path / f"rank-{rank}-passed.json").read_text())["passed"]
    for name in ("run", "interrupted"):
        root = tmp_path / name
        manifests = list(root.glob("evaluation/*/*/manifest.json"))
        assert len(manifests) == 3
        for file in manifests:
            manifest = EvaluationManifest.from_json(file.read_text())
            assert len(manifest.samples) == 3
            assert [row.seed for row in manifest.samples] == [312, 313, 314]
            assert audit_manifest(manifest, media_root=root).complete
            assert not (file.parent / "index.html").exists()
            assert (file.parent / "summary.json").is_file()
        metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
        assert [row["train/optimizer_step"] for row in metrics] == ([0, 1, 2, 3, 4] if algorithm == "pairwise" else [1, 2, 3, 4])
        assert all(row["system/dp_world_size"] == 2 and row["cost/gpu_count"] == 2
                   and row["cost/elapsed_gpu_hours"] > 0 for row in metrics)
        if algorithm == "pairwise":
            assert metrics[0]["train/pairwise/inactive_rollout"] == 1
            assert metrics[1]["system/rollout_attempts"] == 2
            assert metrics[1]["train/pairwise/inactive_rollout"] == 0
            assert metrics[2]["train/pairwise/inactive_rollout"] == 0
            assert json.loads((root / "status.json").read_text())["attempts"] == 3
        if algorithm == "diffusionnft":
            assert [row["nft/old_policy_decay"] for row in metrics] == pytest.approx([0., .1, .2, .3])
            assert json.loads((root / "status.json").read_text())["completed_rollouts"] == 4
        if algorithm == "refl":
            assert not any(key.startswith("train/refl/update_") for row in metrics for key in row)
            assert all(row["train/loss"] == pytest.approx(row["train/refl/loss"]) for row in metrics)
            assert json.loads((root / "status.json").read_text())["completed_rollouts"] == 4


def test_single_rank_fsdp_rejected_before_assets(tmp_path, monkeypatch):
    path = config_file(tmp_path)
    c = yaml.safe_load(path.read_text())
    c["runtime"]["distributed"] = "fsdp"
    c["runtime"]["device"] = "cuda"
    path.write_text(yaml.safe_dump(c))
    for key, value in dict(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", LOCAL_WORLD_SIZE="1").items():
        monkeypatch.setenv(key, value)
    assert main(["--config", str(path)]) == 2
    assert not (tmp_path / "run").exists()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
def test_fsdp_checkpoint_evaluation_and_history_rewind(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg/ffprobe required")
    path = config_file(tmp_path, "diffusionnft")
    c = yaml.safe_load(path.read_text())
    c["runtime"]["distributed"] = "fsdp"
    c["runtime"]["device"] = "cuda"
    c["sampling"]["prompts_per_rollout"] = 2
    path.write_text(yaml.safe_dump(c))
    context = mp.spawn(worker, args=(str(path), str(tmp_path), "hunyuan", True), nprocs=2, join=False)
    deadline = time.monotonic() + 300
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("FSDP recovery regression exceeded 300s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
