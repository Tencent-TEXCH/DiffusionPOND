import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fixtures.video import run_native_video_cli_test
from fixtures.video_fsdp import fsdp_worker as worker
from fixtures.wan import condition, install_wan_components as install_components, reference, wan_components as components, wan_config_file as config_file
import torch
import torch.multiprocessing as mp
import yaml
from PIL import Image
from torch import nn

from visual_rl.backends import wan
from visual_rl.config import load_config
from visual_rl.evaluation import EvaluationManifest, audit_manifest
from visual_rl.evaluation.manifest import file_sha256
from visual_rl.models.wan import (
    WanI2VAdapter,
    WanI2VConditioning,
    WanI2VConfig,
    first_frame_condition,
)
from visual_rl.registry import get_backend
from visual_rl.rewards.scalar import weighted_score

@pytest.mark.parametrize("algorithm", ["diffusionart", "flow_grpo_fast", "dancegrpo", "diffusionnft", "refl"])
def test_wan_cli_media_eval_and_exact_resume(tmp_path, monkeypatch, algorithm):
    from visual_rl.models import wan_assets

    monkeypatch.setattr(wan, "load_components", components)
    monkeypatch.setattr(wan_assets, "generate_reference", reference)
    monkeypatch.setattr(wan_assets, "condition_image", condition)
    run_native_video_cli_test(tmp_path, monkeypatch, algorithm, config_fn=config_file)


@pytest.mark.parametrize("algorithm", ["diffusionart", "flow_grpo_fast", "dancegrpo", "diffusionnft", "refl"])
@pytest.mark.parametrize("shift", [None, 5, 7])
def test_wan_eval_shift_contract(tmp_path, algorithm, shift):
    from visual_rl.config import ConfigError

    path = config_file(tmp_path, algorithm)
    values = yaml.safe_load(path.read_text())
    values["evaluation"]["shift"] = shift
    path.write_text(yaml.safe_dump(values))
    c = load_config(path)
    if shift == 7:
        with pytest.raises(ConfigError, match="shift five"):
            wan.validate_config(c)
    else:
        wan.validate_config(c)


def test_example_configs(monkeypatch):
    for name in ("WAN_DISTILLED_TRANSFORMER", "WAN_DISTILLED_REVISION", "WAN_BASE_MODEL", "WAN_BASE_REVISION",
                 "FLUX_REFERENCE_MODEL", "FLUX_REFERENCE_REVISION", "DANCEGRPO_ROOT", "VIDEO_REWARD_MODEL",
                 "VIDEO_REWARD_REVISION", "VIDEO_REWARD_BACKBONE", "WAN_TRAIN_MANIFEST", "WAN_EVAL_MANIFEST"):
        monkeypatch.setenv(name, "configured-asset")
    for name in ("WAN_TRAIN_SHA256", "WAN_EVAL_SHA256"):
        monkeypatch.setenv(name, "a" * 64)
    for suffix, algorithm in (("art", "diffusionart"), ("fast", "flow_grpo_fast"), ("dance", "dancegrpo"), ("nft", "diffusionnft"), ("refl", "refl")):
        c = load_config(Path(__file__).resolve().parents[1] / f"configs/examples/wan_{suffix}.yaml")
        get_backend(c)
        assert c.algorithm.name == algorithm
        assert c.sampling.steps == 4 and c.sampling.samples_per_prompt == (1 if suffix == "refl" else 8)
        assert c.reward.weights == {"VQ": .5, "MQ": .5, "TA": 0.}


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
@pytest.mark.parametrize("algorithm", ["diffusionart", "flow_grpo_fast", "dancegrpo", "diffusionnft", "refl"])
def test_wan_fsdp_eval_and_exact_resume(tmp_path, algorithm):

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg/ffprobe required")
    path = config_file(tmp_path, algorithm)
    c = yaml.safe_load(path.read_text())
    c["runtime"]["distributed"] = "fsdp"
    c["runtime"]["device"] = "cuda"
    c["sampling"]["prompts_per_rollout"] = 2
    validation = Path(c["evaluation"]["manifest"])
    rows = [json.loads(line) for line in validation.read_text().splitlines()]
    rows.append({**rows[0], "sample_id": "third"})
    validation.write_text("".join(json.dumps(row) + "\n" for row in rows))
    c["evaluation"]["manifest_sha256"] = file_sha256(validation)
    path.write_text(yaml.safe_dump(c))
    context = mp.spawn(worker, args=(str(path), str(tmp_path), "wan"), nprocs=2, join=False)
    deadline = time.monotonic() + 300
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("Wan FSDP integration exceeded 300s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    for rank in range(2):
        assert json.loads((tmp_path / f"rank-{rank}-passed.json").read_text())["passed"]
    for name in ("run", "interrupted"):
        root = tmp_path / name
        for file in root.glob("evaluation/*/*/manifest.json"):
            manifest = EvaluationManifest.from_json(file.read_text())
            assert len(manifest.samples) == 3
            assert audit_manifest(manifest, media_root=root).complete
        metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
        assert [row["train/optimizer_step"] for row in metrics] == [1, 2, 3, 4]
