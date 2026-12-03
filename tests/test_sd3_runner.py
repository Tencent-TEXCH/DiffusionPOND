"""Native runner integration: same command path with small real model modules."""

import hashlib
import json
import socket
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from fixtures.common import assert_tree_equal
from fixtures.sd3 import config_file, payload, real_pipeline, threads, tiny_parts  # noqa: F401

from visual_rl.backends import sd3
from visual_rl.config import ConfigError, load_config
from visual_rl.evaluation import EvaluationManifest, audit_manifest
from visual_rl.models import SD3Adapter, SD3Conditioning, SD3Config
from visual_rl.registry import get_backend
from visual_rl.rewards.pickscore import PickScore
from visual_rl.train import main
from visual_rl.training.image_contracts import sd3_schedule


def test_art_native_training_and_evaluation_use_model_sigma_grid(tmp_path, monkeypatch):
    config = load_config(config_file(tmp_path))
    config = replace(
        config,
        sampling=replace(config.sampling, options={**config.sampling.options, "shift": 3.}),
        training=replace(config.training, max_updates=2),
        evaluation=replace(config.evaluation, sampling_steps=5),
    )
    monkeypatch.setattr(sd3, "load_components", tiny_parts)
    collect = sd3.collect_rollout
    grids = []

    def capture(predict, noise, sigmas, **kwargs):
        grids.append(sigmas.clone())
        return collect(predict, noise, sigmas, **kwargs)

    monkeypatch.setattr(sd3, "collect_rollout", capture)
    sd3.run(config)

    assert {len(grid) - 1 for grid in grids} == {3, 5}
    for grid in grids:
        torch.testing.assert_close(grid, sd3_schedule(len(grid) - 1, 3.), rtol=0, atol=0)


def test_native_cli_train_eval_and_resume(tmp_path, monkeypatch):
    path = config_file(tmp_path)
    monkeypatch.setattr(sd3, "load_components", tiny_parts)
    assert main(["--config", str(path), "--validate"]) == 0
    assert main(["--config", str(path)]) == 0
    root = tmp_path / "run"
    status = json.loads((root / "status.json").read_text())
    assert status["optimizer_steps"] == 4 and status["completed_rollouts"] == 2
    logs = [json.loads(x) for x in (root / "metrics.jsonl").read_text().splitlines()]
    assert [x["train/optimizer_step"] for x in logs] == [1, 2, 3, 4]
    assert [x["system/completed_rollouts"] for x in logs] == [0, 1, 1, 2]
    for record in logs:
        assert record["cost/elapsed_gpu_hours"] == 0
        assert record["train/reward"] == pytest.approx(
            record["train/reward/raw/pickscore"] / 26, abs=1e-7
        )
    manifests = sorted(root.glob("evaluation/step-*/*/manifest.json"))
    assert len(manifests) == 3
    for path_ in manifests:
        manifest = EvaluationManifest.from_json(path_.read_text())
        assert audit_manifest(manifest, media_root=root).complete
        assert manifest.optimizer_step in (0, 2, 4)
        assert len(manifest.samples) == 4
        assert [(s.sample_id, s.seed) for s in manifest.samples] == [
            (str(i), 17 + i) for i in range(4)
        ]
    before = payload(root)
    assert "prompts" in before["stateful"] and "sampling" in before["generators"]
    assert main(["--config", str(path), "--resume", str(root / "checkpoints/latest.json")]) == 0
    assert len((root / "metrics.jsonl").read_text().splitlines()) == 4
    assert len(list(root.glob("evaluation/step-*/*/manifest.json"))) == 3
    records = {name: (root / name).read_bytes() for name in ("metrics.jsonl", "status.json", "cost.json")}
    assert main(["--config", str(path), "--resume", str(root / "checkpoints/latest.json"), "--eval-only"]) == 0
    assert records == {name: (root / name).read_bytes() for name in records}
    assert len(list(root.glob("evaluation/step-*/*/manifest.json"))) == 4


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_interrupted_boundary_resume_matches_uninterrupted(tmp_path, monkeypatch, precision):
    path = config_file(tmp_path)
    c = load_config(path, {"training": {"precision": precision}})
    monkeypatch.setattr(sd3, "load_components", tiny_parts)
    sd3.run(c)
    expected = payload(Path(c.runtime.output_dir))
    assert ("grad_scaler" in expected["stateful"]) == (precision == "fp16")
    interrupted = replace(c, runtime=replace(c.runtime, output_dir=str(tmp_path / "interrupted")))
    save = sd3.save_checkpoint

    def stop_after_boundary(*args, **kwargs):
        receipt = save(*args, **kwargs)
        if kwargs["progress"].optimizer_steps == 2:
            raise RuntimeError("injected shutdown after full checkpoint")
        return receipt

    monkeypatch.setattr(sd3, "save_checkpoint", stop_after_boundary)
    with pytest.raises(RuntimeError, match="injected shutdown"):
        sd3.run(interrupted)
    monkeypatch.setattr(sd3, "save_checkpoint", save)
    root = Path(interrupted.runtime.output_dir)
    sd3.run(interrupted, resume=root / "checkpoints/latest.json")
    actual = payload(root)
    for key in expected["model"]:
        torch.testing.assert_close(actual["model"][key], expected["model"][key], rtol=0, atol=0)
    assert actual["stateful"] == expected["stateful"]
    assert torch.equal(actual["generators"]["sampling"], expected["generators"]["sampling"])


def test_resume_refuses_foreign_output_before_loading_assets(tmp_path, monkeypatch):
    path = config_file(tmp_path)
    config = load_config(path)
    monkeypatch.setattr(sd3, "load_components", tiny_parts)
    sd3.run(config)
    root = Path(config.runtime.output_dir)
    foreign = replace(config, seed=config.seed + 1)
    (root / "resolved-config.json").write_text(json.dumps(foreign.to_dict()))

    def forbidden(*args):
        raise AssertionError("identity must be checked before asset loading")

    monkeypatch.setattr(sd3, "load_components", forbidden)
    with pytest.raises(ConfigError, match="different run/config"):
        sd3.run(config, resume=root / "checkpoints/latest.json")


def test_rewind_after_updates_beyond_checkpoint_is_exact(tmp_path, monkeypatch):

    c = load_config(config_file(tmp_path))
    monkeypatch.setattr(sd3, "load_components", tiny_parts)
    sd3.run(c)
    expected = payload(Path(c.runtime.output_dir))
    interrupted = replace(c, runtime=replace(c.runtime, output_dir=str(tmp_path / "interrupted")))
    save = sd3.save_checkpoint

    def fail_before_next_checkpoint(*args, **kwargs):
        if kwargs["progress"].optimizer_steps == 4:
            raise RuntimeError("crash between checkpoints")
        return save(*args, **kwargs)

    monkeypatch.setattr(sd3, "save_checkpoint", fail_before_next_checkpoint)
    with pytest.raises(RuntimeError, match="between checkpoints"):
        sd3.run(interrupted)
    monkeypatch.setattr(sd3, "save_checkpoint", save)
    root = Path(interrupted.runtime.output_dir)
    receipt = root / "checkpoints/latest.json"
    with pytest.raises(ConfigError, match="--resume-rewind"):
        sd3.run(interrupted, resume=receipt)
    sd3.run(interrupted, resume=receipt, resume_rewind=True)
    actual = payload(root)
    for key in ("model", "optimizer", "stateful", "generators"):
        assert_tree_equal(expected[key], actual[key])
    assert [json.loads(line)["train/optimizer_step"] for line in
            (root / "metrics.jsonl").read_text().splitlines()] == [1, 2, 3, 4]
    archive, = (root / "resume-history").iterdir()
    assert len((archive / "metrics.jsonl").read_text().splitlines()) == 4
    assert list((archive / "evaluation/step-000000004").glob("*/manifest.json"))
    assert actual["progress"]["training_seconds"] > expected["progress"]["training_seconds"]


def test_checkpoint_cost_persisted_and_completed_resume_does_not_regress(tmp_path, monkeypatch):
    c = load_config(config_file(tmp_path))
    monkeypatch.setattr(sd3, "load_components", tiny_parts)
    save = sd3.save_checkpoint

    def slow_save(*args, **kwargs):
        result = save(*args, **kwargs)
        time.sleep(0.2)
        return result

    monkeypatch.setattr(sd3, "save_checkpoint", slow_save)
    sd3.run(c)
    root = Path(c.runtime.output_dir)
    status = (root / "status.json").read_text()
    cost = json.loads((root / "cost.json").read_text())["progress"]
    checkpoint = payload(root)["progress"]
    assert cost["elapsed_seconds"] - checkpoint["elapsed_seconds"] >= 0.2
    assert cost["training_seconds"] == checkpoint["training_seconds"]
    sd3.run(c, resume=root / "checkpoints/latest.json")
    assert (root / "status.json").read_text() == status


@pytest.mark.parametrize(
    "override",
    [
        {"training": {"max_updates": 3}},
        {"algorithm": "diffusionnft"},
        {"runtime": {"distributed": "fsdp"}},
        {"reward": {"weights": {"pickscore": 0.5}}},
        {"sampling": {"options": {"train_timesteps": [0, 0]}}},
        {"model": {"options": {"misspelt_option": True}}},
        {"algorithm": {"options": {"loss": {"reference_mse_beta": 0.01}}}},
    ],
)
def test_unsupported_settings_fail_preflight(tmp_path, override):
    path = config_file(tmp_path)
    with pytest.raises(ConfigError):
        get_backend(load_config(path, override))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"normalization": "fixed"},
        {"options": {"head_sha256": "not-a-digest"}},
        {"options": {"head_path": ""}},
        {"options": {"head_path": False}},
        {"weights": {"pickscore": 1.0}},
    ],
)
def test_aesthetic_config_does_not_inherit_pickscore_scale(tmp_path, bad):
    path = config_file(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["reward"].update(name="aesthetic", normalization="raw", weights={"aesthetic": 1.0})
    config["reward"]["options"].update(head_path="head.pth", head_sha256="a" * 64)
    path.write_text(yaml.safe_dump(config))
    assert get_backend(load_config(path)).name == "sd3"
    with pytest.raises(ConfigError):
        get_backend(load_config(path, {"reward": bad}))
    assert not (tmp_path / "run").exists()


