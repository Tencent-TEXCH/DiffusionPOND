"""Offline native FLUX ART CLI runs with real tiny model and reward assets."""

import hashlib
import inspect
import json
import math
import socket

import pytest
import torch
import yaml
from fixtures.flux import assert_evaluations, assert_tree_equal, local_flux_config, offline_cpu, precision, real_flux_pipeline, records  # noqa: F401
from fixtures.sd3 import config_file, payload

from visual_rl.backends import sd3
from visual_rl.config import load_config
from visual_rl.evaluation import EvaluationManifest, audit_manifest
from visual_rl.models import FluxAdapter
from visual_rl.models.flux_text import FluxTextEncoder
from visual_rl.registry import get_backend
from visual_rl.train import main


def assert_checkpoint(root, config, step):
    receipt = json.loads((root / "checkpoints/latest.json").read_text())
    checkpoint = root / "checkpoints" / receipt["file"]
    assert receipt["optimizer_step"] == step and receipt["bytes"] == checkpoint.stat().st_size
    assert receipt["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = payload(root)
    assert set(state) == {"schema_version", "config_sha256", "model", "optimizer", "progress",
                          "rng", "stateful", "generators"}
    assert state["config_sha256"] == config.fingerprint()
    assert state["progress"]["optimizer_steps"] == step
    assert state["progress"]["completed_rollouts"] == step // 2
    assert set(state["stateful"]) == {"prompts"}
    assert set(state["generators"]) == {"sampling"}
    assert set(state["rng"]) == {"python", "numpy", "torch_cpu", "torch_cuda"}
    assert state["rng"]["torch_cuda"] == []
    assert state["optimizer"]["state"] and state["optimizer"]["param_groups"]
    assert all(torch.isfinite(value).all() for value in state["model"].values())
    assert all(value["step"].item() == step for value in state["optimizer"]["state"].values())
    assert any(value["exp_avg"].count_nonzero() > 0
               for value in state["optimizer"]["state"].values())
    return state


def test_offline_native_flux_cli_four_updates_eval_and_completed_resume(
        local_flux_config, tmp_path, request, precision):
    path = local_flux_config
    config = load_config(path)
    assert get_backend(config).name == "flux"
    assert main(["--config", str(path), "--validate"]) == 0
    assert not (tmp_path / "run").exists()
    # Exercise the production loader, including separate text-only loading.
    parts = sd3.load_components(config)
    assert isinstance(parts.adapter, FluxAdapter) and isinstance(parts.text, FluxTextEncoder)
    assert parts.text.pipeline.transformer is None and parts.text.pipeline.vae is None
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    assert all(p.dtype == dtype and not p.requires_grad
               for e in parts.text._encoders for p in e.parameters())
    del parts
    assert main(["--config", str(path)]) == 0
    root = tmp_path / "run"
    status = json.loads((root / "status.json").read_text())
    assert status["kind"] == "flux_native_development" and status["status"] == "completed"
    assert status["optimizer_steps"] == 4 and status["completed_rollouts"] == 2
    logs = records(root)
    assert [row["train/optimizer_step"] for row in logs] == [1, 2, 3, 4]
    assert [row["system/completed_rollouts"] for row in logs] == [0, 1, 1, 2]
    # Corrective masking may legitimately zero an entire disjoint update window.
    assert any(row["train/grad_norm/before_clip"] > 0 for row in logs)
    for row in logs:
        assert all(math.isfinite(value) for value in row.values() if isinstance(value, (int, float)))
        assert row["cost/elapsed_gpu_hours"] == 0
        assert row["train/grad_norm/before_clip"] >= 0
        assert row["train/reward"] == pytest.approx(row["train/reward/raw/pickscore"] / 26, abs=1e-7)
    assert_evaluations(root)
    before = assert_checkpoint(root, config, 4)
    initial = request.getfixturevalue("real_flux_pipeline").transformer.state_dict()
    assert initial.keys() == before["model"].keys()
    assert any(not torch.equal(initial[key], value) for key, value in before["model"].items())
    receipts = sorted(root.glob("checkpoints/step-*.json"))
    assert [json.loads(p.read_text())["optimizer_step"] for p in receipts] == [2, 4]
    existing = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert main(["--config", str(path), "--resume", str(root / "checkpoints/latest.json")]) == 0
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == existing


def test_offline_native_flux_interrupted_resume_is_exact(local_flux_config, tmp_path, monkeypatch):
    path = local_flux_config
    assert main(["--config", str(path)]) == 0
    expected_root = tmp_path / "run"
    expected = payload(expected_root)
    expected_evaluations = assert_evaluations(expected_root)
    root = tmp_path / "interrupted"
    argv = ["--config", str(path), "--output-dir", str(root)]
    save = sd3.save_checkpoint

    def stop_after_boundary(*args, **kwargs):
        receipt = save(*args, **kwargs)
        if kwargs["progress"].optimizer_steps == 2:
            raise RuntimeError("injected shutdown after full FLUX checkpoint")
        return receipt

    with monkeypatch.context() as patch:
        patch.setattr(sd3, "save_checkpoint", stop_after_boundary)
        with pytest.raises(RuntimeError, match="injected shutdown after full FLUX checkpoint"):
            main(argv)
    assert not (root / "status.json").exists()
    config = load_config(path, {"runtime": {"output_dir": str(root)}})
    assert_checkpoint(root, config, 2)
    assert_evaluations(root, steps=(0, 2))
    prefix = (root / "metrics.jsonl").read_bytes()
    assert [row["train/optimizer_step"] for row in records(root)] == [1, 2]
    assert main([*argv, "--resume", str(root / "checkpoints/latest.json")]) == 0
    actual = assert_checkpoint(root, config, 4)
    for key in ("model", "optimizer", "stateful", "generators", "rng"):
        assert_tree_equal(actual[key], expected[key])
    for key in ("optimizer_steps", "completed_rollouts", "attempts"):
        assert actual["progress"][key] == expected["progress"][key]
    assert (root / "metrics.jsonl").read_bytes().startswith(prefix)
    actual_logs, expected_logs = records(root), records(expected_root)
    assert [row["train/optimizer_step"] for row in actual_logs] == [1, 2, 3, 4]
    for a, b in zip(actual_logs, expected_logs):
        assert {k: v for k, v in a.items() if k.startswith("train/")} == {
            k: v for k, v in b.items() if k.startswith("train/")}
    assert assert_evaluations(root) == expected_evaluations
