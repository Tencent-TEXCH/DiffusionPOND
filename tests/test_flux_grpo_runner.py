"""Offline real-asset FLUX FlowGRPO/Fast/DPPO CLI, recovery, and precision wiring."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml
from fixtures.flux import (  # noqa: F401 -- shared offline asset fixtures
    assert_evaluations,
    assert_tree_equal,
    local_flux_config,
    offline_cpu,
    precision,
    real_flux_pipeline,
    records,
)
from fixtures.sd3 import grpo_config
from fixtures.sd3 import payload

from visual_rl.backends import sd3
from visual_rl.config import ConfigError, load_config
from visual_rl.models import FluxAdapter
from visual_rl.registry import get_backend
from visual_rl.train import main
from visual_rl.training import grpo_sampling, objectives, rollout
from visual_rl.training.image import ConditionedImagePolicy


@pytest.fixture(params=["flow_grpo", "flow_grpo_fast", "flow_dppo"])
def algorithm(request):
    return request.param


@pytest.fixture
def local_flux_grpo_config(local_flux_config, tmp_path, algorithm):  # noqa: F811
    path = local_flux_config
    config = yaml.safe_load(path.read_text())
    recipe_dir = tmp_path / "grpo-recipe"
    recipe_dir.mkdir()
    recipe = grpo_config(recipe_dir, algorithm)
    config["name"] = f"flux-{algorithm}-native-test"
    config["algorithm"] = asdict(recipe.algorithm)
    config["algorithm"]["options"]["updates_per_rollout"] = 1
    config["sampling"]["samples_per_prompt"] = recipe.sampling.samples_per_prompt
    config["sampling"]["options"] = dict(recipe.sampling.options)
    config["sampling"]["options"].pop("shift")
    if algorithm == "flow_dppo":
        config["sampling"]["options"].update(transition_kind="sde", likelihood="gaussian",
                                            selection="fixed", count=2, noise_level=.7)
    config["training"]["max_updates"] = 2
    config["evaluation"]["every_updates"] = 1
    config["runtime"]["checkpoint_every"] = 1
    path.write_text(yaml.safe_dump(config))
    return path


def assert_grpo_checkpoint(root, config, step):
    receipt = json.loads((root / "checkpoints/latest.json").read_text())
    checkpoint = root / "checkpoints" / receipt["file"]
    assert receipt["optimizer_step"] == step
    assert receipt["bytes"] == checkpoint.stat().st_size
    assert receipt["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = payload(root)
    assert set(state) == {"schema_version", "config_sha256", "model", "optimizer", "progress",
                          "rng", "stateful", "generators"}
    assert state["config_sha256"] == config.fingerprint()
    for name in ("optimizer_steps", "completed_rollouts", "attempts"):
        assert state["progress"][name] == step
    assert set(state["stateful"]) == {"prompts", "grpo_eval_ema"}
    assert set(state["generators"]) == {"sampling"}
    assert set(state["rng"]) == {"python", "numpy", "torch_cpu", "torch_cuda"}
    assert state["rng"]["torch_cuda"] == []
    for weights in (state["model"], state["stateful"]["grpo_eval_ema"]):
        assert weights
        assert all(value.dtype == torch.float32 and torch.isfinite(value).all()
                   for value in weights.values())
    assert state["optimizer"]["state"] and state["optimizer"]["param_groups"]
    assert all(value["step"].item() == step for value in state["optimizer"]["state"].values())
    assert any(value["exp_avg"].count_nonzero() > 0
               for value in state["optimizer"]["state"].values())
    return state


def test_offline_flux_grpo_cli_two_updates_scoring_ema_eval_and_completed_resume(
        local_flux_grpo_config, tmp_path, request):
    path = local_flux_grpo_config
    config = load_config(path)
    assert config.model.name == "flux" and "shift" not in config.sampling.options
    assert get_backend(config).name == "flux"
    asset_scheduler = json.loads(
        (tmp_path / "flux-asset/scheduler/scheduler_config.json").read_text())
    assert all(asset_scheduler[key] == value
               for key, value in config.model.options["scheduler"].items())
    assert main(["--config", str(path), "--validate"]) == 0
    root = tmp_path / "run"
    assert not root.exists()
    initial = {name: value.detach().clone() for name, value in
               request.getfixturevalue("real_flux_pipeline").transformer.named_parameters()}
    assert main(["--config", str(path)]) == 0
    status = json.loads((root / "status.json").read_text())
    assert status["kind"] == "flux_native_development" and status["status"] == "completed"
    assert status["optimizer_steps"] == status["completed_rollouts"] == 2
    logs = records(root)
    for name in ("train/optimizer_step", "system/completed_rollouts", "system/rollout_attempts"):
        assert [row[name] for row in logs] == [1, 2]
    assert all(row["grpo/retained_rows"] == 8 for row in logs)
    assert any(row["train/grad_norm/before_clip"] > 0 for row in logs)
    for row in logs:
        assert all(math.isfinite(value) for value in row.values()
                   if isinstance(value, (int, float)))
        assert row["cost/elapsed_gpu_hours"] == row["cost/training_gpu_hours"] == 0
        assert row["train/grad_norm/before_clip"] >= 0
        assert row["train/reward"] == pytest.approx(
            row["train/reward/raw/pickscore"] / 26, abs=1e-7)
    assert_evaluations(root, steps=(0, 1, 2))
    state = assert_grpo_checkpoint(root, config, 2)
    assert any(not torch.equal(initial[key], state["model"][key]) for key in initial)
    receipts = sorted(root.glob("checkpoints/step-*.json"))
    assert [json.loads(p.read_text())["optimizer_step"] for p in receipts] == [1, 2]
    previous_model, previous_ema = initial, initial
    for step, receipt_path in enumerate(receipts, 1):
        receipt = json.loads(receipt_path.read_text())
        checkpoint = root / "checkpoints" / receipt["file"]
        assert receipt["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        saved = torch.load(checkpoint, weights_only=True)
        shadow = saved["stateful"]["grpo_eval_ema"]
        assert shadow.keys() == initial.keys()
        # Three logical-batch refreshes precede the optimizer, one follows it.
        before_decay = min(step / (step + 9), 0.9)
        after_decay = min((step + 1) / (step + 10), 0.9)
        for key, value in shadow.items():
            expected = previous_ema[key]
            for _ in range(config.algorithm.options["training_batches"] - 1):
                expected = expected * before_decay + previous_model[key] * (1 - before_decay)
            expected = expected * after_decay + saved["model"][key] * (1 - after_decay)
            torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
        previous_model, previous_ema = saved["model"], shadow
    assert any(not torch.equal(previous_model[key], previous_ema[key]) for key in initial)
    existing = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert main(["--config", str(path), "--resume", str(root / "checkpoints/latest.json")]) == 0
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == existing


def test_offline_flux_grpo_interrupted_boundary_resume_is_exact(
        local_flux_grpo_config, tmp_path, monkeypatch):
    path = local_flux_grpo_config
    assert main(["--config", str(path)]) == 0
    expected_root = tmp_path / "run"
    expected = payload(expected_root)
    expected_evaluations = assert_evaluations(expected_root, steps=(0, 1, 2))
    root = tmp_path / "interrupted"
    argv = ["--config", str(path), "--output-dir", str(root)]
    save = sd3.save_checkpoint

    def stop_after_boundary(*args, **kwargs):
        receipt = save(*args, **kwargs)
        if kwargs["progress"].optimizer_steps == 1:
            raise RuntimeError("injected shutdown after full FLUX GRPO checkpoint")
        return receipt

    with monkeypatch.context() as patch:
        patch.setattr(sd3, "save_checkpoint", stop_after_boundary)
        with pytest.raises(RuntimeError, match="injected shutdown after full FLUX GRPO checkpoint"):
            main(argv)
    assert not (root / "status.json").exists()
    config = load_config(path, {"runtime": {"output_dir": str(root)}})
    assert_grpo_checkpoint(root, config, 1)
    assert_evaluations(root, steps=(0, 1))
    prefix = (root / "metrics.jsonl").read_bytes()
    assert [row["train/optimizer_step"] for row in records(root)] == [1]
    assert main([*argv, "--resume", str(root / "checkpoints/latest.json")]) == 0
    actual = assert_grpo_checkpoint(root, config, 2)
    for key in ("model", "optimizer", "stateful", "generators", "rng"):
        assert_tree_equal(actual[key], expected[key])
    for key in ("optimizer_steps", "completed_rollouts", "attempts"):
        assert actual["progress"][key] == expected["progress"][key]
    assert (root / "metrics.jsonl").read_bytes().startswith(prefix)
    actual_logs, expected_logs = records(root), records(expected_root)
    assert [row["train/optimizer_step"] for row in actual_logs] == [1, 2]
    for a, b in zip(actual_logs, expected_logs, strict=True):
        assert {k: v for k, v in a.items() if k.startswith(("train/", "grpo/", "system/"))} == {
            k: v for k, v in b.items() if k.startswith(("train/", "grpo/", "system/"))}
    assert assert_evaluations(root, steps=(0, 1, 2)) == expected_evaluations


@pytest.mark.parametrize("invalid,match", [
    ({"pool": [0, 3]}, "pool"),
    ({"pool": [1, 0]}, "pool"),
    ({"pool": [0, 0]}, "pool"),
    ({"pool": [0, 2], "selection": "contiguous"}, "contiguous"),
    ({"transition_kind": "not-an-sde"}, "transition"),
    ({"transition_kind": "cps", "likelihood": "gaussian"}, "CPS"),
    ({"shift": 1.0}, "sampling"),
    (None, None),
])
def test_flux_grpo_cli_rejects_invalid_sampling_before_loading(
        local_flux_grpo_config, tmp_path, monkeypatch, capsys, algorithm, invalid, match):
    if invalid is None:
        invalid, match = (
            ({"transition_kind": "cps", "likelihood": "mse"}, "full SDE")
            if algorithm == "flow_grpo" else
            ({"likelihood": "mse"}, "requires SDE with Gaussian") if algorithm == "flow_dppo"
            else ({"pool": [2]}, "terminal zero-variance CPS")
        )
    path = local_flux_grpo_config
    config = yaml.safe_load(path.read_text())
    config["sampling"]["options"].update(invalid)
    path.write_text(yaml.safe_dump(config))

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid sampling must fail before model loading")

    monkeypatch.setattr(sd3, "load_components", forbidden)
    with pytest.raises(ConfigError, match=match):
        get_backend(load_config(path))
    assert main(["--config", str(path)]) == 2
    assert match in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


