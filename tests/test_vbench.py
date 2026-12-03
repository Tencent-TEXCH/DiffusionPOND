"""Offline protocol, checkpoint resharding, coverage and resume checks."""

import json

import pytest
import torch
import torch.distributed.checkpoint as dcp

from visual_rl.evaluation.vbench import (
    checkpoints,
    immutable_json,
    read_prompts,
    summarize,
    validate_videos,
)
from visual_rl.evaluation.video_checkpoint import load_policy
from visual_rl.training.checkpoint_io import atomic_json, file_digest


def test_prompt_metadata_and_auxiliary_info(tmp_path):
    path = tmp_path / "prompts.json"
    row = {
        "prompt": "a cat",
        "dimensions": ["object_class"],
        "augmented_prompt": "a black cat",
        "auxiliary_info": {"object_class": {"object": "cat"}},
    }
    path.write_text(json.dumps([row]))
    assert read_prompts(path, ["object_class"]) == [row]
    row.pop("auxiliary_info")
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="auxiliary_info"):
        read_prompts(path, ["object_class"])


@pytest.mark.parametrize("model_format", ["fsdp2-dcp-v1", "fsdp2-dcp-trainable-v1"])
def test_discovery_ignores_unpublished_and_detects_duplicate_steps(tmp_path, model_format):
    root = tmp_path / "checkpoints"
    (root / "step-incomplete").mkdir(parents=True)
    manifest = {
        "kind": "fsdp-local",
        "model_format": model_format,
        "counts": {"optimizer_steps": 100},
    }
    receipt = root / "step-100" / "manifest.json"
    atomic_json(receipt, manifest)
    atomic_json(root / "latest.json", {"manifest": "step-100/manifest.json"})
    assert checkpoints(tmp_path, ["latest"]) == [(100, receipt)]
    assert checkpoints(tmp_path, ["0", "100"]) == [(0, None), (100, receipt)]
    atomic_json(root / "step-100-again" / "manifest.json", manifest)
    with pytest.raises(ValueError, match="duplicate"):
        checkpoints(tmp_path, ["all"])


def test_resume_rejects_changed_config_or_video(tmp_path):
    immutable_json(tmp_path / "run.json", {"seed": 0})
    with pytest.raises(ValueError, match="different settings"):
        immutable_json(tmp_path / "run.json", {"seed": 1})
    video = tmp_path / "videos" / "000000-0.mp4"
    video.parent.mkdir()
    video.write_bytes(b"original")
    receipt = tmp_path / "samples" / "000000-0.json"
    atomic_json(
        receipt,
        {
            "file": video.name,
            "bytes": video.stat().st_size,
            "sha256": file_digest(video),
            "prompt_index": 0,
            "sample": 0,
            "seed": 0,
        },
    )
    rows = [{"prompt": "a/b", "dimensions": ["imaging_quality"]}]
    info = validate_videos(tmp_path, {"samples_per_prompt": 1, "seed": 0}, rows, complete=True)
    assert info[0]["prompt_en"] == "a/b"
    video.write_bytes(b"changed!")
    with pytest.raises(ValueError, match="video changed"):
        validate_videos(tmp_path, {"samples_per_prompt": 1, "seed": 0}, rows, complete=True)


@pytest.mark.parametrize("shared_scores", [False, True])
@pytest.mark.parametrize("model_format", ["fsdp2-dcp-v1", "fsdp2-dcp-trainable-v1"])
@pytest.mark.parametrize("wrapped", [None,
    "torch.distributed.algorithms._checkpoint.checkpoint_wrapper.CheckpointWrapper",
    "abc.FSDPCheckpointWrapper"])
def test_dcp_loads_only_policy_and_restores_ema(tmp_path, shared_scores, model_format, wrapped):
    model = torch.nn.Linear(2, 3)
    expected = {k: v.detach().clone() + 2 for k, v in model.state_dict().items()}
    auxiliaries = ({f"block.lora_{matrix}.{name}.weight": torch.ones(2, 2)
                    for matrix in ("A", "B") for name in ("fake_score", "bon_fake_score")}
                   if shared_scores else {})
    dcp.save(
        {
            "model": {**expected, **auxiliaries},
            "optimizer": {"unused": torch.ones(20)},
            "component/scores": {"unused": torch.ones(40)},
        },
        checkpoint_id=tmp_path / "distributed",
    )
    def saved_name(name):
        return f"_checkpoint_wrapped_module.{name}" if wrapped else name

    layout = {
        "world_size": 2,
        "modules": [["", wrapped]] if wrapped else [],
        "parameters": [
            [saved_name(n), list(v.shape), str(v.dtype), True, ["S(0)"]]
            for n, v in [*model.named_parameters(), *auxiliaries.items()]
        ],
    }
    meta = {
        "schema_version": 2,
        "kind": "fsdp-local",
        "model_format": model_format,
        "config_sha256": "a" * 64,
        "counts": {"optimizer_steps": 1},
        "layout": layout,
        "stateful": ["ema"],
        "distributed_files": [],
        "ranks": [],
    }
    for f in (tmp_path / "distributed").iterdir():
        meta["distributed_files"].append(
            {"file": str(f.relative_to(tmp_path)), "bytes": f.stat().st_size}
        )
    for rank in range(2):
        parameters = {saved_name(n): v.chunk(2, dim=0)[rank] + 5 for n, v in expected.items()}
        payload = {
            **meta,
            "rank": rank,
            "stateful": {
                "ema": {
                    "schema_version": 1,
                    "rank": rank,
                    "layout": layout,
                    "parameters": parameters,
                }
            },
        }
        file = tmp_path / f"rank-{rank:05d}.pt"
        torch.save(payload, file)
        meta["ranks"].append(
            {"file": file.name, "bytes": file.stat().st_size, "sha256": file_digest(file)}
        )
    receipt = tmp_path / "manifest.json"
    atomic_json(receipt, meta)
    load_policy(model, receipt, config_sha256="a" * 64)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in expected.items())
    load_policy(model, receipt, config_sha256="a" * 64, weights="ema")
    assert all(torch.equal(model.state_dict()[k], v + 5) for k, v in expected.items())
    with pytest.raises(ValueError, match="config differ"):
        load_policy(model, receipt, config_sha256="b" * 64)



@pytest.mark.parametrize("stored", ["trainable", "missing_trainable", "legacy_partial"])
def test_trainable_only_checkpoint_keeps_configured_frozen_parameters(tmp_path, stored):
    model = torch.nn.Linear(2, 3)
    model.bias.requires_grad_(False)  # the configured base model supplies frozen parameters
    base_bias = model.bias.detach().clone()
    trained = model.weight.detach().clone() + 2
    state = {} if stored == "missing_trainable" else {"weight": trained}
    dcp.save({"model": state or {"other": torch.ones(1)}}, checkpoint_id=tmp_path / "distributed")
    meta = {
        "schema_version": 2,
        "kind": "fsdp-local",
        "model_format": "fsdp2-dcp-v1" if stored == "legacy_partial" else "fsdp2-dcp-trainable-v1",
        "config_sha256": "a" * 64,
        "distributed_files": [
            {"file": str(f.relative_to(tmp_path)), "bytes": f.stat().st_size}
            for f in (tmp_path / "distributed").iterdir()
        ],
    }
    receipt = tmp_path / "manifest.json"
    atomic_json(receipt, meta)
    if stored != "trainable":
        # A trainable-only checkpoint must cover every trainable parameter, and
        # the previous full format must still contain the frozen ones too.
        with pytest.raises(ValueError, match="differ from configured model"):
            load_policy(model, receipt, config_sha256="a" * 64)
        return
    load_policy(model, receipt, config_sha256="a" * 64)
    assert torch.equal(model.weight, trained) and torch.equal(model.bias, base_bias)

def test_summary_requires_complete_video_coverage_and_no_partial_total(tmp_path):
    request = {
        "dimensions": ["imaging_quality"],
        "full_suite": False,
    }
    atomic_json(
        tmp_path / "vbench_eval_info.json",
        [{"dimension": ["imaging_quality"], "video_list": ["a", "b"]}],
    )
    output = tmp_path / "scores" / "imaging_quality_eval_results.json"
    atomic_json(output, {"imaging_quality": [0.5, [{"video_path": "a", "video_results": 0.5}]]})
    with pytest.raises(ValueError, match="incomplete"):
        summarize(tmp_path, request)
    atomic_json(
        output,
        {"imaging_quality": [0.5, [{"video_path": v, "video_results": 0.5} for v in ["a", "b"]]]},
    )
    result = summarize(tmp_path, request)
    assert result["aggregate"] is None
    assert result["dimensions_normalized"] == {"imaging_quality": 0.5}


def test_saved_json_preserves_small_floats(tmp_path):
    from visual_rl.config import load_config
    from visual_rl.evaluation.vbench import load_saved_config

    yaml = tmp_path / "base.yaml"
    yaml.write_text(
        "name: test\ntask: t2i\nalgorithm: diffusionart\nmodel: sd35\nreward: {name: pickscore, weights: {pickscore: 1.0}}\nsampling: {frames: 1}\n"
    )
    c = load_config(yaml)
    saved = tmp_path / "resolved-config.json"
    saved.write_text(json.dumps(c.to_dict()))
    assert load_saved_config(saved).fingerprint() == c.fingerprint()


@pytest.mark.parametrize("missing", [False, True])
def test_opencv_preflight_only_repairs_missing_system_libraries(tmp_path, monkeypatch, missing):
    from types import SimpleNamespace

    from visual_rl.evaluation import vbench_score

    calls = []
    checks = (
        iter(
            [
                SimpleNamespace(returncode=1, stderr="ImportError: libGL.so.1 missing"),
                SimpleNamespace(returncode=1, stderr="ImportError: libGL.so.1 missing"),
                SimpleNamespace(returncode=0, stderr=""),
            ]
        )
        if missing
        else iter([SimpleNamespace(returncode=0, stderr="")])
    )

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "python":
            return next(checks)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(vbench_score.subprocess, "run", run)
    monkeypatch.setattr(vbench_score.os, "geteuid", lambda: 0)
    monkeypatch.setattr(vbench_score.shutil, "which", lambda name: "/usr/bin/apt-get")
    vbench_score.ensure_opencv("python", lock_path=tmp_path / "opencv.lock")
    apt_calls = [c for c in calls if c[0] == "/usr/bin/apt-get"]
    assert len(apt_calls) == (2 if missing else 0)
    if missing:
        assert apt_calls[1][-2:] == ["libgl1", "libglib2.0-0"]


def test_opencv_preflight_does_not_mask_unrelated_import_errors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from visual_rl.evaluation import vbench_score

    monkeypatch.setattr(
        vbench_score.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stderr="NumPy ABI mismatch"),
    )
    with pytest.raises(RuntimeError, match="NumPy ABI mismatch"):
        vbench_score.ensure_opencv("python", lock_path=tmp_path / "opencv.lock")


def test_resume_canonicalizes_json_and_retains_driver_provenance(tmp_path):
    path = tmp_path / "config.json"
    value = {"betas": (0.9, 0.99), "code_sha256": {"vbench.py": "old", "vbench_sample.py": "fixed"}}
    immutable_json(path, value)
    immutable_json(
        path, {**value, "code_sha256": {"vbench.py": "new", "vbench_sample.py": "fixed"}}
    )
    assert json.loads(path.read_text())["code_sha256"]["vbench.py"] == "old"
    with pytest.raises(ValueError, match="different settings"):
        immutable_json(
            path, {**value, "code_sha256": {"vbench.py": "new", "vbench_sample.py": "changed"}}
        )


def test_shared_profile_lock_serializes_different_checkpoints(tmp_path):
    import multiprocessing

    from visual_rl.evaluation.vbench import owned

    context = multiprocessing.get_context("fork")
    ready, start, acquired = (context.Event() for _ in range(3))

    def contender():
        ready.set()
        start.wait()
        with owned(tmp_path, blocking=True):
            acquired.set()

    process = context.Process(target=contender)
    process.start()  # Fork before acquiring the parent's file descriptor.
    try:
        assert ready.wait(5)
        with owned(tmp_path):
            start.set()
            assert not acquired.wait(0.2)
        assert acquired.wait(5)
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)


@pytest.mark.parametrize('extra', ['unknown.weight', 'block.lora_A.other_score.weight',
                                  'block.lora_A.fake_score.weight.extra'])
def test_ema_reader_rejects_unknown_trainable_parameters(tmp_path, extra):
    from visual_rl.evaluation.video_checkpoint import _load_ema
    model = torch.nn.Linear(2, 2, bias=False)
    specs = [[n, list(p.shape), str(p.dtype), True, ['S(0)']]
             for n, p in model.named_parameters()]
    meta = {'stateful': ['ema'], 'ranks': [{'file': 'rank-00000.pt'}],
            'layout': {'world_size': 1, 'parameters': specs + [
                [extra, [2, 2], 'torch.float32', True, ['S(0)']]]}}
    with pytest.raises(ValueError, match='parameter layout'):
        _load_ema(model, tmp_path, meta)
