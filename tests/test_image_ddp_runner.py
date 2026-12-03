import hashlib
import json
import os
import time
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
import yaml
from fixtures.common import assert_tree_equal
from fixtures.image_ddp import ddp_configured as configured, ddp_worker as worker, parts_for_model, saved_state
from fixtures.sd3 import config_file, tiny_parts

from visual_rl.backends import image_ddp, sd3
from visual_rl.config import load_config
from visual_rl.evaluation import EvaluationManifest, audit_manifest
from visual_rl.train import main


@pytest.mark.parametrize("algorithm,model,precision", [
    (algorithm, model, precision)
    for algorithm in ("diffusionart", "diffusionnft", "flow_grpo", "flow_grpo_fast")
    for model, precision in (("sd3", "fp32"), ("sd3", "fp16"), ("flux", "fp32"), ("flux", "bf16"))
] + [("flow_dppo", "sd3", "fp32"), ("flow_dppo", "sd3", "fp16"), ("flow_dppo", "flux", "fp32"), ("flow_dppo", "flux", "bf16"),
     ("dancegrpo", "sd3", "fp32"), ("dancegrpo", "sd3", "fp16"),
     ("diffusionart_one_update", "sd3", "fp32"),
     ("diffusionnft_two_updates", "sd3", "fp32"), ("diffusionnft_two_updates", "sd3", "fp16")])
def test_two_rank_native_training_eval_and_exact_resume(tmp_path, algorithm, model, precision):
    pytest.importorskip("diffusers")
    path = configured(tmp_path, algorithm, model, precision)
    ctx = mp.spawn(worker, args=(str(path), str(tmp_path)), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("native DDP test exceeded 120s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    root = tmp_path / "run"
    status = json.loads((root / "status.json").read_text())
    assert status["optimizer_steps"] == 4
    assert status["completed_rollouts"] == (4 if algorithm in ("diffusionnft", "diffusionart_one_update") else 2)
    logs = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [row["train/optimizer_step"] for row in logs] == [1, 2, 3, 4]
    assert all(row["system/dp_world_size"] == 2 and row["cost/gpu_count"] == 0 for row in logs)
    if algorithm == "diffusionnft_two_updates":
        assert [row["nft/old_policy_refreshed"] for row in logs] == [0, 1, 0, 1]
    for file in root.glob("evaluation/*/*/manifest.json"):
        manifest = EvaluationManifest.from_json(file.read_text())
        assert audit_manifest(manifest, media_root=root).complete
        assert [(sample.sample_id, sample.seed) for sample in manifest.samples] == [(f"v{i}", 17 + i) for i in range(3)]
        shards = [json.loads((file.parent / f"rank-{rank:05d}.json").read_text()) for rank in range(2)]
        assert [part["indices"] for part in shards] == [[0, 2], [1]]
    assert len(list(root.glob("evaluation/*/*/manifest.json"))) == 3


@pytest.mark.parametrize("algorithm", ["flow_grpo", "diffusionnft"])
def test_joint_advantages_two_rank_training_and_exact_resume(tmp_path, algorithm):
    pytest.importorskip("diffusers")
    path = configured(tmp_path, algorithm)
    content = yaml.safe_load(path.read_text())
    content["algorithm"]["options"]["multi_reward_advantage"] = {
        "weights": {"pickscore": 1}, "score_space": "fixed_normalized",
        "eps": 0.0001, "renormalize_combined": False,
    }
    path.write_text(yaml.safe_dump(content))
    ctx = mp.spawn(worker, args=(str(path), str(tmp_path)), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("joint-advantage DDP test exceeded 120s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    status = json.loads((tmp_path / "run/status.json").read_text())
    assert status["optimizer_steps"] == 4


def test_ddp_rejects_global_prompt_budget_that_cannot_shard(tmp_path, monkeypatch):
    from visual_rl.config import ConfigError

    path = configured(tmp_path, "diffusionart")
    for key, value in dict(RANK="0", WORLD_SIZE="4", LOCAL_RANK="0", LOCAL_WORLD_SIZE="4").items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ConfigError, match="prompt groups"):
        sd3.run(load_config(path))
    assert not (tmp_path / "run").exists()


def test_ddp_checkpoint_evaluation_and_history_rewind(tmp_path):
    path = configured(tmp_path, "diffusionnft")
    ctx = mp.spawn(worker, args=(str(path), str(tmp_path), True), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("DDP recovery regression exceeded 120s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def score_worker(rank, root):
    import torch.distributed as dist

    from visual_rl.rewards.scalar import FixedNormalization, weighted_score
    from visual_rl.training.distributed import distributed_session

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    with distributed_session("ddp", device="cpu", timeout_seconds=15,
                             init_method=f"file://{root}/rendezvous") as session:
        for space in ("raw", "fixed_normalized"):
            raw = torch.tensor([1., 2.]) + 2 * rank
            score = weighted_score({"a": raw}, {"a": 0.5}, space=space,
                                   normalization={"a": FixedNormalization(1, 2, "test")},
                                   diagnostics={"tag": torch.tensor([-10., float(rank)])})
            global_score = image_ddp.gather_scores(session, score)
            expected = torch.tensor([1., 2., 3., 4.])
            assert torch.equal(global_score.raw["a"], expected)
            assert torch.equal(global_score.weighted, expected * 0.5 if space == "raw" else (expected - 1) / 4)
            assert global_score.diagnostics["tag"].tolist() == [-10., 0., -10., 1.]
        bad = weighted_score({"a": raw}, {"a": float(rank + 1)}, space="raw")
        with pytest.raises(Exception, match="identity differs"):
            image_ddp.gather_scores(session, bad)
        dist.barrier()


def failure_worker(rank, path, root):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
                      VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS="15")
    session = image_ddp.distributed_session
    image_ddp.distributed_session = lambda *args, **kwargs: session(
        *args, **kwargs, init_method=f"file://{root}/rendezvous")
    sd3.load_components = tiny_parts
    score = sd3._score

    def fail(*args, **kwargs):
        if rank == 1:
            raise ValueError("injected scorer failure")
        return score(*args, **kwargs)

    sd3._score = fail
    with pytest.raises(RuntimeError, match="evaluation generation/scoring"):
        main(["--config", path])
    Path(root, f"failed-{rank}").write_text("coordinated")


def grpo_edge_worker(rank, path, root):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
                      VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS="20")
    session = image_ddp.distributed_session
    image_ddp.distributed_session = lambda *args, **kwargs: session(
        *args, **kwargs, init_method=f"file://{root}/rendezvous")
    sd3.load_components = tiny_parts
    calls = [0]

    def advantages(rewards, prompts):
        calls[0] += 1
        # First globally empty; subsequently rank zero has only padding rows.
        return torch.zeros(4) if calls[0] == 1 else torch.tensor([0., 0., -1., 1.])

    image_ddp.prompt_advantages = advantages
    assert main(["--config", path]) == 0


def test_grpo_collective_skip_and_zero_signal_rank_padding(tmp_path):
    path = configured(tmp_path, "flow_grpo_fast")
    ctx = mp.spawn(grpo_edge_worker, args=(str(path), str(tmp_path)), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("GRPO padding test exceeded 60s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    status = json.loads((tmp_path / "run/status.json").read_text())
    assert status["optimizer_steps"] == 4
    assert status["attempts"] == 3 and status["completed_rollouts"] == 2
    logs = [json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert [row["train/optimizer_step"] for row in logs] == [0, 1, 2, 3, 4]
    assert logs[0]["system/skipped_zero_advantage"] == 1
    assert all(row["grpo/nonzero_rows"] == 2 and row["grpo/retained_rows"] == 4 for row in logs[1:])


@pytest.mark.parametrize("case", ["scores", "scorer_failure"])
def test_global_reward_contract_and_coordinated_scorer_failure(tmp_path, case):
    if case == "scores":
        target, args = score_worker, (str(tmp_path),)
    else:
        path = configured(tmp_path, "diffusionart")
        target, args = failure_worker, (str(path), str(tmp_path))
    ctx = mp.spawn(target, args=args, nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("reward coordination test exceeded 60s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    if case == "scorer_failure":
        assert all((tmp_path / f"failed-{rank}").exists() for rank in range(2))
        assert not (tmp_path / "run/status.json").exists()
        assert (tmp_path / "run/metrics.jsonl").read_text() == ""
        assert not list((tmp_path / "run").glob("evaluation/*/*/manifest.json"))
