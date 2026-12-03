"""Shared FSDP video test helpers and multi-rank worker."""

from __future__ import annotations

import copy
import faulthandler
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from fixtures.common import assert_tree_equal
from fixtures.video import Transformer, components

from visual_rl.backends import hunyuan
from visual_rl.train import main
from visual_rl.training.sharding import wrap_video_policy


def local_state(value):
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        return value.to_local().detach().clone()
    if isinstance(value, dict):
        return {key: local_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(local_state(item) for item in value)
    return value


def wrap(c, parts, session):
    module = parts.adapter.trainable_module
    module.scale = torch.nn.Parameter(module.scale.detach().reshape(1))
    return wrap_video_policy(
        module, device=session.device, block_types=(Transformer,), activation_checkpointing=False
    )


def fsdp_worker(rank, path, root, family="hunyuan", verify_modes=False):
    torch.cuda.set_device(rank)
    from visual_rl.backends import hunyuan_fsdp

    faulthandler.enable(all_threads=True)

    def phase(name):
        (Path(root) / f"rank-{rank}-phase.json").write_text(
            json.dumps({
                "rank": rank, "pid": os.getpid(), "family": family, "phase": name,
                "process_group_initialized": dist.is_initialized(),
            })
        )

    phase("worker-started")
    torch.set_num_threads(1)
    os.environ.update(
        RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
        VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS="30",
    )
    hunyuan.load_components = components
    if family == "pairwise":
        from visual_rl.algorithms import art_pairwise_covariance
        from visual_rl.training import video_pairwise

        original_prepare = video_pairwise.prepare

        def feedback(c, cache, scores, *, attempt, group_offset=0):
            if attempt == 1 or (attempt == 2 and rank == 0):
                return art_pairwise_covariance(
                    cache.endpoints, torch.zeros(len(cache.endpoints)),
                    c.sampling.samples_per_prompt, seed=42, round_index=attempt,
                    group_offset=group_offset,
                )
            return original_prepare(c, cache, scores, attempt=attempt, group_offset=group_offset)

        video_pairwise.prepare = feedback
    if family == "wan":
        from fixtures.wan import install_wan_components

        install_wan_components()
    hunyuan_fsdp.wrap_policy = wrap
    original_session = hunyuan_fsdp.distributed_session
    run_number = [0]

    def session(*args, **kwargs):
        run_number[0] += 1
        return original_session(*args, **kwargs, init_method=f"file://{root}/rendezvous-{run_number[0]}")

    hunyuan_fsdp.distributed_session = session
    original_save = hunyuan_fsdp.save_fsdp_checkpoint
    mode = ["continuous"]
    expected, observed = {}, {}
    receipt = [None]

    def save(*args, **kwargs):
        value = original_save(*args, **kwargs)
        receipt[0] = str(value)
        if kwargs["progress"].optimizer_steps == 4:
            target = expected if mode[0] == "continuous" else observed
            target.update(
                copy.deepcopy({
                    "parameters": [p.to_local().detach().clone() for p in kwargs["model"].parameters()],
                    "optimizer": local_state(kwargs["optimizer"].state_dict()),
                    "stateful": {name: item.state_dict() for name, item in kwargs["stateful"].items()},
                })
            )
        if mode[0] == "interrupted" and kwargs["progress"].optimizer_steps == 2:
            raise RuntimeError("test checkpoint interruption")
        return value

    hunyuan_fsdp.save_fsdp_checkpoint = save
    phase("continuous-run")
    assert main(["--config", path]) == 0
    assert not dist.is_initialized()
    mode[0] = "interrupted"
    target = str(Path(root) / "interrupted")
    phase("interruption-check")
    with pytest.raises(RuntimeError, match="test checkpoint interruption"):
        main(["--config", path, "--output-dir", target])
    assert not dist.is_initialized()
    mode[0] = "resumed"
    phase("resume-check")
    assert main(["--config", path, "--output-dir", target, "--resume", receipt[0]]) == 0
    assert_tree_equal(expected, observed)
    assert not dist.is_initialized()
    phase("completed-resume-check")
    assert main(["--config", path, "--output-dir", target, "--resume", receipt[0]]) == 0
    assert not dist.is_initialized()
    if verify_modes:
        directory = Path(target)
        recs = {
            name: (directory / name).read_bytes()
            for name in ("metrics.jsonl", "cost.json", "status.json")
        }
        phase("checkpoint-eval-only")
        assert main(["--config", path, "--output-dir", target, "--resume", receipt[0], "--eval-only"]) == 0
        assert recs == {name: (directory / name).read_bytes() for name in recs}
        (previous,) = directory.glob("checkpoints/step-000000002-*/manifest.json")
        phase("rewind-and-replay")
        assert (
            main(["--config", path, "--output-dir", target, "--resume", str(previous), "--resume-rewind"])
            == 0
        )
        assert_tree_equal(expected, observed)
        assert len(list(directory.glob("resume-history/*/resume.json"))) == 1
        assert not dist.is_initialized()
    (Path(root) / f"rank-{rank}-passed.json").write_text(json.dumps({"passed": True}))
    phase("worker-completed")
