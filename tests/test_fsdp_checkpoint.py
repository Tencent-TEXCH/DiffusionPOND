import copy
import json
import random
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from visual_rl.training import checkpoint_retention as retention
from visual_rl.training import fsdp_checkpoint as checkpoint
from visual_rl.training.checkpoint import rng_state
from visual_rl.training.state import Progress


class Cursor:
    def __init__(self, value):
        self.value = value

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


class Block(torch.nn.Linear):
    _version = 3

    def __init__(self, padding=False):
        super().__init__(3, 3, bias=not padding)
        self.register_buffer("counter", torch.zeros(1))
        self.register_buffer("transient", torch.zeros(1), persistent=False)

    def forward(self, x):
        return super().forward(x) + self.counter / 100 + self.transient / 100


class Scalar(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x * self.scale


def make_model(mixed=False, nested=True, reverse=False, padding=False, scalar=False, frozen=False, device="cuda"):
    first, second = Block(padding), Block(padding)
    first.requires_grad_(not frozen)  # A frozen first layer stands in for a LoRA's base model.
    module = torch.nn.Sequential(first, torch.nn.Tanh(), second)
    if scalar:
        module = Scalar()
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    if nested and not scalar:
        fully_shard(first, mesh=mesh, reshard_after_forward=True)
    model = fully_shard(module, mesh=mesh, reshard_after_forward=True)
    model._test_mixed = mixed
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(list(reversed(parameters)) if reverse else parameters, lr=0.003)
    return model, optimizer


def update(model, optimizer, generator, cursor, rank):
    device = next(model.parameters()).device
    x = torch.randn(3, 3, device=device) + torch.rand(3, 3, generator=generator).to(device)
    y = random.random() + np.random.rand() + cursor.value / 100
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model._test_mixed):
        (model(x).float() - y).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for buffer in model.buffers():
        buffer.add_(rank + 1)
    cursor.value += 3


def equal(left, right):
    if isinstance(left, DTensor):
        left, right = left.to_local(), right.to_local()
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    else:
        assert left == right


def snapshot(model, optimizer, cursor, generator):
    return copy.deepcopy((list(model.parameters()), list(model.buffers()), optimizer.state_dict(),
                          cursor.state_dict(), rng_state(cuda_device=next(model.parameters()).device),
                          generator.get_state()))


def worker(rank, root, mode):
    device = torch.device("cuda", rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", rank=rank, world_size=2,
                            init_method=f"file://{root}/rendezvous",
                            timeout=timedelta(seconds=2 if mode == "slow_cleanup" else 20))
    try:
        torch.manual_seed(35)
        frozen = mode in {"frozen", "legacy_full"}
        model, optimizer = make_model(mixed=mode in {"mixed", "cuda"}, padding=mode == "padding",
                                      scalar=mode == "scalar", frozen=frozen, device=device)
        cursor, generator = Cursor(rank * 100), torch.Generator().manual_seed(40 + rank)
        torch.manual_seed(60 + rank)
        random.seed(50 + rank)
        np.random.seed(70 + rank)
        for _ in range(2):
            update(model, optimizer, generator, cursor, rank)
        progress = Progress(attempts=1, completed_rollouts=1, optimizer_steps=2,
                            elapsed_seconds=10 + rank, training_seconds=8 + rank)
        kwargs = dict(model=model, optimizer=optimizer, config_sha256="a" * 64,
                      stateful={"cursor": cursor}, generators={"sampling": generator})
        output = Path(root, "checkpoints")
        if mode in {"bad_names", "gradients", "step_mismatch"}:
            if rank == 1:
                if mode == "bad_names":
                    kwargs["stateful"][1] = cursor
                elif mode == "gradients":
                    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
                else:
                    progress.optimizer_steps += 1
            with pytest.raises(checkpoint.DistributedCheckpointError):
                checkpoint.save_fsdp_checkpoint(output, progress=progress, **kwargs)
            assert not output.exists()
            return
        before = snapshot(model, optimizer, cursor, generator)
        started = threading.Event()
        if mode == "slow_cleanup" and rank == 0:
            original_cleanup = retention.retain_checkpoints

            def delayed(*args, **kwargs):
                started.set()
                time.sleep(5)
                original_cleanup(*args, **kwargs)

            retention.retain_checkpoints = delayed
        if mode == "legacy_full":
            checkpoint._MODEL_FORMAT = checkpoint._LEGACY_MODEL_FORMAT  # write the previous format
        begin = time.monotonic()
        receipt = checkpoint.save_fsdp_checkpoint(output, progress=progress,
                                                 keep_last=2 if mode in {"retention", "publication_failure", "write_failure", "slow_cleanup"} else None,
                                                 **kwargs)
        if mode == "slow_cleanup":
            assert time.monotonic() - begin < 2
            if rank == 0:
                assert started.wait(timeout=1)
            update(model, optimizer, generator, cursor, rank)
            flag = torch.ones(1, device=device)
            dist.all_reduce(flag)
            assert flag.item() == 2
            time.sleep(5.5)
            if rank == 0:
                assert retention._WORKER.wait_idle(timeout=1)
                retention.retain_checkpoints = original_cleanup
            return
        if mode in {"retention", "publication_failure", "write_failure"}:
            if rank == 0:
                assert retention._WORKER.wait_idle(timeout=10)
            dist.barrier()
        equal(before, snapshot(model, optimizer, cursor, generator))
        payload = torch.load(receipt.parent / f"rank-{rank:05d}.pt", weights_only=True)
        assert payload["model_format"] == checkpoint._MODEL_FORMAT
        checkpoint._MODEL_FORMAT = checkpoint.DCP_MODEL_FORMATS[1]
        saved = {key.removeprefix("model.") for key in
                 dcp.FileSystemReader(receipt.parent / "distributed").read_metadata().state_dict_metadata
                 if key.startswith("model.")}
        # Only trainable parameters are stored, unless the checkpoint uses the previous full format.
        assert saved & {name for name, _ in model.named_parameters()} == {
            name for name, p in model.named_parameters() if p.requires_grad or mode == "legacy_full"}
        assert (receipt.parent / "distributed/.metadata").exists()
        assert all(isinstance(p, DTensor) for p in model.parameters())
        # Per-parameter shards, including uneven and empty shards, are owned by DCP.
        assert sum(p.numel() for p in model.parameters()) == (1 if mode == "scalar" else 18 if mode == "padding" else 24)
        dist.barrier()

        if mode == "retention":
            second = checkpoint.save_fsdp_checkpoint(output, progress=progress, **kwargs, keep_last=2)
            if rank == 0:
                assert retention._WORKER.wait_idle(timeout=10)
            dist.barrier()
            current = checkpoint.save_fsdp_checkpoint(output, progress=progress, **kwargs, keep_last=2)
            if rank == 0:
                assert retention._WORKER.wait_idle(timeout=10)
            dist.barrier()
            assert not receipt.parent.exists()
            assert second.exists() and current.exists()
            assert checkpoint.load_fsdp_checkpoint(current, **kwargs) == progress
            equal(before, snapshot(model, optimizer, cursor, generator))
            return
        if mode == "publication_failure":
            original = checkpoint.atomic_json
            latest = (output / "latest.json").read_bytes()
            if rank == 0:
                def fail(path, value):
                    if path.name == "latest.json":
                        raise OSError("injected publication failure")
                    return original(path, value)
                checkpoint.atomic_json = fail
            try:
                with pytest.raises(checkpoint.DistributedCheckpointError, match="publication"):
                    checkpoint.save_fsdp_checkpoint(output, progress=progress, **kwargs, keep_last=1)
            finally:
                checkpoint.atomic_json = original
            assert (output / "latest.json").read_bytes() == latest
            assert checkpoint.load_fsdp_checkpoint(receipt, **kwargs) == progress
            return

        if mode in {"resume", "mixed", "padding", "scalar", "cuda", "frozen", "legacy_full"}:
            for _ in range(2):
                update(model, optimizer, generator, cursor, rank)
            expected = snapshot(model, optimizer, cursor, generator)
            expected_draws = (random.random(), np.random.rand(), torch.rand(3),
                              torch.rand(3, device=device), torch.rand(3, generator=generator))
            model2, optimizer2 = make_model(mixed=mode in {"mixed", "cuda"}, padding=mode == "padding",
                                            scalar=mode == "scalar", frozen=frozen, device=device)
            cursor2, generator2 = Cursor(-1), torch.Generator().manual_seed(999)
            assert not optimizer2.state
            if mode == "frozen":
                # Frozen parameters come from the configured base model, not the checkpoint.
                with torch.no_grad():
                    for target, source in zip(model2[0].parameters(), model[0].parameters()):
                        target.to_local().copy_(source.to_local())
            if mode == "legacy_full":
                assert not torch.equal(model2[0].weight.to_local(), model[0].weight.to_local())
            restored = checkpoint.load_fsdp_checkpoint(
                receipt, model=model2, optimizer=optimizer2, config_sha256="a" * 64,
                stateful={"cursor": cursor2}, generators={"sampling": generator2})
            assert restored == progress
            for _ in range(2):
                update(model2, optimizer2, generator2, cursor2, rank)
            equal(expected, snapshot(model2, optimizer2, cursor2, generator2))
            equal(expected_draws, (random.random(), np.random.rand(), torch.rand(3),
                                   torch.rand(3, device=device), torch.rand(3, generator=generator2)))
            if mode == "cuda":
                dist.barrier()
                if rank == 0:
                    (receipt.parent / "rank-00001.pt").write_bytes(b"corrupt")
                dist.barrier()
                before = snapshot(model2, optimizer2, cursor2, generator2)
                with pytest.raises(checkpoint.DistributedCheckpointError, match="integrity validation"):
                    checkpoint.load_fsdp_checkpoint(
                        receipt, model=model2, optimizer=optimizer2, config_sha256="a" * 64,
                        stateful={"cursor": cursor2}, generators={"sampling": generator2})
                equal(before, snapshot(model2, optimizer2, cursor2, generator2))
        elif mode in {"legacy", "model_format", "dcp_corrupt", "dcp_missing"}:
            if rank == 0:
                manifest = json.loads(receipt.read_text())
                if mode == "legacy":
                    manifest["schema_version"] = 1
                    manifest["model_format"] = "cpu-local-shards-v1"
                elif mode == "model_format":
                    manifest["model_format"] = "unknown"
                else:
                    target = receipt.parent / manifest["distributed_files"][0]["file"]
                    if mode == "dcp_corrupt":
                        target.write_bytes(b"corrupt")
                    else:
                        target.unlink()
                checkpoint.atomic_json(receipt, manifest)
            dist.barrier()
            before = snapshot(model, optimizer, cursor, generator)
            with pytest.raises(checkpoint.DistributedCheckpointError, match="integrity validation"):
                checkpoint.load_fsdp_checkpoint(receipt, **kwargs)
            equal(before, snapshot(model, optimizer, cursor, generator))
        elif mode == "extraction_failure":
            original = checkpoint.get_state_dict

            def fail(*args, **kwargs):
                raise ValueError("native extraction failed")

            checkpoint.get_state_dict = fail
            try:
                # Collective-phase errors propagate directly, without entering
                # _Group.local's additional (potentially mismatched) error vote.
                with pytest.raises(ValueError, match="native extraction failed"):
                    checkpoint.save_fsdp_checkpoint(output, progress=progress, **kwargs)
                with pytest.raises(ValueError, match="native extraction failed"):
                    checkpoint.load_fsdp_checkpoint(receipt, **kwargs)
            finally:
                checkpoint.get_state_dict = original
        elif mode == "write_failure":
            latest = (output / "latest.json").read_bytes()
            original = checkpoint.write_state
            if rank == 1:
                def fail(*args):
                    raise OSError("injected rank-local storage failure")
                checkpoint.write_state = fail
            try:
                with pytest.raises(checkpoint.DistributedCheckpointError, match="serialization"):
                    checkpoint.save_fsdp_checkpoint(output, progress=progress, **kwargs, keep_last=1)
            finally:
                checkpoint.write_state = original
            assert (output / "latest.json").read_bytes() == latest
            assert len(list(output.glob("*/manifest.json"))) == 1
            assert checkpoint.load_fsdp_checkpoint(receipt, **kwargs) == progress
        elif mode == "apply_failure":
            if rank == 1:
                def reject(state):
                    raise ValueError("injected component load failure")
                cursor.load_state_dict = reject
            with pytest.raises(checkpoint.DistributedCheckpointError, match="terminal on error"):
                checkpoint.load_fsdp_checkpoint(receipt, **kwargs)
        else:
            update(model, optimizer, generator, cursor, rank)
            if mode == "corrupt" and rank == 0:
                (receipt.parent / "rank-00001.pt").write_bytes(b"corrupt")
            if mode == "world" and rank == 0:
                manifest = json.loads(receipt.read_text())
                manifest["layout"]["world_size"] = 3
                receipt.write_text(json.dumps(manifest))
            if mode == "config":
                kwargs["config_sha256"] = "b" * 64
            if mode == "wrapping":
                model, optimizer = make_model(nested=False)
                kwargs.update(model=model, optimizer=optimizer)
            if mode == "optimizer_order":
                model, optimizer = make_model(reverse=True)
                kwargs.update(model=model, optimizer=optimizer)
            if mode == "components":
                kwargs["stateful"] = {}
            dist.barrier()
            before = snapshot(model, optimizer, cursor, generator)
            with pytest.raises(checkpoint.DistributedCheckpointError, match="integrity validation"):
                checkpoint.load_fsdp_checkpoint(receipt, **kwargs)
            equal(before, snapshot(model, optimizer, cursor, generator))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP2 requires two CUDA GPUs")
@pytest.mark.parametrize("mode", ["resume", "retention", "slow_cleanup", "publication_failure", "mixed", "padding", "scalar", "write_failure", "corrupt", "world",
                                  "config", "wrapping", "optimizer_order", "components",
                                  "bad_names", "gradients", "step_mismatch", "apply_failure",
                                  "extraction_failure", "legacy", "dcp_corrupt", "dcp_missing", "model_format",
                                  "frozen", "legacy_full"])
def test_real_fsdp_checkpoint(tmp_path, mode):
    run_workers(tmp_path, mode)


def run_workers(tmp_path, mode):
    ctx = mp.spawn(worker, args=(str(tmp_path), mode), nprocs=2, join=False)
    deadline = time.monotonic() + 180
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("FSDP checkpoint regression exceeded 180s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
                    reason="requires two authorized CUDA GPUs and NCCL")
def test_two_gpu_cuda_bf16_checkpoint_resume(tmp_path):
    run_workers(tmp_path, "cuda")
