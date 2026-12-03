"""Two-rank distributed scaled update overflow and retry tests."""

import copy
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.parallel import DistributedDataParallel as DDP

from visual_rl.training.checkpoint import load_checkpoint, save_checkpoint
from visual_rl.training.state import PolicyShadow, Progress
from visual_rl.training.update import TerminalStepError, accumulated_step


from fixtures.scaled_update import CountingAdamW, RecordingScaler, run

class LocalOverflowScaler(RecordingScaler):
    """Inject after DDP reduction to exercise rank-local overflow consensus."""

    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.unscales = 0

    def unscale_(self, optimizer):
        if self.rank == 1 and self.unscales == 0:
            optimizer.param_groups[0]["params"][0].grad.fill_(float("inf"))
        self.unscales += 1
        return super().unscale_(optimizer)


def distributed_worker(rank, init_file, mode):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        if mode == "mismatch":
            for key, different in [
                ("scale", 64.0), ("_growth_tracker", 1), ("growth_factor", 4.0),
                ("backoff_factor", 0.25), ("growth_interval", 3), ("retry_limit", 1),
            ]:
                model = DDP(torch.nn.Linear(3, 2))
                optimizer = CountingAdamW(model.parameters())
                scaler = RecordingScaler()
                if rank == 1 and key != "retry_limit":
                    state = scaler.state_dict()
                    state[key] = different
                    scaler.load_state_dict(state)
                limit = different if key == "retry_limit" and rank == 1 else 16
                with pytest.raises(RuntimeError, match="identical scaler state"):
                    run(model, optimizer, lambda rows: pytest.fail("unexpected forward"),
                        scaler=scaler, max_scale_retries=limit)
                assert optimizer.steps == scaler.steps == 0
                assert all(p.grad is None for p in model.parameters())
            return

        if mode == "fsdp":
            model = fully_shard(torch.nn.Linear(3, 2), mesh=init_device_mesh("cpu", (2,)))
            optimizer = CountingAdamW(model.parameters())
            with pytest.raises(ValueError, match="FSDP with a GradScaler"):
                run(model, optimizer, lambda rows: pytest.fail("unexpected forward"),
                    scaler=RecordingScaler())
            assert optimizer.steps == 0
            assert all(p.grad is None for p in model.parameters())
            return

        torch.manual_seed(41)
        module = torch.nn.Linear(3, 2)
        reference = copy.deepcopy(module)
        model = DDP(module)
        optimizer, control = CountingAdamW(model.parameters()), CountingAdamW(reference.parameters())
        x, y = torch.randn(7, 3), torch.randn(7, 2)
        indices = [0, 1, 2, 3] if rank == 0 else [4, 5, 6, 0]
        scaler = LocalOverflowScaler(rank) if mode == "local_overflow" else RecordingScaler()
        state = scaler.state_dict()
        state["_growth_tracker"] = 1
        scaler.load_state_dict(state)
        calls = []

        def loss(rows):
            assert optimizer.steps == scaler.steps == 0
            assert not optimizer.state
            calls.append(list(rows))
            actual = [indices[i] for i in rows]
            result = (model(x[actual]) - y[actual]).square().mean(1)
            result = result * result.new_tensor([0 if rank == 1 and i == 3 else 1 for i in rows])
            if mode == "backward_overflow" and rank == 1 and len(calls) == 1:
                result.register_hook(lambda grad: torch.full_like(grad, float("inf")))
            return result

        metrics = accumulated_step(
            model, optimizer, list(range(4)), loss, microbatch=2,
            denominator=4 if rank == 0 else 3, max_grad_norm=0.1, scaler=scaler,
        )
        assert calls == [[0, 1], [2, 3]] * 2
        assert metrics["train/overflow_retries"] == 1
        assert metrics["train/loss_scale"] == metrics["train/next_loss_scale"] == 64
        assert scaler.state_dict()["_growth_tracker"] == 1
        assert scaler.updates == [64.0, None]
        assert optimizer.steps == scaler.steps == 1
        assert all(p.grad is None for p in model.parameters())
        full_loss = (reference(x) - y).square().mean(1).mean()
        full_loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1)
        control.step()
        assert metrics["train/loss"] == pytest.approx(full_loss.item(), abs=2e-7)
        assert metrics["train/grad_norm/before_clip"] == pytest.approx(norm.item(), abs=2e-7)
        for expected, actual in zip(reference.parameters(), module.parameters()):
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
        states = [None, None]
        dist.all_gather_object(states, scaler.state_dict())
        assert states[0] == states[1]
        weights = [torch.empty_like(module.weight) for _ in range(2)]
        dist.all_gather(weights, module.weight.detach())
        assert torch.equal(weights[0], weights[1])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("mode", ["backward_overflow", "local_overflow", "mismatch", "fsdp"])
def test_two_rank_scaled_update(tmp_path, mode):
    context = mp.spawn(
        distributed_worker, args=(str(tmp_path / "rendezvous"), mode), nprocs=2, join=False,
    )
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("scaled DDP regression exceeded 60 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
