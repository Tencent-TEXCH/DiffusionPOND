"""Run with torchrun --standalone --nproc_per_node=2 -m pytest -s this_file."""

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Requires torchrun on at least two CUDA devices",
)
def test_online_sampling_residency_preserves_outputs_gradients_and_policies():
    from torch.distributed.fsdp import FSDPModule, fully_shard
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group
    from torch.distributed.tensor import DTensor

    from verl_omni.workers.engine.fsdp.bondmd_impl import BoNDMDDiffusersFSDPEngine

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("nccl")
    try:
        torch.manual_seed(8)
        model = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024, bias=False) for _ in range(4)]).cuda()
        for layer in model:
            fully_shard(layer, reshard_after_forward=True)
        fully_shard(model, reshard_after_forward=True)
        engine = object.__new__(BoNDMDDiffusersFSDPEngine)
        engine.module = model
        cfg = SimpleNamespace(online_sample_keep_unsharded=False)
        engine.model_config = SimpleNamespace(bondmd=cfg)

        def sample(seed, enabled):
            cfg.online_sample_keep_unsharded = enabled
            torch.manual_seed(seed)
            x = torch.randn(8, 1024, device="cuda")
            with engine._online_sampling_context():
                for _ in range(4):
                    x = 0.7 * x + 0.3 * model(x)
            assert not x.requires_grad
            assert all(isinstance(p, DTensor) for p in model.parameters())
            return x

        def policies():
            result = []
            for m in model.modules():
                if isinstance(m, FSDPModule):
                    state = m._get_fsdp_state()
                    result.append(
                        (
                            state._auto_reshard_after_forward,
                            tuple(
                                (g.post_forward_mesh_info, g.reshard_after_backward) for g in state._fsdp_param_groups
                            ),
                        )
                    )
            return result

        # Initialize lazy FSDP state before measuring collectives and policies.
        sample(17, False)
        before = policies()
        real_gather = _fsdp_param_group.foreach_all_gather
        with patch.object(_fsdp_param_group, "foreach_all_gather", wraps=real_gather) as gather:
            baseline = sample(17, False)
            baseline_gathers = gather.call_count
        with patch.object(_fsdp_param_group, "foreach_all_gather", wraps=real_gather) as gather:
            resident = sample(17, True)
            resident_gathers = gather.call_count
        assert policies() == before
        assert baseline_gathers == 4 * resident_gathers > 0
        torch.testing.assert_close(resident, baseline, rtol=0, atol=0)

        # A later score-training backward must behave identically.
        model(baseline).square().mean().backward()
        baseline_grads = [p.grad.to_local().clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        resident = sample(17, True)
        model(resident).square().mean().backward()
        for param, expected in zip(model.parameters(), baseline_grads, strict=True):
            torch.testing.assert_close(param.grad.to_local(), expected, rtol=0, atol=0)
        model.zero_grad(set_to_none=True)

        with pytest.raises(RuntimeError, match="sampling cancelled"):
            with engine._online_sampling_context():
                model(torch.zeros(8, 1024, device="cuda"))
                raise RuntimeError("sampling cancelled")
        assert policies() == before
        assert all(isinstance(p, DTensor) for p in model.parameters())
        sample(18, True)

        timings = {}
        for enabled in (False, True):
            sample(20, enabled)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for i in range(10):
                sample(100 + i, enabled)
            torch.cuda.synchronize()
            timings[str(enabled)] = {
                "seconds_per_sample": (time.perf_counter() - start) / 10,
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
            }
        if torch.distributed.get_rank() == 0:
            print(
                json.dumps(
                    {
                        "all_gathers_per_four_step_sample": [baseline_gathers, resident_gathers],
                        "outputs_and_training_gradients_bitwise_equal": True,
                        "scope": "two-GPU synthetic four-layer FSDP2 model, not full H3",
                        "timings": timings,
                    },
                    indent=2,
                )
            )
    finally:
        torch.distributed.destroy_process_group()
