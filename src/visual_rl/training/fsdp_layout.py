"""FSDP model topology shared by checkpoint and parameter-shadow contracts."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from visual_rl.training.checkpoint_group import CheckpointGroup


def type_name(value: object) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def model_layout(model: torch.nn.Module, group: CheckpointGroup) -> dict[str, object]:
    parameters = dict(model.named_parameters())
    if any(not isinstance(p, DTensor) for p in parameters.values()):
        raise ValueError("FSDP2 checkpoint requires all parameters to be sharded")
    return {
        "torch": str(torch.__version__), "world_size": group.world,
        "members": dist.get_process_group_ranks(group.group), "device_type": group.device.type,
        "modules": [[name, type_name(module)] for name, module in model.named_modules()],
        "parameters": [[name, list(p.shape), str(p.dtype), p.requires_grad,
                        [str(placement) for placement in p.placements]] for name, p in parameters.items()],
        "buffers": [[name, list(b.shape)] for name, b in model.named_buffers()],
    }
