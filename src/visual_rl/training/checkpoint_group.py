"""Model-independent checkpoint collectives, with explicit DDP/FSDP binding."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Protocol

import torch
import torch.distributed as dist
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel


class LocalWork(Protocol):
    """Zero-argument rank-local operation guarded by collective error reduction."""

    def __call__(self) -> object: ...


class DistributedCheckpointError(RuntimeError):
    """All participating ranks must leave the failed checkpoint operation."""


class CheckpointGroup:
    """Own the collective context only; the caller owns the model and its state."""

    def __init__(self, group: dist.ProcessGroup, device: torch.device) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.device = device

    @classmethod
    def for_ddp(cls, model: torch.nn.Module) -> CheckpointGroup:
        if not dist.is_initialized() or not isinstance(model, DistributedDataParallel):
            raise ValueError("distributed checkpoint requires initialized DDP")
        return cls(model.process_group, next(model.parameters()).device)

    @classmethod
    def for_fsdp(cls, model: torch.nn.Module) -> CheckpointGroup:
        if not dist.is_initialized() or not isinstance(model, FSDPModule):
            raise ValueError("FSDP checkpoint requires an initialized FSDP2 root")
        # No-grad evaluation may retain gathered root parameters in PyTorch 2.6.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        parameter = next(model.parameters())
        if not isinstance(parameter, DTensor):
            raise ValueError("checkpoint requires resharded DTensor parameters")
        return cls(parameter.device_mesh.get_group(), parameter.to_local().device)

    def local(self, label: str, function: LocalWork) -> object:
        error: Exception | None = None
        result: object = None
        try:
            result = function()
        except Exception as exc:
            error = exc
        flag = torch.tensor(int(error is None), device=self.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
        if not flag.item():
            raise DistributedCheckpointError(f"checkpoint {label} failed on at least one rank") from error
        return result

    def agree(self, value: object) -> None:
        encoded = self.local("identity encoding", lambda: json.dumps(value, sort_keys=True, allow_nan=False).encode())
        digest = torch.tensor(list(hashlib.sha256(encoded).digest()), device=self.device, dtype=torch.int32)
        lower, upper = digest.clone(), digest.clone()
        dist.all_reduce(lower, op=dist.ReduceOp.MIN, group=self.group)
        dist.all_reduce(upper, op=dist.ReduceOp.MAX, group=self.group)
        if not torch.equal(lower, upper):
            raise DistributedCheckpointError("checkpoint identities differ across ranks")

    def token(self) -> str:
        value = torch.tensor(list(uuid.uuid4().bytes) if self.rank == 0 else [0] * 16,
                             device=self.device, dtype=torch.uint8)
        dist.broadcast(value, src=dist.get_global_rank(self.group, 0), group=self.group)
        return bytes(value.cpu().tolist()).hex()
