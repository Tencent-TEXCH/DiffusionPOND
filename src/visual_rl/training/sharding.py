"""FSDP2 video policy with per-parameter shards and FP32 master weights."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from functools import partial
from typing import Protocol

import torch
from torch.distributed._composable.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts


class BlockCompiler(Protocol):
    """Callback compiling wrapped transformer blocks prior to FSDP sharding."""

    def __call__(self, model: torch.nn.Module, *, fullgraph: bool = True) -> torch.nn.Module | None: ...


def _selective_context(
    policy: str,
) -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    attention_ops = {torch.ops.aten._scaled_dot_product_cudnn_attention.default,
                     torch.ops.aten._scaled_dot_product_flash_attention.default,
                     torch.ops.aten._scaled_dot_product_efficient_attention.default}
    matrix_ops = {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}

    def choose(
        ctx: object, op: object, *args: object, **kwargs: object
    ) -> CheckpointPolicy:
        name = str(op)
        save = (op in attention_ops or ("flash_attn_3" in name and "forward" in name)
                or (policy == "mm" and op in matrix_ops))
        return CheckpointPolicy.MUST_SAVE if save else CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(choose)


def wrap_video_policy(
    model: torch.nn.Module,
    *,
    device: str | torch.device,
    block_types: Sequence[type[torch.nn.Module]],
    activation_checkpointing: bool,
    reshard_after_forward: bool = True,
    checkpoint_policy: str = "block",
    compile_fn: BlockCompiler | None = None,
    frozen: bool = False,
) -> torch.nn.Module:
    """Apply activation checkpointing, optional block compilation, and FSDP2 sharding in place before optimizer or shadow creation."""
    if checkpoint_policy not in ("block", "attention", "mm"):
        raise ValueError("checkpoint_policy must be block, attention or mm")
    if type(reshard_after_forward) is not bool:
        raise ValueError("reshard_after_forward must be boolean")
    if not block_types or not all(isinstance(kind, type) for kind in block_types):
        raise ValueError("explicit native transformer block classes required")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("video FSDP2 requires FP32 master parameters")
    trainable = any(p.requires_grad for p in model.parameters())
    if frozen and (trainable or activation_checkpointing):
        raise ValueError("a frozen FSDP2 model has no trainable parameters or activation checkpointing")
    if not frozen and not trainable:
        raise ValueError("video FSDP2 requires trainable parameters")
    if any(isinstance(module, FSDPModule) for module in model.modules()):
        raise ValueError("policy is already sharded")
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = False
    if activation_checkpointing:
        extra = {} if checkpoint_policy == "block" else {"context_fn": partial(_selective_context, checkpoint_policy)}
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT, **extra),
            check_fn=lambda module: isinstance(module, tuple(block_types)),
        )
    if compile_fn is not None:
        compile_fn(model, fullgraph=True)
    mesh = init_device_mesh(torch.device(device).type, (torch.distributed.get_world_size(),))
    policy = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32,
                                  cast_forward_inputs=False)
    compiled_wrappers = {m for m in model.modules()
                         if compile_fn is not None and isinstance(m, CheckpointWrapper)}
    wrapped_blocks = {id(m._checkpoint_wrapped_module) for m in compiled_wrappers}
    for module in list(model.modules()):
        is_block = isinstance(module, tuple(block_types)) or module in compiled_wrappers
        if module is not model and id(module) not in wrapped_blocks and is_block:
            fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=reshard_after_forward)
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=reshard_after_forward)
    return model
