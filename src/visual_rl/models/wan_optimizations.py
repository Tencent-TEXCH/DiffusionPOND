"""Wan runtime optimization switches and regional block compilation."""

import os

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper


def optimizations_enabled() -> bool:
    """Return whether the optional POND_OPTIMIZE=1 optimization bundle is active (RoPE boundaries remain enabled independently)."""
    return os.environ.get("POND_OPTIMIZE", "0") == "1"


def compile_blocks(transformer: torch.nn.Module, *, fullgraph: bool = False) -> torch.nn.Module:
    """Apply regional torch.compile to each Wan transformer block without altering parameter or state_dict names."""
    # Triton can contract multiply/add differently in inference and
    # AOTAutograd graphs, changing BF16-rounded outputs. Use the same arithmetic
    # for every block/step; retain fusion and no_grad rollout. PyTorch 2.6
    # exposes this Triton setting via the environment, not compile options.
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"
    # Torch 2.6 specializes wrappers per layer, grad mode and score adapter. Every
    # block shares one Module.forward code object, so both the per-variant limit and
    # the accumulated one (default 256, exceeded by 14B's 40 blocks) must cover the
    # whole model: raising only cache_size_limit fails on the first grad-enabled call.
    budget = 16 * len(transformer.blocks)
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, budget)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, budget
    )
    # Torch 2.6's WOQ pattern matcher dereferences .meta on PEFT's scalar scale.
    # Keep Inductor codegen/fusion, but skip this incompatible pattern pass.
    # Keep eager BF16 intermediate rounding across fused pointwise operations.
    options: dict[str, bool] = {"emulate_precision_casts": True}
    if torch.__version__.startswith("2.6."):
        options["pattern_matcher"] = False
    for block in transformer.blocks:
        block.forward = torch.compile(
            block.forward, dynamic=False, fullgraph=fullgraph, options=options
        )
    return transformer


def compile_streaming_blocks(model: torch.nn.Module, *, fullgraph: bool = True) -> torch.nn.Module:
    """Compile checkpoint wrapper and streaming block together while bypassing checkpointing during no-grad cache updates."""

    def bypass_inference(wrapper: CheckpointWrapper) -> None:
        checkpointed = wrapper.forward
        raw = wrapper._checkpoint_wrapped_module.forward

        def forward(*args: object, **kwargs: object) -> object:
            if not torch.is_grad_enabled():
                return raw(*args, **kwargs)
            return checkpointed(*args, **kwargs)

        wrapper.forward = forward

    for block in model.blocks:
        if isinstance(block, CheckpointWrapper):
            bypass_inference(block)
    return compile_blocks(model, fullgraph=fullgraph)
