"""Preserve native FA3 outputs during checkpoint recomputation, on GPU."""

import importlib
from functools import partial

from diffusers.models import attention_dispatch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts


def enable_attention_checkpoint(module, num_blocks=None):
    if not module.is_gradient_checkpointing:
        raise ValueError("Attention preservation requires gradient checkpointing")
    # Resolve the installed Hub operator rather than hard-code its versioned
    # namespace. Save all native outputs (including LSE); leave backward intact.
    entry = attention_dispatch._HUB_KERNELS_REGISTRY[
        attention_dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB
    ]
    kernel = entry.kernel_fn
    if kernel is None:
        raise ValueError("Attention preservation requires the loaded FA3 varlen Hub backend")
    interface = importlib.import_module(kernel.__module__)
    forward = getattr(interface, "_flash_attn_forward", None)
    op = getattr(forward, "_opoverload", None)
    if op is None or op._schema.name.rsplit("::", 1)[-1] != "_flash_attn_forward":
        raise ValueError("Unsupported FA3 forward operator; refusing an ineffective checkpoint policy")
    context_fn = partial(create_selective_checkpoint_contexts, [op])
    preserved = partial(checkpoint, use_reentrant=False, context_fn=context_fn)
    if num_blocks is not None:
        blocks = module.transformer_blocks
        if not 0 < num_blocks <= len(blocks):
            raise ValueError("preserve_attention_blocks must be within the transformer block count")
        selected = set(blocks[:num_blocks])

        def checkpoint_selected(function, *args, **kwargs):
            if function in selected:
                return preserved(function, *args, **kwargs)
            return checkpoint(function, *args, use_reentrant=False, **kwargs)

        checkpoint_fn = checkpoint_selected
    else:
        checkpoint_fn = preserved
    module.enable_gradient_checkpointing(gradient_checkpointing_func=checkpoint_fn)
    return op
