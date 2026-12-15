# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent H3 requests in one FA3 varlen forward (no padding or shared times)."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from itertools import accumulate
from types import MethodType

import torch
from diffusers.models import attention_dispatch as dispatch
from diffusers.models.transformers import transformer_minimax_h3 as h3


@dataclass(frozen=True)
class PackedAttention:
    cu_seqlens: torch.Tensor
    max_seqlen: int
    lengths: tuple[int, ...]

    @classmethod
    def from_lengths(cls, lengths, device):
        if not lengths or min(lengths) <= 0:
            raise ValueError("Packed H3 requires nonempty independent sequences")
        return cls(
            torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device), max(lengths), tuple(lengths)
        )


class PackedH3AttnProcessor(h3.MiniMaxH3AttnProcessor):
    """Reuse native projections/RoPE and the installed FA3 varlen kernel."""

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if not isinstance(attention_mask, PackedAttention):
            return super().__call__(attn, hidden_states, rotary_emb, attention_mask)
        if hidden_states.shape[0] != 1 or self._parallel_config is not None:
            raise ValueError("Packed H3 currently requires SP=1 and one packed sequence")
        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q, k, v = (x.unflatten(-1, (attn.heads, -1)) for x in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if rotary_emb is not None:
            q, k = (h3._apply_rotary_emb(x, *rotary_emb) for x in (q, k))
        kernel = dispatch._HUB_KERNELS_REGISTRY[dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB].kernel_fn
        out = kernel(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            cu_seqlens_q=attention_mask.cu_seqlens,
            cu_seqlens_k=attention_mask.cu_seqlens,
            max_seqlen_q=attention_mask.max_seqlen,
            max_seqlen_k=attention_mask.max_seqlen,
            softmax_scale=None,
            causal=False,
        )
        if isinstance(out, tuple):
            out = out[0]
        out = out.unsqueeze(0).flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](out))


def _packed_forward(
    self,
    hidden_states,
    audio_hidden_states,
    encoder_hidden_states,
    timestep,
    timestep_indices,
    token_tags,
    position_ids,
    video_indices,
    audio_indices,
    text_indices,
    attention_kwargs=None,
    return_dict=True,
    packed_attention=None,
    text_lengths=None,
):
    if packed_attention is None:
        return self._unpacked_forward(
            hidden_states,
            audio_hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_indices,
            token_tags,
            position_ids,
            video_indices,
            audio_indices,
            text_indices,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )
    if attention_kwargs:
        raise ValueError("Packed training does not support per-call LoRA scaling")
    rotary = self.rope(position_ids)
    video = self.proj_in(hidden_states.to(h3.get_parameter_dtype(self.proj_in)))
    audio = self.audio_proj_in(audio_hidden_states.to(h3.get_parameter_dtype(self.audio_proj_in)))
    text = self.context_embedder(encoder_hidden_states.to(h3.get_parameter_dtype(self.context_embedder)))
    # The short text connector stays sample-local; the expensive DiT is packed.
    # This preserves its original GEMM shapes and avoids amplified BF16 rounding.
    text = torch.cat([self.token_refiner(part) for part in text.split(text_lengths, dim=1)], dim=1)
    hidden = text.new_zeros((1, position_ids.shape[0], text.shape[-1]))
    for indices, values in ((text_indices, text), (video_indices, video), (audio_indices, audio)):
        hidden = hidden.index_copy(1, indices, values.to(text.dtype))
    temb = self.time_proj(timestep)
    temb = self.time_embedder(temb.to(h3.get_parameter_dtype(self.time_embedder)))
    adaln_indices = timestep_indices * h3.MINIMAX_H3_MODALITY_NUM + token_tags
    for block in self.transformer_blocks:
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            hidden = self._gradient_checkpointing_func(block, hidden, temb, adaln_indices, rotary, packed_attention)
        else:
            hidden = block(hidden, temb, adaln_indices, rotary, packed_attention)
    hidden = self.norm_out(hidden, temb, timestep_indices).to(h3.get_parameter_dtype(self.proj_out))
    video = self.proj_out(hidden).index_select(1, video_indices)
    audio = self.audio_proj_out(hidden).index_select(1, audio_indices)
    return h3.MiniMaxH3TransformerOutput(sample=video, audio_sample=audio) if return_dict else (video, audio)


# Scope is re-entered from the checkpointed block's explicit metadata on replay.
# It is never retained between requests or adapter branches.
_linear_lengths = ContextVar("h3_packed_linear_lengths", default=None)


def _scoped_block(original):
    @wraps(original)
    def forward(hidden, temb, indices, rotary, attention_mask=None):
        lengths = attention_mask.lengths if isinstance(attention_mask, PackedAttention) else None
        token = _linear_lengths.set(lengths)
        try:
            return original(hidden, temb, indices, rotary, attention_mask)
        finally:
            _linear_lengths.reset(token)

    return forward


def _sample_local_lora_a(original):
    @wraps(original)
    def forward(x):
        lengths = _linear_lengths.get()
        if lengths is None:
            return original(x)
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] != sum(lengths):
            raise ValueError("LoRA projection does not match packed sample boundaries")
        return torch.cat([original(part) for part in x.split(lengths, dim=1)], dim=1)

    return forward


def install_packed_forward(module):
    """Install before FSDP/compile; retain every parameter and module identity."""
    if not isinstance(module, h3.MiniMaxH3Transformer3DModel):
        raise TypeError("Packed forward requires the native Diffusers H3 model")
    if hasattr(module, "_unpacked_forward"):
        return
    backend = dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB
    dispatch._check_attention_backend_requirements(backend)
    dispatch._maybe_download_kernel_for_backend(backend)
    for child in module.modules():
        if isinstance(child, h3.MiniMaxH3Attention):
            if child.processor._attention_backend != backend:
                raise ValueError("Packed H3 requires the existing FA3 varlen backend")
            processor = PackedH3AttnProcessor()
            processor._attention_backend = backend
            child.set_processor(processor)
    for block in module.transformer_blocks:
        block.forward = _scoped_block(block.forward)
    for name, child in module.named_modules():
        if ".lora_A." in name and isinstance(child, torch.nn.Linear):
            child.forward = _sample_local_lora_a(child.forward)
    module._unpacked_forward = module.forward
    module.forward = MethodType(_packed_forward, module)


def forward_samples(module, samples):
    """Pack full requests; offset row and timestep indices independently."""
    sequence_offsets = [0, *accumulate(s["position_ids"].shape[0] for s in samples)]
    time_offsets = [0, *accumulate(s["timestep"].numel() for s in samples)]
    packed = {}
    for key in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        packed[key] = torch.cat([s[key] for s in samples], dim=1)
    for key in ("timestep", "token_tags", "position_ids"):
        packed[key] = torch.cat([s[key] for s in samples], dim=0)
    for key in ("video_indices", "audio_indices", "text_indices"):
        packed[key] = torch.cat(
            [s[key] + offset for s, offset in zip(samples, sequence_offsets[:-1], strict=True)], dim=0
        )
    packed["timestep_indices"] = torch.cat(
        [s["timestep_indices"] + offset for s, offset in zip(samples, time_offsets[:-1], strict=True)]
    )
    device = packed["hidden_states"].device
    packed["packed_attention"] = PackedAttention.from_lengths([s["position_ids"].shape[0] for s in samples], device)
    packed["text_lengths"] = tuple(s["text_indices"].numel() for s in samples)
    video, audio = module(**packed, return_dict=False)
    videos = video.split([s["hidden_states"].shape[1] for s in samples], dim=1)
    audios = audio.split([s["audio_hidden_states"].shape[1] for s in samples], dim=1)
    return list(zip(videos, audios, strict=True))
