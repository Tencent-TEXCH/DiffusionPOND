"""Optional frozen FLUX text encoder delegating CLIP pooled outputs and T5 tokens to public Diffusers without caching."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from visual_rl.models.flux import FluxConditioning
from visual_rl.models.sd3_text import TextEncodingPipeline, _placement, _prompts


class FluxTextEncoder:
    """Freeze and place an injected FLUX pipeline's CLIP and T5 text encoders without offload hooks, CFG, or caching."""

    def __init__(
        self, pipeline: TextEncodingPipeline, *, device: str | torch.device, torch_dtype: torch.dtype
    ) -> None:
        self.device = _placement(device, torch_dtype)
        self.torch_dtype = torch_dtype
        if not callable(getattr(pipeline, "encode_prompt", None)):
            raise ValueError("pipeline must provide encode_prompt")
        encoders: list[nn.Module] = []
        for suffix in ("", "_2"):
            encoder = getattr(pipeline, "text_encoder" + suffix, None)
            tokenizer = getattr(pipeline, "tokenizer" + suffix, None)
            if not isinstance(encoder, nn.Module) or not callable(tokenizer):
                raise ValueError("both CLIP/T5 encoders and tokenizers are required")
            encoders.append(encoder)
        self.pipeline = pipeline
        self._encoders = tuple(encoders)
        for encoder in self._encoders:
            encoder.to(device=self.device, dtype=self.torch_dtype)
        self._freeze()

    def _freeze(self) -> None:
        for encoder in self._encoders:
            encoder.requires_grad_(False).eval()
            for parameter in encoder.parameters():
                parameter.grad = None

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | os.PathLike[str],
        *,
        revision: str,
        device: str | torch.device,
        torch_dtype: torch.dtype,
        local_files_only: bool = True,
    ) -> FluxTextEncoder:
        """Load FLUX text encoders and tokenizers only at an explicit revision, offline by default (never loading transformer or VAE)."""
        if not isinstance(model_id_or_path, (str, os.PathLike)):
            raise ValueError("model_id_or_path must be a nonempty string or path")
        model_id_or_path = os.fspath(model_id_or_path)
        if not isinstance(model_id_or_path, str) or not model_id_or_path.strip():
            raise ValueError("model_id_or_path must be a nonempty string or path")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("revision must be explicit and nonempty")
        if not isinstance(local_files_only, bool):
            raise ValueError("local_files_only must be a bool")
        device = _placement(device, torch_dtype)

        from diffusers import FluxPipeline

        pipeline = FluxPipeline.from_pretrained(
            model_id_or_path, revision=revision, local_files_only=local_files_only,
            torch_dtype=torch_dtype, transformer=None, vae=None,
        )
        return cls(pipeline, device=device, torch_dtype=torch_dtype)

    def encode(
        self,
        prompt: str | Sequence[str],
        *,
        max_sequence_length: int,
        num_images_per_prompt: int = 1,
    ) -> FluxConditioning:
        """Encode prompts into prompt-major detached FluxConditioning tensors usable by a trainable transformer even under outer autocast."""
        prompts = _prompts(prompt, "prompt")
        if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= 512:
            raise ValueError("max_sequence_length must be an integer in [1, 512]")
        if type(num_images_per_prompt) is not int or num_images_per_prompt < 1:
            raise ValueError("num_images_per_prompt must be a positive integer")

        self._freeze()
        # Disable outer inference/autocast for both encoding and fresh storage.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast(
                device_type=self.device.type, enabled=False):
            tokens, pooled, raw_text_ids = self.pipeline.encode_prompt(
                prompt=prompts, prompt_2=None, device=self.device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
            )
            batch = len(prompts) * num_images_per_prompt

            def checked(
                value: object, prefix: tuple[int, ...], ndim: int, name: str
            ) -> Tensor:
                if (not isinstance(value, Tensor) or value.ndim != ndim
                        or tuple(value.shape[:len(prefix)]) != prefix
                        or any(size == 0 for size in value.shape)
                        or not value.is_floating_point()
                        or value.layout != torch.strided or value.device.type == "meta"):
                    raise ValueError(f"{name} has invalid shape, floating dtype, or storage")
                return value.detach().to(device=self.device, dtype=self.torch_dtype).clone()

            tokens = checked(tokens, (batch, max_sequence_length), 3, "prompt_embeds")
            pooled = checked(pooled, (batch,), 2, "pooled_prompt_embeds")
            text_ids = checked(raw_text_ids, (max_sequence_length, 3), 2, "text_ids")
            if torch.count_nonzero(raw_text_ids).item() != 0:
                raise ValueError("text_ids must be all zeros")
        return FluxConditioning(
            prompt_embeds=tokens, pooled_prompt_embeds=pooled, text_ids=text_ids,
        )
