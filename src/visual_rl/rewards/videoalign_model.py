"""Self-contained Qwen2-VL VideoAlign config dataclasses, model builder, and checkpoint loader."""

from __future__ import annotations

import glob
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)


@dataclass
class VideoAlignDataConfig:
    meta_data: str = ""
    data_dir: str = ""
    meta_data_test: str | None = None
    max_frame_pixels: int = 240 * 320
    num_frames: float | None = None
    fps: float = 2.0
    p_shuffle_frames: float = 0.0
    p_color_jitter: float = 0.0
    eval_dim: str | list[str] = "VQ"
    prompt_template_type: str = "none"
    add_noise: bool = False
    sample_type: str = "uniform"
    use_tied_data: bool = True


@dataclass
class VideoAlignLoraConfig:
    lora_enable: bool = False
    vision_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str | list[str] | None = None
    lora_namespan_exclude: str | list[str] | None = None
    lora_modules_to_save: list[str] | None = None
    lora_task_type: str = "CAUSAL_LM"
    use_rslora: bool = False
    num_lora_modules: int = -1

    def __post_init__(self) -> None:
        if isinstance(self.lora_target_modules, list) and len(self.lora_target_modules) == 1:
            self.lora_target_modules = self.lora_target_modules[0]
        if isinstance(self.lora_namespan_exclude, list) and len(self.lora_namespan_exclude) == 1:
            self.lora_namespan_exclude = self.lora_namespan_exclude[0]


@dataclass
class VideoAlignModelConfig:
    model_name_or_path: str | None = None
    model_revision: str = "main"
    output_dim: int = 1
    use_special_tokens: bool = False
    freeze_vision_tower: bool = False
    freeze_llm: bool = False
    tune_merger: bool = False
    torch_dtype: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str | None = None
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    use_bnb_nested_quant: bool = False
    reward_token: str = "last"
    loss_type: str = "regular"


def load_configs_from_json(
    config_path: str | Path,
) -> tuple[
    VideoAlignDataConfig,
    VideoAlignModelConfig,
    VideoAlignLoraConfig,
    dict[str, float] | None,
]:
    with Path(config_path).open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    data_raw = dict(raw["data_config"])
    data_raw.pop("meta_data", None)
    data_raw.pop("data_dir", None)
    return (
        VideoAlignDataConfig(**data_raw),
        VideoAlignModelConfig(**raw["model_config"]),
        VideoAlignLoraConfig(**raw["peft_lora_config"]),
        raw.get("inference_config"),
    )


def _find_target_linear_names(
    model: nn.Module,
    *,
    num_lora_modules: int = -1,
    lora_namespan_exclude: str | Sequence[str] | None = None,
) -> list[str]:
    exclude = (
        [lora_namespan_exclude]
        if isinstance(lora_namespan_exclude, str)
        else list(lora_namespan_exclude or ())
    )
    names = [
        name
        for name, module in model.named_modules()
        if not any(keyword in name for keyword in exclude)
        and isinstance(module, (nn.Linear, nn.Embedding))
    ]
    return names[-num_lora_modules:] if num_lora_modules > 0 else names


def _insert_adapter_name_into_state_dict(
    state_dict: Mapping[str, torch.Tensor], adapter_name: str, parameter_prefix: str
) -> dict[str, torch.Tensor]:
    remapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if parameter_prefix in key:
            suffix = key.split(parameter_prefix)[1]
            if "." in suffix:
                tail = ".".join(suffix.split(".")[1:])
                key = key.replace(tail, f"{adapter_name}.{tail}")
            else:
                key = f"{key}.{adapter_name}"
        remapped[key] = value
    return remapped


def load_model_from_checkpoint(
    model: nn.Module, checkpoint_dir: str | Path, checkpoint_step: int | None
) -> tuple[nn.Module, str]:
    import safetensors.torch

    checkpoint_paths = glob.glob(os.path.join(str(checkpoint_dir), "checkpoint-*"))
    checkpoint_paths.sort(key=lambda path: int(path.split("-")[-1]), reverse=True)
    if not checkpoint_paths:
        raise FileNotFoundError(f"No checkpoint-* directory found under {checkpoint_dir}")
    if checkpoint_step is None or checkpoint_step == -1:
        checkpoint_path = checkpoint_paths[0]
    else:
        candidate = os.path.join(str(checkpoint_dir), f"checkpoint-{checkpoint_step}")
        checkpoint_path = candidate if candidate in checkpoint_paths else checkpoint_paths[0]
    resolved_step = checkpoint_path.split("checkpoint-")[-1].split("/")[0]
    full_ckpt = os.path.join(checkpoint_path, "model.pth")
    if os.path.exists(full_ckpt):
        model.load_state_dict(torch.load(full_ckpt, map_location="cpu"))
    else:
        lora_state = _insert_adapter_name_into_state_dict(
            safetensors.torch.load_file(os.path.join(checkpoint_path, "adapter_model.safetensors")),
            adapter_name="default",
            parameter_prefix="lora_",
        )
        non_lora_state = torch.load(
            os.path.join(checkpoint_path, "non_lora_state_dict.pth"), map_location="cpu"
        )
        merged = model.state_dict()
        merged.update(non_lora_state)
        merged.update(lora_state)
        model.load_state_dict(merged)
    logger.info(f"Loaded VideoAlign checkpoint step={resolved_step} from {checkpoint_path}")
    return model, resolved_step


def create_reward_model_and_processor(
    model_config: VideoAlignModelConfig,
    peft_lora_config: VideoAlignLoraConfig,
    *,
    dtype: torch.dtype,
    backbone_path: str | Path | None = None,
) -> tuple[nn.Module, object]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    class Qwen2VLRewardModelBT(Qwen2VLForConditionalGeneration):
        def __init__(
            self,
            config: object,
            output_dim: int = 4,
            reward_token: str = "last",
            special_token_ids: list[int] | None = None,
        ) -> None:
            super().__init__(config)
            self.output_dim = output_dim
            self.rm_head = nn.Linear(config.hidden_size, output_dim, bias=False)
            self.special_token_ids = special_token_ids
            self.reward_token = "special" if special_token_ids is not None else reward_token

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: list[torch.FloatTensor] | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            labels: torch.LongTensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.FloatTensor | None = None,
            image_grid_thw: torch.LongTensor | None = None,
            video_grid_thw: torch.LongTensor | None = None,
            rope_deltas: torch.LongTensor | None = None,
        ) -> dict[str, torch.Tensor]:
            # labels and rope_deltas are kept to match Qwen2VLForConditionalGeneration.forward.
            output_attentions = (
                output_attentions if output_attentions is not None else self.config.output_attentions
            )
            output_hidden_states = (
                output_hidden_states
                if output_hidden_states is not None
                else self.config.output_hidden_states
            )
            return_dict = return_dict if return_dict is not None else self.config.use_return_dict
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.model.embed_tokens(input_ids)
                if pixel_values is not None:
                    image_embeds = self.visual(
                        pixel_values.type(self.visual.get_dtype()), grid_thw=image_grid_thw
                    ).to(inputs_embeds.device, inputs_embeds.dtype)
                    image_mask = (
                        (input_ids == self.config.image_token_id)
                        .unsqueeze(-1)
                        .expand_as(inputs_embeds)
                    )
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
                if pixel_values_videos is not None:
                    video_embeds = self.visual(
                        pixel_values_videos.type(self.visual.get_dtype()), grid_thw=video_grid_thw
                    ).to(inputs_embeds.device, inputs_embeds.dtype)
                    video_mask = (
                        (input_ids == self.config.video_token_id)
                        .unsqueeze(-1)
                        .expand_as(inputs_embeds)
                    )
                    inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(inputs_embeds.device)
            outputs = self.model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            logits = self.rm_head(outputs[0])
            batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
            if self.config.pad_token_id is None and batch_size != 1:
                raise ValueError("Cannot handle batch sizes > 1 without pad_token_id")
            if self.config.pad_token_id is not None and input_ids is not None:
                sequence_lengths = (
                    (torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1)
                    % input_ids.shape[-1]
                ).to(logits.device)
            else:
                sequence_lengths = -1
            if self.reward_token == "last":
                pooled = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]
            elif self.reward_token == "mean":
                valid = torch.clamp(sequence_lengths, min=0, max=logits.size(1) - 1)
                pooled = torch.stack([logits[i, : valid[i]].mean(dim=0) for i in range(batch_size)])
            elif self.reward_token == "special":
                assert input_ids is not None and self.special_token_ids is not None
                mask = torch.zeros_like(input_ids, dtype=torch.bool)
                for token_id in self.special_token_ids:
                    mask = mask | (input_ids == token_id)
                pooled = logits[mask, ...].view(batch_size, 3, -1)
                if self.output_dim == 3:
                    pooled = pooled.diagonal(dim1=1, dim2=2)
                pooled = pooled.view(batch_size, -1)
            else:
                raise ValueError(f"Invalid reward_token: {self.reward_token}")
            return {"logits": pooled}

    resolved_backbone = (
        str(backbone_path) if backbone_path is not None else model_config.model_name_or_path
    )
    assert resolved_backbone is not None
    torch_dtype = (
        model_config.torch_dtype
        if model_config.torch_dtype in ("auto", None)
        else getattr(torch, model_config.torch_dtype)
    )
    processor = AutoProcessor.from_pretrained(resolved_backbone, padding_side="right")
    special_token_ids: list[int] | None = None
    if model_config.use_special_tokens:
        special_tokens = ["<|VQ_reward|>", "<|MQ_reward|>", "<|TA_reward|>"]
        processor.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        special_token_ids = processor.tokenizer.convert_tokens_to_ids(special_tokens)
    model: nn.Module = Qwen2VLRewardModelBT.from_pretrained(
        resolved_backbone,
        output_dim=model_config.output_dim,
        reward_token=model_config.reward_token,
        special_token_ids=special_token_ids,
        torch_dtype=torch_dtype,
        attn_implementation="flash_attention_2",
        revision=model_config.model_revision,
        use_cache=False,
    )
    if model_config.use_special_tokens:
        model.resize_token_embeddings(len(processor.tokenizer))
    if dtype in (torch.bfloat16, torch.float16):
        model.to(dtype)
    if peft_lora_config.lora_enable:
        target_modules = _find_target_linear_names(
            model,
            num_lora_modules=peft_lora_config.num_lora_modules,
            lora_namespan_exclude=peft_lora_config.lora_namespan_exclude,
        )
        peft_config = LoraConfig(
            target_modules=target_modules,
            r=peft_lora_config.lora_r,
            lora_alpha=peft_lora_config.lora_alpha,
            lora_dropout=peft_lora_config.lora_dropout,
            task_type=peft_lora_config.lora_task_type,
            use_rslora=peft_lora_config.use_rslora,
            bias="none",
            modules_to_save=peft_lora_config.lora_modules_to_save,
        )
        model = get_peft_model(model, peft_config)
    model.config.tokenizer_padding_side = processor.tokenizer.padding_side
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    return model, processor
