"""Self-contained VideoAlign Qwen2-VL reward inferencer (inference-only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from visual_rl.rewards.videoalign_model import (
    VideoAlignDataConfig,
    VideoAlignLoraConfig,
    VideoAlignModelConfig,
    create_reward_model_and_processor,
    load_configs_from_json,
    load_model_from_checkpoint,
)
from visual_rl.rewards.videoalign_prompts import build_prompt
from visual_rl.rewards.videoalign_vision import process_vision_info

__all__ = [
    "VideoAlignDataConfig",
    "VideoAlignLoraConfig",
    "VideoAlignModelConfig",
    "VideoVLMRewardInference",
]


class VideoVLMRewardInference:
    """Self-contained Qwen2-VL VideoReward inference wrapper."""

    def __init__(
        self,
        load_from_pretrained: str | Path,
        load_from_pretrained_step: int = -1,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        *,
        backbone_path: str | Path | None = None,
    ) -> None:
        config_path = Path(load_from_pretrained) / "model_config.json"
        data_config, model_config, peft_lora_config, inference_config = load_configs_from_json(
            config_path
        )
        model, processor = create_reward_model_and_processor(
            model_config, peft_lora_config, dtype=dtype, backbone_path=backbone_path
        )
        self.device = device
        model, _ = load_model_from_checkpoint(model, load_from_pretrained, load_from_pretrained_step)
        model.eval()
        self.model = model.to(self.device)
        self.processor = processor
        self.data_config = data_config
        self.inference_config = inference_config

    def _norm(self, reward: dict[str, float]) -> dict[str, float]:
        if self.inference_config is None:
            return reward
        for key in ("VQ", "MQ", "TA"):
            reward[key] = (
                reward[key] - self.inference_config[f"{key}_mean"]
            ) / self.inference_config[f"{key}_std"]
        return reward

    def _prepare_input(self, value: object) -> object:
        if isinstance(value, Mapping):
            return type(value)({k: self._prepare_input(v) for k, v in value.items()})
        if isinstance(value, (tuple, list)):
            return type(value)(self._prepare_input(v) for v in value)
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device)
        return value

    def prepare_batch(
        self,
        video_paths: Sequence[str],
        prompts: Sequence[str],
        fps: float | None = None,
        num_frames: int | None = None,
        max_pixels: int | None = None,
    ) -> dict[str, torch.Tensor]:
        fps = self.data_config.fps if fps is None else fps
        num_frames = self.data_config.num_frames if num_frames is None else num_frames
        max_pixels = self.data_config.max_frame_pixels if max_pixels is None else max_pixels
        video_key, video_val = ("fps", fps) if num_frames is None else ("nframes", num_frames)
        chat_data = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": f"file://{video_path}",
                            "max_pixels": max_pixels,
                            video_key: video_val,
                            "sample_type": self.data_config.sample_type,
                        },
                        {
                            "type": "text",
                            "text": build_prompt(
                                prompt,
                                self.data_config.eval_dim,
                                self.data_config.prompt_template_type,
                            ),
                        },
                    ],
                }
            ]
            for video_path, prompt in zip(video_paths, prompts)
        ]
        image_inputs, video_inputs = process_vision_info(chat_data)
        batch = self.processor(
            text=self.processor.apply_chat_template(
                chat_data, tokenize=False, add_generation_prompt=True
            ),
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            videos_kwargs={"do_rescale": True},
        )
        prepared = self._prepare_input(batch)
        if not prepared:
            raise ValueError("Empty VideoAlign batch")
        return prepared

    def reward(
        self,
        video_paths: Sequence[str],
        prompts: Sequence[str],
        fps: float | None = None,
        num_frames: int | None = None,
        max_pixels: int | None = None,
        use_norm: bool = True,
    ) -> list[dict[str, float]]:
        assert fps is None or num_frames is None, "fps and num_frames cannot both be set"
        batch = self.prepare_batch(video_paths, prompts, fps, num_frames, max_pixels)
        logits = self.model(return_dict=True, **batch)["logits"]
        results = [
            {"VQ": row[0].item(), "MQ": row[1].item(), "TA": row[2].item()} for row in logits
        ]
        for entry in results:
            if use_norm:
                self._norm(entry)
            entry["Overall"] = entry["VQ"] + entry["MQ"] + entry["TA"]
        return results
