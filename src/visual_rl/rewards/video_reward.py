"""VideoReward MP4 reporting and differentiable continuous-RGB ReFL scoring backed by an injected VideoAlign inferencer."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from visual_rl.rewards.inputs import ContinuousRGBInput
from visual_rl.rewards.scalar import FixedNormalization, ScoreResult, finite_number, weighted_score
from visual_rl.rewards.videoalign_vision import smart_nframes

COMPONENTS = ("VQ", "MQ", "TA")


class PromptBuilder(Protocol):
    def __call__(
        self, prompt: str, eval_dim: str | Sequence[str], prompt_template_type: str
    ) -> str: ...


class VideoAlignInferencer(Protocol):
    """Inference wrapper exposing the Qwen2-VL model, processor, and reward method."""

    model: nn.Module
    processor: object
    data_config: object
    inference_config: Mapping[str, float]
    device: str

    def reward(
        self,
        video_paths: Sequence[str],
        prompts: Sequence[str],
        *,
        fps: float | None = None,
        max_pixels: int | None = None,
        use_norm: bool = True,
    ) -> list[Mapping[str, float]]: ...


def uniform_indices(frames: int, video_fps: float, reward_fps: float) -> torch.Tensor:
    if type(frames) is not int or frames < 4:
        raise ValueError("VideoReward requires at least four frames")
    if min(finite_number(video_fps, "video_fps"), finite_number(reward_fps, "reward_fps")) <= 0:
        raise ValueError("FPS must be positive")
    maximum = math.floor(min(768, frames) / 2) * 2
    count = min(max(frames / video_fps * reward_fps, 4), maximum)
    count = min(round(count / 2) * 2, frames)
    return torch.linspace(0, frames - 1, count).round().long()


def resized_shape(
    height: int,
    width: int,
    *,
    min_pixels: int = 100352,
    max_pixels: int = 200704,
    factor: int = 28,
) -> tuple[int, int]:
    if min(height, width) < factor or max(height, width) / min(height, width) > 200:
        raise ValueError("unsupported VideoReward spatial geometry")
    if not 0 < min_pixels <= max_pixels:
        raise ValueError("invalid VideoReward pixel bounds")
    h, w = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / scale / factor) * factor, math.floor(width / scale / factor) * factor
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
    return h, w


def pack_video(frames: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Qwen2-VL's spatial-merge-major patch layout, preserving input gradients."""
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError("video patches require TCHW RGB")
    t, c, h, w = frames.shape
    if t % 2 or h % 28 or w % 28:
        raise ValueError("video geometry must divide the native Qwen2-VL patches")
    grid = (t // 2, h // 14, w // 14)
    value = frames.reshape(t // 2, 2, c, h // 28, 2, 14, w // 28, 2, 14)
    value = value.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return value.reshape(math.prod(grid), c * 2 * 14**2), grid


def verify_video_fps(
    path: str | Path, expected: float, *, ffprobe: str = "ffprobe", timeout: float = 20
) -> str:
    """Check stream metadata before reward sampling; this is not a full decode."""
    path = Path(path).resolve(strict=True)
    result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=avg_frame_rate", "-of", "json", str(path)],
                            capture_output=True, timeout=timeout, check=True)
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if len(streams) != 1:
        raise ValueError("reporting MP4 has no unique selected video stream")
    actual = float(Fraction(streams[0]["avg_frame_rate"]))
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"reporting MP4 FPS {actual} differs from configured {expected}")
    return str(path)


class VideoReward(nn.Module):
    """Frozen VideoReward module providing rowwise MP4 reporting and differentiable continuous-RGB scoring; callers own placement."""

    def __init__(
        self,
        inferencer: VideoAlignInferencer,
        build_prompt: PromptBuilder,
        *,
        weights: Mapping[str, float],
        normalization_source: str,
        space: str = "fixed_normalized",
        video_fps: float = 8.0,
        reward_fps: float = 4.0,
        ffprobe: str = "ffprobe",
        mq_grayscale: bool = False,
        source_fps: float | None = None,
    ) -> None:
        super().__init__()
        if type(mq_grayscale) is not bool:
            raise ValueError("mq_grayscale must be boolean")
        self.source_fps = video_fps if source_fps is None else finite_number(source_fps, "source_fps")
        if self.source_fps <= 0:
            raise ValueError("source_fps must be positive")
        self.mq_grayscale = mq_grayscale
        self.inferencer, self.build_prompt = inferencer, build_prompt
        self.model = inferencer.model.requires_grad_(False).eval()
        for parameter in self.model.parameters():
            parameter.grad = None
        self.processor, self.data = inferencer.processor, inferencer.data_config
        self.video_fps, self.reward_fps, self.ffprobe = video_fps, reward_fps, ffprobe
        uniform_indices(53, video_fps, reward_fps)
        if self.data.sample_type != "uniform" or self.data.num_frames is not None:
            raise ValueError("VideoReward requires FPS-driven uniform sampling, num_frames=None")
        if self.data.max_frame_pixels != 200704:
            raise ValueError("VideoReward requires max_frame_pixels=200704")
        self.weights, self.space = dict(weights), space
        if set(weights) != set(COMPONENTS):
            raise ValueError("VideoReward weights must explicitly name VQ, MQ and TA")
        config = inferencer.inference_config
        self.normalization = {
            key: FixedNormalization(config[f"{key}_mean"], config[f"{key}_std"], normalization_source)
            for key in COMPONENTS
        }
        weighted_score(dict.fromkeys(COMPONENTS, 0.), self.weights,
                       space=space, normalization=self.normalization)
        ip = self.processor.image_processor
        if (ip.patch_size, ip.temporal_patch_size, ip.merge_size) != (14, 2, 2):
            raise ValueError("unsupported Qwen2-VL patch geometry")
        if not ip.do_rescale or not ip.do_normalize or not math.isclose(ip.rescale_factor, 1 / 255., abs_tol=1e-10):
            raise ValueError("unsupported VideoReward RGB preprocessing")
        if len(ip.image_mean) != 3 or len(ip.image_std) != 3 or any(
            not math.isfinite(x) for x in (*ip.image_mean, *ip.image_std)
        ) or min(ip.image_std) <= 0:
            raise ValueError("invalid VideoReward RGB statistics")
        self.video_token = getattr(self.processor, "video_token", "<|video_pad|>")
        self.video_token_id = self.processor.tokenizer.convert_tokens_to_ids(self.video_token)
        if self.video_token_id != self.model.config.video_token_id:
            raise ValueError("VideoReward tokenizer/model token identity differs")

    def train(self, mode: bool = True) -> VideoReward:
        super().train(mode)
        self.model.eval()
        return self

    def _scores(self, raw: Mapping[str, torch.Tensor]) -> ScoreResult:
        return weighted_score(raw, self.weights, space=self.space, normalization=self.normalization)

    @torch.no_grad()
    def score_paths(self, paths: Sequence[str | Path], prompts: Sequence[str]) -> ScoreResult:
        if not paths or len(paths) != len(prompts) or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("MP4 scoring requires matching nonempty paths/prompts")
        records = []
        self.inferencer.device = str(next(self.model.parameters()).device)
        for path, prompt in zip(paths, prompts):
            path = verify_video_fps(path, self.video_fps, ffprobe=self.ffprobe)
            # Native reader uses file FPS; adjust its target rate to honor the source override.
            result = self.inferencer.reward([path], [prompt], fps=self.reward_fps * self.video_fps / self.source_fps,
                                            max_pixels=200704, use_norm=False)
            if len(result) != 1:
                raise ValueError("VideoReward returned the wrong number of rows")
            record = dict(result[0])
            if self.mq_grayscale:
                record["MQ"] = self._grayscale_mq(path, prompt)
            records.append(record)
        return self._scores({key: torch.tensor([finite_number(r[key], key) for r in records],
                                               dtype=torch.float32) for key in COMPONENTS})

    def _grayscale_mq(self, path: str, prompt: str) -> float:
        # Match rCM: uint8 grayscale BEFORE uint8 bicubic resize; no re-encoding.
        from torchvision.io import read_video
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import resize

        frames, _, _ = read_video(path, pts_unit="sec", output_format="THWC")
        count = smart_nframes({"fps": self.reward_fps}, len(frames), self.source_fps)
        frames = frames[torch.linspace(0, len(frames) - 1, count).round().long()]
        gray = np.dot(frames.numpy(), [0.299, 0.587, 0.114]).astype(np.uint8)
        video = torch.from_numpy(np.repeat(gray[..., None], 3, axis=-1)).permute(0, 3, 1, 2)
        video = resize(video, list(resized_shape(*video.shape[-2:])),
                       interpolation=InterpolationMode.BICUBIC, antialias=True).float()
        chat = [[{"role": "user", "content": [
            {"type": "video", "video": f"file://{path}"},
            {"type": "text", "text": self.build_prompt(
                prompt, self.data.eval_dim, self.data.prompt_template_type)},
        ]}]]
        batch = self.processor(
            text=self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True),
            images=None, videos=[video], padding=True, return_tensors="pt",
            videos_kwargs={"do_rescale": True},
        ).to(next(self.model.parameters()).device)
        return self.model(**batch)["logits"][0, 1].float().item()

    def _continuous_batch(self, pixels: torch.Tensor, prompt: str) -> dict[str, torch.Tensor]:
        ip = self.processor.image_processor
        target = resized_shape(*pixels.shape[-2:])
        pixels = F.interpolate(pixels.float(), size=target, mode="bicubic", align_corners=False, antialias=True)
        if ip.do_resize:
            target2 = resized_shape(*target, min_pixels=ip.min_pixels, max_pixels=ip.max_pixels)
            if target2 != target:
                pixels = F.interpolate(pixels, size=target2, mode="bicubic", align_corners=False, antialias=True)
        mean, std = (pixels.new_tensor(value).reshape(1, 3, 1, 1) for value in (ip.image_mean, ip.image_std))
        patches, grid = pack_video((pixels - mean) / std)
        chat = [{"role": "user", "content": [
            {"type": "video", "video": "file://continuous-rgb"},
            {"type": "text", "text": self.build_prompt(prompt, self.data.eval_dim, self.data.prompt_template_type)},
        ]}]
        text = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        if text.count(self.video_token) != 1:
            raise ValueError("VideoReward chat requires one video placeholder")
        count = math.prod(grid) // 4
        text = text.replace(self.video_token, self.video_token * count)
        tokens = self.processor.tokenizer([text], padding=True, return_tensors="pt")
        batch = {key: tokens[key].to(pixels.device) for key in ("input_ids", "attention_mask")}
        if int((batch["input_ids"] == self.video_token_id).sum()) != count:
            raise ValueError("VideoReward tokenization truncated or changed video tokens")
        batch.update(pixel_values_videos=patches, video_grid_thw=torch.tensor([grid], device=pixels.device))
        return batch

    def forward(self, inputs: ContinuousRGBInput) -> ScoreResult:
        inputs.validate()
        if inputs.fps != self.video_fps:
            raise ValueError("continuous video FPS differs from the reporting protocol")
        indices = uniform_indices(inputs.frames.shape[1], self.source_fps, self.reward_fps).to(inputs.frames.device)
        pixels = inputs.frames.index_select(1, indices).float()
        if inputs.value_range == "minus_one_one":
            pixels = (pixels + 1) * .5
        logits = []
        for frames, prompt in zip(pixels, inputs.prompts):
            output = self.model(**self._continuous_batch(frames, prompt), return_dict=True, use_cache=False)["logits"]
            if output.shape != (1, 3) or not output.requires_grad:
                raise ValueError("VideoReward must return differentiable [1,3] logits")
            if self.mq_grayscale:
                # Continuous counterpart of rCM's pre-resize luminance: no uint8
                # quantization/MP4 codec or straight-through gradient estimator.
                gray = (frames * frames.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
                gray_output = self.model(**self._continuous_batch(gray.expand_as(frames), prompt),
                                         return_dict=True, use_cache=False)["logits"]
                if gray_output.shape != (1, 3) or not gray_output.requires_grad:
                    raise ValueError("VideoReward must return differentiable [1,3] grayscale logits")
                output = torch.stack((output[:, 0], gray_output[:, 1], output[:, 2]), dim=1)
            logits.append(output.float())
        raw = torch.cat(logits)
        return self._scores({key: raw[:, i] for i, key in enumerate(COMPONENTS)})
