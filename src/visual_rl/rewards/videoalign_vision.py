"""Self-contained Qwen2-VL video/image preprocessing for VideoAlign inference."""

from __future__ import annotations

import base64
import importlib.util
import logging
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from functools import lru_cache
from io import BytesIO

import torch
from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
VIDEO_TOTAL_PIXELS = 24576 * 28 * 28
FRAME_FACTOR = 2
FPS = 2.0
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768


def round_by_factor(number: float, factor: int) -> int:
    """Return the closest integer to number divisible by factor."""
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    """Return the smallest integer >= number divisible by factor."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    """Return the largest integer <= number divisible by factor."""
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Rescale dimensions to multiples of factor within pixel bounds while keeping aspect ratio."""
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def smart_nframes(
    ele: Mapping[str, object], total_frames: int, video_fps: int | float
) -> int:
    """Compute the number of sampled video frames divisible by FRAME_FACTOR."""
    assert not ("fps" in ele and "nframes" in ele), "Only accept either fps or nframes"
    if "nframes" in ele:
        nframes = round_by_factor(int(ele["nframes"]), FRAME_FACTOR)
    else:
        fps = float(ele.get("fps", FPS))
        min_frames = ceil_by_factor(int(ele.get("min_frames", FPS_MIN_FRAMES)), FRAME_FACTOR)
        max_frames = floor_by_factor(
            int(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames))), FRAME_FACTOR
        )
        nframes = round_by_factor(min(max(total_frames / video_fps * fps, min_frames), max_frames), FRAME_FACTOR)
    if nframes > total_frames:
        nframes = total_frames
    if not FRAME_FACTOR <= nframes <= total_frames:
        raise ValueError(f"nframes should be in [{FRAME_FACTOR}, {total_frames}], got {nframes}")
    return nframes


def _sample_indices(
    ele: Mapping[str, object], total_frames: int, video_fps: float
) -> list[int]:
    sample_type = ele["sample_type"]
    if sample_type == "uniform":
        nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
        return torch.linspace(0, total_frames - 1, nframes).round().long().tolist()
    if sample_type == "multi_pts":
        frames_each_pts, num_pts, fps = 6, 4, 8
        nframes = int(total_frames * fps // video_fps)
        frames_idx = torch.linspace(0, total_frames - 1, nframes).round().long().tolist()
        start_pt = frames_each_pts // 2
        end_pt = nframes - frames_each_pts // 2 - 1
        pts = torch.linspace(start_pt, end_pt, num_pts).round().long().tolist()
        indices: list[int] = []
        for pt in pts:
            indices.extend(frames_idx[pt - frames_each_pts // 2 : pt + frames_each_pts // 2])
        return indices
    raise ValueError(f"Unsupported sample_type: {sample_type}")


def _read_video_torchvision(ele: Mapping[str, object]) -> torch.Tensor:
    import torchvision
    from packaging import version
    from torchvision import io

    video_path = str(ele["video"])
    if version.parse(torchvision.__version__) < version.parse("0.19.0"):
        if "http://" in video_path or "https://" in video_path:
            warnings.warn(
                "torchvision < 0.19.0 does not support http/https video paths", stacklevel=2
            )
        if "file://" in video_path:
            video_path = video_path[7:]
    video, _, info = io.read_video(
        video_path,
        start_pts=float(ele.get("video_start", 0.0)),
        end_pts=ele.get("video_end", None),
        pts_unit="sec",
        output_format="TCHW",
    )
    indices = _sample_indices(ele, video.size(0), float(info["video_fps"]))
    return video[indices]


def _read_video_decord(ele: Mapping[str, object]) -> torch.Tensor:
    import decord

    video_path = str(ele["video"])
    if video_path.startswith("file://"):
        video_path = video_path[7:]
    if "video_start" in ele or "video_end" in ele:
        raise NotImplementedError("start_pts and end_pts are unsupported with decord")
    reader = decord.VideoReader(video_path)
    indices = _sample_indices(ele, len(reader), float(reader.get_avg_fps()))
    return torch.tensor(reader.get_batch(indices).asnumpy()).permute(0, 3, 1, 2)


@lru_cache(maxsize=1)
def get_video_reader_backend() -> str:
    forced = os.getenv("FORCE_QWENVL_VIDEO_READER")
    if forced is not None:
        backend = forced
    elif importlib.util.find_spec("decord") is not None:
        backend = "decord"
    else:
        backend = "torchvision"
    logger.info(f"VideoAlign vision reader backend={backend}")
    return backend


def fetch_image(ele: Mapping[str, object], size_factor: int = IMAGE_FACTOR) -> Image.Image:
    image = ele["image"] if "image" in ele else ele["image_url"]
    if isinstance(image, Image.Image):
        image_obj = image
    elif isinstance(image, str) and image.startswith("file://"):
        image_obj = Image.open(image[7:])
    elif isinstance(image, str) and image.startswith("data:image") and "base64," in image:
        _, base64_data = image.split("base64,", 1)
        image_obj = Image.open(BytesIO(base64.b64decode(base64_data)))
    elif isinstance(image, str):
        image_obj = Image.open(image)
    else:
        raise ValueError(f"Unrecognized image input: {type(image).__name__}")
    rgb = image_obj.convert("RGB")
    if "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = smart_resize(
            int(ele["resized_height"]), int(ele["resized_width"]), factor=size_factor
        )
    else:
        width, height = rgb.size
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=size_factor,
            min_pixels=int(ele.get("min_pixels", MIN_PIXELS)),
            max_pixels=int(ele.get("max_pixels", MAX_PIXELS)),
        )
    return rgb.resize((resized_width, resized_height))


def fetch_video(
    ele: Mapping[str, object], image_factor: int = IMAGE_FACTOR
) -> torch.Tensor | list[Image.Image]:
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    if isinstance(ele["video"], str):
        backend = get_video_reader_backend()
        video = (
            _read_video_decord(ele) if backend == "decord" else _read_video_torchvision(ele)
        )
        nframes, _, height, width = video.shape
        min_pixels = int(ele.get("min_pixels", VIDEO_MIN_PIXELS))
        total_pixels = int(ele.get("total_pixels", VIDEO_TOTAL_PIXELS))
        default_max = max(
            min(VIDEO_MAX_PIXELS, total_pixels / nframes * FRAME_FACTOR),
            int(min_pixels * 1.05),
        )
        max_pixels = int(ele.get("max_pixels", default_max))
        if "resized_height" in ele and "resized_width" in ele:
            resized_height, resized_width = smart_resize(
                int(ele["resized_height"]), int(ele["resized_width"]), factor=image_factor
            )
        else:
            resized_height, resized_width = smart_resize(
                height, width, factor=image_factor, min_pixels=min_pixels, max_pixels=max_pixels
            )
        return transforms.functional.resize(
            video,
            [resized_height, resized_width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ).float()
    video_frames = ele["video"]
    assert isinstance(video_frames, (list, tuple))
    process_info = {k: v for k, v in ele.items() if k not in ("type", "video")}
    images = [fetch_image({"image": item, **process_info}, size_factor=image_factor) for item in video_frames]
    nframes = ceil_by_factor(len(images), FRAME_FACTOR)
    if len(images) < nframes:
        images.extend([images[-1]] * (nframes - len(images)))
    return images


def extract_vision_info(
    conversations: Sequence[Mapping[str, object]] | Sequence[Sequence[Mapping[str, object]]],
) -> list[Mapping[str, object]]:
    nested: Sequence[Sequence[Mapping[str, object]]] = (
        [conversations] if conversations and isinstance(conversations[0], Mapping) else conversations
    )
    vision_infos: list[Mapping[str, object]] = []
    for conversation in nested:
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                for ele in content:
                    if (
                        "image" in ele
                        or "image_url" in ele
                        or "video" in ele
                        or ele.get("type") in ("image", "image_url", "video")
                    ):
                        vision_infos.append(ele)
    return vision_infos


def process_vision_info(
    conversations: Sequence[Mapping[str, object]] | Sequence[Sequence[Mapping[str, object]]],
) -> tuple[list[Image.Image] | None, list[torch.Tensor | list[Image.Image]] | None]:
    image_inputs: list[Image.Image] = []
    video_inputs: list[torch.Tensor | list[Image.Image]] = []
    for vision_info in extract_vision_info(conversations):
        if "image" in vision_info or "image_url" in vision_info:
            image_inputs.append(fetch_image(vision_info))
        elif "video" in vision_info:
            video_inputs.append(fetch_video(vision_info))
        else:
            raise ValueError("image, image_url or video is required in content")
    return (image_inputs or None), (video_inputs or None)
