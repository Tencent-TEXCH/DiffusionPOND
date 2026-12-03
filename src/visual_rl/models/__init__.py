"""Injected velocity adapters. Importing this package never imports Diffusers."""

from visual_rl.models.base import VelocityAdapter
from visual_rl.models.flux import (
    FluxAdapter,
    FluxConditioning,
    FluxConfig,
    pack_latents,
    unpack_latents,
)
from visual_rl.models.hunyuan import (
    HunyuanVideoAdapter,
    HunyuanVideoConditioning,
    HunyuanVideoConfig,
)
from visual_rl.models.sd3 import SD3Adapter, SD3Conditioning, SD3Config
from visual_rl.models.wan import (
    WanI2VAdapter,
    WanI2VConditioning,
    WanI2VConfig,
    first_frame_condition,
)

__all__ = [
    "VelocityAdapter",
    "SD3Adapter",
    "SD3Conditioning",
    "SD3Config",
    "FluxAdapter",
    "FluxConditioning",
    "FluxConfig",
    "pack_latents",
    "unpack_latents",
    "HunyuanVideoAdapter",
    "HunyuanVideoConditioning",
    "HunyuanVideoConfig",
    "WanI2VAdapter",
    "WanI2VConditioning",
    "WanI2VConfig",
    "first_frame_condition",
]
