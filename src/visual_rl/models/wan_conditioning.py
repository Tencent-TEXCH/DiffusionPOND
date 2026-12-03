"""Native Wan2.1 seeding, manual staging, reference images, and CPU conditioning."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Protocol

import diffusers
import numpy as np
import torch
from diffusers.hooks import HookRegistry
from PIL import Image

from visual_rl.models.wan import WanI2VConditioning, WanI2VConfig

NATIVE_DIFFUSERS_VERSION = "0.33.1"
CONDITIONING_DIFFUSERS_VERSIONS = ("0.33.1", "0.40.0")


class PipelineWithComponents(Protocol):
    components: Mapping[str, object]


StagedTarget = torch.nn.Module | PipelineWithComponents


class WanPipelineLike(Protocol):
    text_encoder: torch.nn.Module
    vae: torch.nn.Module
    vae_scale_factor_temporal: int
    vae_scale_factor_spatial: int

    def encode_prompt(self, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor | None]: ...


class FluxReferencePipeline(PipelineWithComponents, Protocol):
    def __call__(self, prompt: str, **kwargs: object) -> object: ...


def reference_mode(options: Mapping[str, object]) -> str:
    mode = options.get("reference_mode", "online_flux")
    if mode not in ("online_flux", "fixed_images"):
        raise ValueError("Wan reference_mode must be online_flux or fixed_images")
    return str(mode)


def load_fixed_reference(path: str | Path | None, expected_sha256: object) -> Image.Image:
    """Decode the checked file itself, without generation or a JPEG re-encode."""
    if (
        path is None or not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256)
    ):
        raise ValueError("Wan fixed training requires an image and image_sha256")
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"reference image hash differs: {path}")
        stream.seek(0)
        with Image.open(stream) as source:
            return source.convert("RGB")


def _seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    return seed


def scoped_seed(seed: int, rank: int, attempt: int, stream: str) -> int:
    """Canonical SHA256('{seed}:{rank}:{attempt}:{stream}') LE64, mod 2**63-1."""
    _seed(seed)
    if any(type(v) is not int or v < 0 for v in (rank, attempt)):
        raise ValueError("rank and attempt must be nonnegative integers")
    if not isinstance(stream, str) or not stream:
        raise ValueError("stream must be a nonempty string")
    digest = hashlib.sha256(f"{seed}:{rank}:{attempt}:{stream}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def _device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type not in ("cpu", "cuda"):
        raise ValueError("native Wan staging supports CPU or CUDA only")
    return resolved


@contextmanager
def isolated_rng(seed: int, device: str | torch.device) -> Iterator[None]:
    """Restore Python, NumPy, CPU, and selected CUDA RNG states, including on failure."""
    _seed(seed)
    resolved = _device(device)
    devices: list[int] = []
    if resolved.type == "cuda":
        devices = [resolved.index if resolved.index is not None else torch.cuda.current_device()]
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def require_native_version(version: str = NATIVE_DIFFUSERS_VERSION) -> None:
    if version != NATIVE_DIFFUSERS_VERSION or diffusers.__version__ != version:
        raise RuntimeError(
            f"Wan assets require diffusers=={NATIVE_DIFFUSERS_VERSION}; "
            f"requested {version}, installed {diffusers.__version__}. "
            "Converted native weights must use the pinned runtime, not a silent ABI upgrade."
        )


def _conditioning_version() -> None:
    if diffusers.__version__ not in CONDITIONING_DIFFUSERS_VERSIONS:
        raise RuntimeError(f"unsupported Wan conditioning ABI: diffusers {diffusers.__version__}")


def _has_active_diffusers_hooks(module: torch.nn.Module) -> bool:
    if not hasattr(module, "_diffusers_hook"):
        return False
    registry = module._diffusers_hook
    # Pipeline cleanup initializes a registry even when caching/offload was
    # never enabled. Its empty bookkeeping does not affect module placement.
    # Keep rejecting real registered hooks and unrecognized hook objects.
    return not isinstance(registry, HookRegistry) or bool(registry.hooks)


def _modules(component: StagedTarget) -> list[torch.nn.Module]:
    if isinstance(component, torch.nn.Module):
        modules = [component]
    else:
        modules = list(
            dict.fromkeys(
                m for m in component.components.values() if isinstance(m, torch.nn.Module)
            )
        )
    if not modules:
        raise ValueError("staging requires torch modules or a native pipeline")
    if getattr(component, "hf_device_map", None) or any(
        getattr(m, "hf_device_map", None)
        or hasattr(child, "_hf_hook")
        or _has_active_diffusers_hooks(child)
        for m in modules
        for child in m.modules()
    ):
        raise ValueError("remove device maps/automatic offload hooks before manual staging")
    return modules


def _freeze(module: torch.nn.Module) -> None:
    module.requires_grad_(False).eval()
    for parameter in module.parameters():
        parameter.grad = None


def _offload(modules: Sequence[torch.nn.Module]) -> None:
    error: Exception | None = None
    for module in modules:
        try:
            module.to("cpu")
        except Exception as exc:
            error = error or exc
    if error is not None:
        raise RuntimeError("frozen CPU offload failed; residency is not guaranteed") from error


@contextmanager
def staged(component: StagedTarget, device: str | torch.device) -> Iterator[StagedTarget]:
    """Permanently freeze/eval and stage weights, offloading all modules to CPU on exit."""
    resolved = _device(device)
    modules = _modules(component)
    try:
        for module in modules:
            _freeze(module)
        for module in modules:
            module.to(resolved)
        with torch.no_grad(), torch.autocast(device_type=resolved.type, enabled=False):
            yield component
    finally:
        _offload(modules)


def _wan_config(pipe: WanPipelineLike) -> WanI2VConfig:
    config = getattr(pipe, "config", None)
    if (
        getattr(config, "expand_timesteps", False)
        or getattr(config, "boundary_ratio", None) is not None
        or getattr(pipe, "transformer_2", None) is not None
    ):
        raise ValueError("only single-transformer Wan2.1 first-frame conditioning is supported")
    vae = pipe.vae
    if getattr(vae.config, "patch_size", None) is not None or getattr(vae, "use_tiling", False):
        raise ValueError("only unpatched, untiled Wan2.1 VAE conditioning is supported")
    for name, dtype in (
        ("text_encoder", torch.bfloat16),
        ("image_encoder", torch.float32),
        ("vae", torch.float32),
    ):
        module = getattr(pipe, name, None)
        if not isinstance(module, torch.nn.Module):
            raise ValueError(f"Wan requires a native {name}")
        _modules(module)
        if any(p.is_floating_point() and p.dtype != dtype for p in module.parameters()):
            raise ValueError(f"Wan {name} weights must be {dtype}")
    if getattr(pipe, "hf_device_map", None):
        raise ValueError("manual Wan staging does not support device maps")
    temporal, spatial = pipe.vae_scale_factor_temporal, pipe.vae_scale_factor_spatial
    if any(type(v) is not int or v < 1 for v in (temporal, spatial)):
        raise ValueError("invalid Wan VAE compression")
    return WanI2VConfig(
        tuple(vae.config.latents_mean),
        tuple(vae.config.latents_std),
        temporal_compression=temporal,
        cfg_scale=None,
    )


def latent_shape(
    pipe: WanPipelineLike, *, height: int, width: int, frames: int
) -> tuple[int, int, int, int]:
    """Return unbatched CTHW; reject geometry the native pipeline would round."""
    config = _wan_config(pipe)
    spatial, temporal = pipe.vae_scale_factor_spatial, config.temporal_compression
    if (
        any(type(v) is not int or v < 1 for v in (height, width, frames))
        or height % spatial or width % spatial or (frames - 1) % temporal
    ):
        raise ValueError("video dimensions must align with Wan VAE compression")
    if pipe.vae.config.z_dim != config.latent_channels:
        raise ValueError("Wan VAE normalization channel count differs")
    shape = (
        config.latent_channels, (frames - 1) // temporal + 1, height // spatial, width // spatial
    )
    transformer = getattr(pipe, "transformer", None)
    # Components-only pipelines have no policy. Wan2.1 uses (1, 2, 2) patches.
    patch = (1, 2, 2) if transformer is None else tuple(transformer.config.patch_size)
    if (
        len(patch) != 3 or any(type(p) is not int or p < 1 for p in patch)
        or any(n % p for n, p in zip(shape[1:], patch))
    ):
        raise ValueError("latent dimensions must align with Wan transformer patches")
    if transformer is not None:
        tc = transformer.config
        if tc.in_channels != 2 * config.latent_channels + temporal or tc.out_channels != config.latent_channels or tc.image_dim is None:
            raise ValueError("requires a CLIP-conditioned Wan2.1 I2V transformer")
    return shape


def _prompt_geometry(prompt: str, height: int, width: int) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("one nonempty prompt string is required")
    if any(type(v) is not int or v < 1 for v in (height, width)):
        raise ValueError("height and width must be positive integers")


def _cpu_tensor(value: object, name: str, ndim: int, dtype: torch.dtype) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != ndim
        or value.shape[0] != 1
        or not value.is_floating_point()
        or any(n == 0 for n in value.shape)
    ):
        raise ValueError(f"native {name} must be a nonempty floating single-sample tensor")
    tensor = value.detach().to(device="cpu", dtype=dtype)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"native {name} contains nonfinite values")
    return tensor


@torch.no_grad()
def condition_image(
    pipe: WanPipelineLike,
    prompt: str,
    image: Image.Image,
    *,
    height: int,
    width: int,
    frames: int,
    device: str | torch.device,
    seed: int,
    cfg: bool = False,
) -> WanI2VConditioning:
    """Return existing WanI2VConditioning on CPU, with no policy/noise RNG use."""
    _conditioning_version()
    _prompt_geometry(prompt, height, width)
    if type(cfg) is not bool:
        raise ValueError("cfg must be boolean")
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("image must be one decoded RGB PIL image")
    shape = latent_shape(pipe, height=height, width=width, frames=frames)
    resolved = _device(device)
    modules = [pipe.text_encoder, pipe.image_encoder, pipe.vae]
    with isolated_rng(seed, resolved):
        for module in modules:
            _freeze(module)
        _offload(modules)
        with staged(pipe.text_encoder, resolved):
            positive, negative = pipe.encode_prompt(
                prompt=prompt, negative_prompt="", do_classifier_free_guidance=cfg,
                num_videos_per_prompt=1, max_sequence_length=512,
                device=resolved, dtype=torch.bfloat16,
            )
            positive = _cpu_tensor(positive, "prompt_embeds", 3, torch.bfloat16)
            if cfg:
                negative = _cpu_tensor(negative, "negative_prompt_embeds", 3, torch.bfloat16)
                if negative.shape != positive.shape:
                    raise ValueError("native positive/negative prompt shapes differ")
            elif negative is not None:
                raise ValueError("native conditional-only encoding returned a CFG branch")
        with staged(pipe.image_encoder, resolved):
            embeds = _cpu_tensor(pipe.encode_image(image, device=resolved), "image_embeds", 3, torch.bfloat16)
        pixels = pipe.video_processor.preprocess(image, height=height, width=width).float()
        if tuple(pixels.shape) != (1, 3, height, width) or not torch.isfinite(pixels).all():
            raise ValueError("native image preprocessing returned invalid pixels/geometry")
        with staged(pipe.vae, resolved):
            result = pipe.prepare_latents(
                image=pixels.to(resolved), batch_size=1, num_channels_latents=shape[0],
                height=height, width=width, num_frames=frames, dtype=torch.float32,
                device=resolved, latents=torch.zeros((1, *shape), device=resolved, dtype=torch.float32),
            )
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("unsupported native Wan prepare_latents return ABI")
            condition = _cpu_tensor(result[1], "image_condition", 5, torch.float32)
        temporal = pipe.vae_scale_factor_temporal
        if tuple(condition.shape) != (1, shape[0] + temporal, *shape[1:]):
            raise ValueError("native Wan image conditioning geometry mismatch")
        mask = condition[:, :temporal]
        if not torch.all(mask[:, :, 0] == 1) or not torch.all(mask[:, :, 1:] == 0):
            raise ValueError("native Wan must return the first-frame-only mask")
    return WanI2VConditioning(positive, embeds, condition, negative)


@torch.no_grad()
def generate_reference(
    flux: FluxReferencePipeline,
    prompt: str,
    *,
    height: int,
    width: int,
    device: str | torch.device,
    seed: int,
) -> Image.Image:
    """Online native FLUX (30, 3.5, 512), then default JPEG save/reopen in RAM."""
    _conditioning_version()
    _prompt_geometry(prompt, height, width)
    if height % 16 or width % 16:
        raise ValueError("FLUX reference dimensions must be multiples of 16")
    with isolated_rng(seed, device), staged(flux, device):
        image = flux(
            prompt,
            height=height,
            width=width,
            num_inference_steps=30,
            guidance_scale=3.5,
            max_sequence_length=512,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).images[0]
    if not isinstance(image, Image.Image) or image.size != (width, height):
        raise ValueError("native FLUX returned a non-image or changed reference geometry")
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG")
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


@torch.no_grad()
def encode_prompts(
    pipe: WanPipelineLike, prompts: Sequence[str], *, device: str | torch.device
) -> torch.Tensor:
    """Native WanPipeline UMT5 embeddings (512 tokens, zero padded), BF16 on CPU."""
    _conditioning_version()
    if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("nonempty prompt strings are required")
    positive, _ = pipe.encode_prompt(
        prompt=list(prompts),
        do_classifier_free_guidance=False,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=_device(device),
        dtype=torch.bfloat16,
    )
    if positive.shape[:2] != (len(prompts), 512) or not torch.isfinite(positive).all():
        raise ValueError("native Wan text encoding returned invalid embeddings")
    return positive.detach().cpu()
