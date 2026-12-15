"""Re-noise sampling primitives shared by the H3 actor and vLLM rollout."""
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

from verl_omni.trainer.diffusion.bondmd import sigma_grid


def initial_noise(*, seed, latent_t, latent_h, latent_w, audio_t):
    """Use one CPU generator, drawing video noise before audio noise."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    video = torch.randn(24, latent_t, latent_h, latent_w, generator=g, dtype=torch.float32)
    video = patchify_video_latents(video.unsqueeze(0), (1, 2, 2))
    audio = torch.randn(audio_t * 2, 32, generator=g, dtype=torch.float32)
    return video, audio, g


def renoise(x0, sigma, generator):
    noise = torch.randn(x0.shape, generator=generator, dtype=torch.float32, device="cpu").to(x0.device)
    return (1 - sigma) * x0.float() + sigma * noise


def validate_pipeline(cfg):
    schedule = cfg.base_schedule
    sigma_grid(cfg.num_inference_steps, cfg.video_flow_shift, base_schedule=schedule)
    sigma_grid(cfg.num_inference_steps, cfg.audio_flow_shift, base_schedule=schedule)
    if cfg.true_cfg_scale != 1.0:
        raise ValueError("BoNDMD H3 uses no CFG: true_cfg_scale must be 1")
    if cfg.task not in {"t2va", "fl2va", "ref2va"}:
        raise ValueError("BoNDMD H3 supports t2va/fl2va/ref2va")
    if cfg.num_frames < 5 or (cfg.num_frames - 5) % 17:
        raise ValueError("H3 frame count must be 5 + 17*k (use 124 for a five-second clip)")


def validate_sampling_schedule(cfg, sampling_params):
    """Reject eval/online overrides that would train and sample different grids."""
    for key in ("num_inference_steps", "video_flow_shift", "audio_flow_shift", "base_schedule"):
        expected = getattr(cfg, key)
        actual = sampling_params.get(key, expected)
        if key == "base_schedule":
            expected = None if expected is None else list(expected)
            actual = None if actual is None else list(actual)
        if actual != expected:
            raise ValueError(f"H3 BoNDMD {key} must match the actor/rollout schedule: {actual} != {expected}")
