"""File-based FFmpeg encoding with exit-code and full-decode validation."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import Executor, Future
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import torch

from visual_rl.config import Experiment


class VideoParts(Protocol):
    adapter: object


def encode_video(
    frames: torch.Tensor,
    target: str | Path,
    *,
    fps: float,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    timeout: float = 120,
    scratch_dir: str | Path | None = None,
) -> Path:
    """Encode TCHW RGB frames in [-1, 1] to H.264 CRF25/yuv420p via a complete raw scratch file and publish atomically."""
    if (not isinstance(frames, torch.Tensor) or frames.ndim != 4 or frames.shape[1] != 3
            or not frames.is_floating_point() or not torch.isfinite(frames).all()
            or min(frames.shape) < 1 or any(n % 2 for n in frames.shape[-2:])
            or (frames < -1).any() or (frames > 1).any()):
        raise ValueError("video frames must be finite TCHW RGB in [-1,1] with even spatial dimensions")
    return encode_rgb_video(quantize_rgb(frames), target, fps=fps, ffmpeg=ffmpeg,
                             ffprobe=ffprobe, timeout=timeout, scratch_dir=scratch_dir)


def encode_rgb_video(
    rgb: torch.Tensor,
    target: str | Path,
    *,
    fps: float,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    timeout: float = 120,
    scratch_dir: str | Path | None = None,
) -> Path:
    """Encode already quantized CPU THWC bytes with the identical reporting codec."""
    if (not isinstance(rgb, torch.Tensor) or rgb.device.type != "cpu" or rgb.dtype != torch.uint8
            or rgb.ndim != 4 or rgb.shape[-1] != 3 or min(rgb.shape) < 1
            or any(n % 2 for n in rgb.shape[1:3]) or not rgb.is_contiguous()):
        raise ValueError("video bytes must be contiguous CPU THWC RGB with even dimensions")
    if not math.isfinite(fps) or fps <= 0 or not 0 < timeout <= 600:
        raise ValueError("positive FPS and bounded encoder timeout required")
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    count, height, width, _ = rgb.shape
    with ExitStack() as stack:
        temp = stack.enter_context(tempfile.TemporaryDirectory(prefix=".encoding-", dir=target.parent))
        raw_dir = (stack.enter_context(tempfile.TemporaryDirectory(prefix="raw-", dir=scratch_dir))
                   if scratch_dir is not None else temp)
        raw, encoded = Path(raw_dir, "input.rgb"), Path(temp, "output.mp4")
        with raw.open("wb") as stream:
            data = memoryview(rgb.numpy()).cast("B")
            written = stream.write(data)
            if written != data.nbytes:
                raise OSError("incomplete raw video write")
        if raw.stat().st_size != count * height * width * 3:
            raise OSError("raw video size differs from frame dimensions")
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", str(raw),
                        "-frames:v", str(count), "-an", "-c:v", "libx264", "-crf", "25",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded)],
                       check=True, capture_output=True, timeout=timeout)
        # Full decode, not merely a successful encoder exit or nonempty file.
        command = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(encoded), "-map", "0:v:0"]
        try:
            check = subprocess.run(command + ["-fps_mode", "passthrough", "-f", "framemd5", "-"],
                                   check=True, capture_output=True, timeout=timeout)
        except subprocess.CalledProcessError as error:
            if b"Unrecognized option 'fps_mode'" not in (error.stderr or b""):
                raise
            # FFmpeg 4.x uses vsync; recent versions removed that older spelling.
            check = subprocess.run(command + ["-vsync", "0", "-f", "framemd5", "-"],
                                   check=True, capture_output=True, timeout=timeout)
        decoded = [line for line in check.stdout.splitlines() if line and not line.startswith(b"#")]
        if len(decoded) != count:
            raise ValueError("encoded MP4 failed full frame-count validation")
        result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                 "stream=width,height,avg_frame_rate", "-of", "json", str(encoded)],
                                check=True, capture_output=True, timeout=timeout)
        streams = json.loads(result.stdout).get("streams", [])
        if (len(streams) != 1 or streams[0]["width"] != width or streams[0]["height"] != height
                or not math.isclose(float(Fraction(streams[0]["avg_frame_rate"])), fps, rel_tol=1e-6)):
            raise ValueError("encoded MP4 geometry/FPS differs")
        # The caller owns its output directory; never silently overwrite a file.
        try:
            os.link(encoded, target)
        except FileExistsError:
            # NFS may replay a successful LINK after a lost reply. Accept only
            # our already-published inode; a different output still fails.
            if not os.path.samefile(encoded, target):
                raise
    return target


def quantize_rgb(frames: torch.Tensor) -> torch.Tensor:
    """Match VideoProcessor denormalize -> FP32 NumPy -> uint8 export order."""
    normalized = (frames.detach() / 2 + .5).clamp(0, 1)
    return (normalized.cpu().permute(0, 2, 3, 1).float() * 255).to(torch.uint8).contiguous()


class AsyncVideoBytes:
    """Quantize on CUDA, then overlap pinned uint8 transfer with later decodes."""

    def __init__(self, frames: torch.Tensor) -> None:
        if (frames.device.type != "cuda" or frames.ndim != 4 or frames.shape[1] != 3
                or not frames.is_floating_point() or min(frames.shape) < 1
                or any(n % 2 for n in frames.shape[-2:])):
            raise ValueError("video frames must be CUDA TCHW RGB with even dimensions")
        valid = torch.isfinite(frames).all() & (frames >= -1).all() & (frames <= 1).all()
        self.valid = torch.empty((), dtype=torch.bool, pin_memory=True)
        # Match quantize_rgb operation order exactly, including FP32 arithmetic.
        normalized = (frames.detach() / 2 + .5).clamp(0, 1)
        source = (normalized.permute(0, 2, 3, 1).float() * 255).to(torch.uint8).contiguous()
        self.host = torch.empty(source.shape, dtype=torch.uint8, pin_memory=True)
        with torch.cuda.device(source.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            self.ready = torch.cuda.Event()
            with torch.cuda.stream(stream):
                self.host.copy_(source, non_blocking=True)
                self.valid.copy_(valid, non_blocking=True)
                self.ready.record()
            source.record_stream(stream)
            valid.record_stream(stream)

    def encode(self, target: str | Path, **kwargs: object) -> Path:
        self.ready.synchronize()
        if not self.valid.item():
            raise ValueError("video frames must be finite RGB in [-1,1]")
        return encode_rgb_video(self.host, target, **kwargs)


@torch.no_grad()
def submit_video(
    c: Experiment,
    parts: VideoParts,
    endpoint: torch.Tensor,
    target: str | Path,
    device: torch.device,
    encoder: Executor,
    *,
    evaluation: bool,
    offload: bool,
    decode_bf16: bool = False,
    scratch_dir: str | Path | None = None,
) -> Future[Path]:
    vae = parts.adapter.vae
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=decode_bf16 and c.training.precision == "bf16"):
        raw = parts.adapter.to_vae_latents(endpoint[None].to(device))
        decode = getattr(parts.adapter, "vae_decode", None)
        decoded = (decode(raw) if decode is not None else vae.decode(raw, return_dict=False)[0]).clamp(-1, 1)
    return submit_decoded_video(c, decoded, target, device, encoder,
                                 evaluation=evaluation, offload=offload, scratch_dir=scratch_dir)


def submit_decoded_video(
    c: Experiment,
    decoded: torch.Tensor,
    target: str | Path,
    device: torch.device,
    encoder: Executor,
    *,
    evaluation: bool = False,
    offload: bool = False,
    scratch_dir: str | Path | None = None,
) -> Future[Path]:
    height = (c.evaluation.height or c.sampling.height) if evaluation else c.sampling.height
    width = (c.evaluation.width or c.sampling.width) if evaluation else c.sampling.width
    if decoded.shape != (1, 3, c.sampling.frames, height, width):
        raise ValueError("VAE output differs from configured video geometry")
    kwargs = dict(fps=c.sampling.fps, ffmpeg=c.model.options["ffmpeg"], ffprobe=c.model.options["ffprobe"])
    if scratch_dir is not None:
        kwargs["scratch_dir"] = scratch_dir
    frames = decoded[0].permute(1, 0, 2, 3).float()
    if not offload and device.type == "cuda":
        return encoder.submit(AsyncVideoBytes(frames).encode, target, **kwargs)
    return encoder.submit(encode_video, frames.cpu(), target, **kwargs)
