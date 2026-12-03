"""Local RGB scratch keeps the reporting codec and atomic MP4 publication."""

import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from visual_rl.evaluation import video


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="FFmpeg/ffprobe required")
def test_local_rgb_scratch_preserves_mp4_and_publication_filesystem(tmp_path, monkeypatch):
    output, scratch = tmp_path / "outputs", tmp_path / "scratch"
    output.mkdir()
    scratch.mkdir()
    rgb = torch.randint(0, 256, (9, 32, 32, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(7))
    baseline = video.encode_rgb_video(rgb, output / "baseline.mp4", fps=16)
    original = video.subprocess.run
    encodes = []

    def run(command, **kwargs):
        if "-c:v" in command:
            encodes.append((Path(command[command.index("-i") + 1]), Path(command[-1])))
        return original(command, **kwargs)

    monkeypatch.setattr(video.subprocess, "run", run)
    result = video.encode_rgb_video(rgb, output / "local.mp4", fps=16, scratch_dir=scratch)
    assert baseline.read_bytes() == result.read_bytes()
    raw, encoded = encodes[0]
    assert raw.is_relative_to(scratch)
    assert encoded.is_relative_to(output)
    assert not raw.exists() and not encoded.exists()
    assert not list(scratch.iterdir())
    assert sorted(p.name for p in output.iterdir()) == ["baseline.mp4", "local.mp4"]


def test_local_rgb_scratch_is_cleaned_after_encoder_failure(tmp_path, monkeypatch):
    output, scratch = tmp_path / "outputs", tmp_path / "scratch"
    output.mkdir()
    scratch.mkdir()

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, stderr=b"injected encoder failure")

    monkeypatch.setattr(video.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        video.encode_rgb_video(torch.zeros(5, 8, 8, 3, dtype=torch.uint8),
                               output / "failed.mp4", fps=16, scratch_dir=scratch)
    assert not list(scratch.iterdir())
    assert not list(output.iterdir())
