import errno
import shutil
from pathlib import Path

import pytest
import torch

from visual_rl.evaluation import video


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="FFmpeg/ffprobe required")
@pytest.mark.parametrize("same_inode", [True, False])
def test_link_retry_accepts_only_the_validated_video(tmp_path, monkeypatch, same_inode):
    link = video.os.link
    target = tmp_path / "sample.mp4"
    calls = []

    def replayed_link(source, destination):
        calls.append((source, destination))
        if same_inode:
            link(source, destination)
        else:
            Path(destination).write_bytes(b"another publisher")
        raise FileExistsError(errno.EEXIST, "simulated LINK retry", str(destination))

    monkeypatch.setattr(video.os, "link", replayed_link)
    frames = torch.zeros(5, 3, 8, 8)
    if same_inode:
        assert video.encode_video(frames, target, fps=8) == target
        assert target.stat().st_size > 0
    else:
        with pytest.raises(FileExistsError):
            video.encode_video(frames, target, fps=8)
        assert target.read_bytes() == b"another publisher"
    assert len(calls) == 1
