import pytest
import torch

from visual_rl.evaluation.video import AsyncVideoBytes, quantize_rgb
from visual_rl.models.wan_decode import CudaGraphDecode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_async_video_bytes_exact():
    frames = torch.rand(9, 3, 32, 48, device="cuda") * 2 - 1
    frames.flatten()[:256] = torch.linspace(-1, 1, 256, device="cuda")
    expected = quantize_rgb(frames)
    pending = AsyncVideoBytes(frames)
    frames.zero_()
    pending.ready.synchronize()
    assert torch.equal(expected, pending.host)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_replay_owns_output_and_changes_shape():
    class VAE:
        def decode(self, raw, return_dict):
            return (raw.sin() * 2,)

    vae = VAE()
    graph = CudaGraphDecode(vae)
    for shape in [(2, 4), (2, 4), (3, 4)]:
        raw = torch.randn(shape, device="cuda")
        result = graph(raw)
        saved = result.clone()
        torch.testing.assert_close(result, vae.decode(raw, False)[0], rtol=0, atol=0)
        graph(raw + 1)
        assert torch.equal(saved, result)


def test_prequantized_codec_matches_float_entrypoint(tmp_path):
    import shutil

    from visual_rl.evaluation.video import encode_rgb_video, encode_video

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    frames = torch.rand(5, 3, 32, 48) * 2 - 1
    first = encode_video(frames, tmp_path / "float.mp4", fps=16)
    second = encode_rgb_video(quantize_rgb(frames), tmp_path / "bytes.mp4", fps=16)
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_async_rejects_nonfinite(tmp_path):
    frames = torch.zeros(2, 3, 16, 16, device="cuda")
    frames[0, 0, 0, 0] = float("nan")
    pending = AsyncVideoBytes(frames)
    with pytest.raises(ValueError, match="finite"):
        pending.encode(tmp_path / "bad.mp4", fps=16)
