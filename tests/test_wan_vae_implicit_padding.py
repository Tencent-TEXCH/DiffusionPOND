import pytest
import torch
from torch.nn import functional as F

@pytest.mark.parametrize("previous_frames", [0, 1, 2])
@pytest.mark.parametrize("channels_last", [False, True])
def test_implicit_spatial_padding_preserves_causal_convolution(previous_frames, channels_last):
    torch.manual_seed(42)
    x = torch.randn(1, 2, 3, 5, 7, dtype=torch.float64)
    previous = torch.randn(1, 2, previous_frames, 5, 7, dtype=torch.float64)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last_3d)
        previous = previous.contiguous(memory_format=torch.channels_last_3d)
    staged = torch.cat([previous, x], dim=2) if previous_frames else x
    weight = torch.randn(3, 2, 3, 3, 3, dtype=x.dtype)
    bias = torch.randn(3, dtype=x.dtype)
    explicit = F.conv3d(F.pad(staged, (1, 1, 1, 1, 2-previous_frames, 0)), weight, bias)
    implicit = F.conv3d(F.pad(staged, (0, 0, 0, 0, 2-previous_frames, 0)), weight, bias, padding=(0, 1, 1))
    torch.testing.assert_close(implicit, explicit, rtol=0, atol=0)
