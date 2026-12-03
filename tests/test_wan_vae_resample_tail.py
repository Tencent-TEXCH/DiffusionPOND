"""Native full-decoder oracle for opt-in resample-tail fusion."""
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from visual_rl.models.wan_vae_ops import install_vae_pointwise_regions

diffusers = pytest.importorskip("diffusers")
if diffusers.__version__ != "0.33.1":
    pytest.skip("Pointwise regions target diffusers 0.33.1", allow_module_level=True)
from diffusers.models.autoencoders.autoencoder_kl_wan import WanDecoder3d


@torch.no_grad()
def test_resample_tail_full_decoder_strict_reuse():
    torch.manual_seed(43)
    torch.compiler.reset()
    reference = WanDecoder3d(dim=4, z_dim=2, dim_mult=[1, 2],
                             num_res_blocks=1, temperal_upsample=[True]).eval()
    torch.nn.utils.convert_conv3d_weight_memory_format(reference, torch.channels_last_3d)
    decoder = copy.deepcopy(reference)
    install_vae_pointwise_regions(SimpleNamespace(decoder=decoder),
                                 causal_staging=True, resample_tail=True)
    caches = [[None] * 32, [None] * 32]
    for step in range(4):
        x = torch.randn(1, 2, 1, 2, 3)
        ia, ib = [0], [0]
        expected = reference(x, caches[0], ia)
        with torch.compiler.set_stance("fail_on_recompile") if step == 3 else nullcontext():
            actual = decoder(x, caches[1], ib)
        assert ia == ib
        assert actual.stride() == expected.stride()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        for ca, cb in zip(*caches):
            if isinstance(ca, torch.Tensor):
                torch.testing.assert_close(cb, ca, rtol=1e-5, atol=2e-6)
                assert cb.stride() == ca.stride()
            else:
                assert ca == cb
    torch.compiler.reset()


@pytest.mark.parametrize("mode", ["train", "grad"])
def test_resample_tail_preserves_native_training(mode):
    torch.manual_seed(44)
    decoder = WanDecoder3d(dim=4, z_dim=2, dim_mult=[1], num_res_blocks=1,
                          temperal_upsample=[]).eval()
    reference = copy.deepcopy(decoder.mid_block.resnets[0])
    install_vae_pointwise_regions(SimpleNamespace(decoder=decoder),
                                 causal_staging=True, resample_tail=True)
    block = decoder.mid_block.resnets[0]
    if mode == "train":
        block.train()
        reference.train()
    x = torch.randn(1, 2, 4, 3, 5).permute(0, 2, 1, 3, 4).requires_grad_(True)
    y = x.detach().clone().requires_grad_(True)
    a, b = reference(x), block(y)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    a.sum().backward()
    b.sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    assert block._vae_resample_tail_calls == 0
