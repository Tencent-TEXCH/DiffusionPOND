"""High-precision packing/LoRA/checkpoint contracts, independent of FA3 rounding."""

import copy

import pytest
import torch
import torch.nn.functional as F

h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
from diffusers.models import attention_dispatch as dispatch  # noqa: E402
from peft import LoraConfig  # noqa: E402

from verl_omni.pipelines.minimax_h3_bondmd import packed_forward as packed  # noqa: E402


def _dense(q, k, v, **kwargs):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, **kwargs):
    qs, ks = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    return torch.cat(
        [
            _dense(q[a:b][None], k[c:d][None], v[c:d][None])[0]
            for a, b, c, d in zip(qs[:-1], qs[1:], ks[:-1], ks[1:], strict=True)
        ]
    )


@pytest.fixture
def models(monkeypatch):
    monkeypatch.setattr(h3, "dispatch_attention_fn", _dense)
    backend = dispatch.AttentionBackendName._FLASH_3_VARLEN_HUB
    monkeypatch.setattr(dispatch, "_check_attention_backend_requirements", lambda _: None)
    monkeypatch.setattr(dispatch, "_maybe_download_kernel_for_backend", lambda _: None)
    monkeypatch.setattr(dispatch._HUB_KERNELS_REGISTRY[backend], "kernel_fn", _varlen)
    torch.manual_seed(947)
    model = h3.MiniMaxH3Transformer3DModel(
        hidden_size=128,
        num_attention_heads=2,
        attention_head_dim=64,
        num_layers=2,
        num_refiner_layers=2,
        ffn_dim=256,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        text_dim=24,
        freq_dim=32,
        time_embed_hidden_dim=128,
        time_embed_dim=64,
        rope_freq_dim=8,
    ).double()
    model.add_adapter(
        LoraConfig(r=4, lora_alpha=4, target_modules=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"])
    )
    model.double()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_B." in name:
                param.normal_(std=0.02)
    for child in model.modules():
        if isinstance(child, h3.MiniMaxH3Attention):
            child.processor._attention_backend = backend
    native = copy.deepcopy(model)
    identities = {n: id(p) for n, p in model.named_parameters()}
    state_keys = tuple(model.state_dict())
    packed.install_packed_forward(model)
    assert identities == {n: id(p) for n, p in model.named_parameters()}
    assert state_keys == tuple(model.state_dict())
    return native, model


def _sample(nt, nv, na, seed):
    gen = torch.Generator().manual_seed(seed)
    length = nt + nv + na
    return dict(
        hidden_states=torch.randn(1, nv, 16, generator=gen, dtype=torch.float64, requires_grad=True),
        audio_hidden_states=torch.randn(1, na, 8, generator=gen, dtype=torch.float64, requires_grad=True),
        encoder_hidden_states=torch.randn(1, nt, 24, generator=gen, dtype=torch.float64, requires_grad=True),
        timestep=torch.tensor([1.0, 0.17 + seed * 0.01, 0.64 - seed * 0.01], dtype=torch.float64),
        timestep_indices=torch.tensor([0] * nt + [0] + [1] * (nv - 1) + [0] + [2] * (na - 1)),
        token_tags=torch.tensor([1] * nt + [0] * nv + [2] * na),
        position_ids=torch.arange(length * 3).reshape(length, 3) % 7,
        video_indices=torch.arange(nt, nt + nv),
        audio_indices=torch.arange(nt + nv, length),
        text_indices=torch.arange(nt),
        return_dict=False,
    )


def _clone(samples):
    return [
        {
            k: v.detach().clone().requires_grad_(v.requires_grad) if isinstance(v, torch.Tensor) else v
            for k, v in sample.items()
        }
        for sample in samples
    ]


def _loss(outputs):
    return sum(video.square().mean() + 0.7 * audio.square().mean() for video, audio in outputs) / len(outputs)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_outputs_gradients_and_boundaries(models, checkpoint, count):
    native, model = models
    if checkpoint:
        native.enable_gradient_checkpointing()
        model.enable_gradient_checkpointing()
    samples = [_sample(3, 7, 4, 1), _sample(8, 5, 6, 2), _sample(1, 9, 2, 3)][:count]
    copies = _clone(samples)
    expected = [native(**sample) for sample in samples]
    actual = packed.forward_samples(model, copies)
    for reference, candidate in zip(expected, actual, strict=True):
        for a, b in zip(reference, candidate, strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)
    _loss(expected).backward()
    _loss(actual).backward()
    for (name, p), (other_name, q) in zip(native.named_parameters(), model.named_parameters(), strict=True):
        assert name == other_name
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8)
    for a, b in zip(samples, copies, strict=True):
        for key in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
            torch.testing.assert_close(a[key].grad, b[key].grad, atol=1e-10, rtol=1e-8)


def test_checkpoint_replay_uses_its_own_boundaries(models):
    native, model = models
    native.enable_gradient_checkpointing()
    model.enable_gradient_checkpointing()
    batches = [[_sample(3, 7, 4, 1), _sample(8, 5, 6, 2)], [_sample(1, 9, 2, 3)]]
    copies = [_clone(batch) for batch in batches]
    expected = sum(_loss([native(**sample) for sample in batch]) for batch in batches)
    actual = sum(_loss(packed.forward_samples(model, batch)) for batch in copies)
    assert packed._linear_lengths.get() is None
    expected.backward()
    actual.backward()
    for p, q in zip(native.parameters(), model.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8)
    assert packed._linear_lengths.get() is None


def test_samples_cannot_attend_or_backpropagate_to_each_other(models):
    _, model = models
    model.enable_gradient_checkpointing()
    samples = [_sample(3, 7, 4, 1), _sample(8, 5, 6, 2)]
    outputs = packed.forward_samples(model, samples)
    _loss(outputs[:1]).backward()
    for key in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
        assert samples[1][key].grad.count_nonzero() == 0
    with torch.no_grad():
        first = tuple(x.clone() for x in outputs[0])
        samples[1]["hidden_states"].add_(10)
        samples[1]["encoder_hidden_states"].add_(10)
        changed = packed.forward_samples(model, samples)[0]
    for a, b in zip(first, changed, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_training_and_score_dispatch(monkeypatch):
    from verl_omni.pipelines.minimax_h3_bondmd.diffusers_training_adapter import MiniMaxH3BoNDMD
    from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT

    module = type("InstalledModel", (), {"_unpacked_forward": None})()
    samples = [{}, {}]
    monkeypatch.setattr(packed, "forward_samples", lambda *_: "packed")
    monkeypatch.setattr(MiniMaxH3DiffusionNFT, "_forward_samples", classmethod(lambda *_: "native"))
    with torch.enable_grad():
        assert MiniMaxH3BoNDMD._forward_samples(module, samples, 1) == "packed"
        assert MiniMaxH3BoNDMD._forward_samples(module, samples, 2) == "native"
        assert MiniMaxH3BoNDMD._forward_samples(module, samples[:1], 1) == "native"
    with torch.no_grad():
        assert MiniMaxH3BoNDMD._forward_samples(module, samples, 1) == "packed"
