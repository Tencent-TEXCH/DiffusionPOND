"""Offline real-pipeline FLUX text encoder and adapter gradient tests."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fixtures.flux import real_flux_pipeline  # noqa: F401

from visual_rl.models.flux import FluxAdapter, FluxConditioning, FluxConfig, pack_latents
from visual_rl.models.flux_text import FluxTextEncoder
from visual_rl.training.image import ConditionedImagePolicy


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("network access is forbidden in FLUX text tests")

    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def encoders(pipeline):
    return (pipeline.text_encoder, pipeline.text_encoder_2)


def tensors(conditioning):
    return (conditioning.prompt_embeds, conditioning.pooled_prompt_embeds, conditioning.text_ids)


def helper(pipeline, dtype=torch.float32):
    return FluxTextEncoder(pipeline, device="cpu", torch_dtype=dtype)


def test_real_clip_pool_t5_tokens_repetition_and_dropout(real_flux_pipeline):
    pipeline = real_flux_pipeline
    text = helper(pipeline)
    prompts = ["red cube", "blue sphere"]
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        result = text.encode(prompts, max_sequence_length=5, num_images_per_prompt=3)
    assert result.prompt_embeds.shape == (6, 5, 24)
    assert result.pooled_prompt_embeds.shape == (6, 8)
    assert not hasattr(pipeline.text_encoder, "text_projection")
    with torch.no_grad():
        clip_ids = pipeline.tokenizer(prompts, padding="max_length", max_length=77,
                                      truncation=True, return_tensors="pt").input_ids
        pooled = pipeline.text_encoder(clip_ids, output_hidden_states=False).pooler_output
        t5_ids = pipeline.tokenizer_2(prompts, padding="max_length", max_length=5,
                                    truncation=True, return_tensors="pt").input_ids
        tokens = pipeline.text_encoder_2(t5_ids)[0]
        direct = pipeline.encode_prompt(prompts, device=torch.device("cpu"),
                                        max_sequence_length=5, num_images_per_prompt=3)
    torch.testing.assert_close(result.prompt_embeds, tokens.repeat_interleave(3, 0))
    torch.testing.assert_close(result.pooled_prompt_embeds, pooled.repeat_interleave(3, 0))
    torch.testing.assert_close(result.text_ids, torch.zeros(5, 3))
    assert not torch.equal(tokens[0], tokens[1]) and not torch.equal(pooled[0], pooled[1])
    for a, b in zip(tensors(result), direct):
        torch.testing.assert_close(a, b)
        assert a.dtype == torch.float32 and not a.is_inference() and not a.requires_grad
    for encoder in encoders(pipeline):
        encoder.train()
    again = text.encode(prompts, max_sequence_length=5, num_images_per_prompt=3)
    for a, b in zip(tensors(result), tensors(again)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert text.encode(prompts, max_sequence_length=1).prompt_embeds.shape == (2, 1, 24)


def test_real_clip_truncates_at_77_and_t5_length_is_caller_owned(real_flux_pipeline):
    pipeline = real_flux_pipeline
    observed = []
    handle = pipeline.text_encoder.register_forward_pre_hook(
        lambda module, args: observed.append(tuple(args[0].shape)))
    text = helper(pipeline)
    try:
        first = text.encode("red " * 100 + "cube", max_sequence_length=128)
        second = text.encode("red " * 100 + "sphere", max_sequence_length=128)
    finally:
        handle.remove()
    assert observed == [(1, 77), (1, 77)]
    assert first.prompt_embeds.shape == (1, 128, 24)
    torch.testing.assert_close(first.pooled_prompt_embeds, second.pooled_prompt_embeds)
    assert not torch.equal(first.prompt_embeds, second.prompt_embeds)


def test_real_local_pretrained_text_assets_only(real_flux_pipeline, tmp_path):
    real_flux_pipeline.save_pretrained(tmp_path, safe_serialization=True)
    index = tmp_path / "model_index.json"
    config = json.loads(index.read_text())
    config["transformer"] = ["diffusers", "FluxTransformer2DModel"]
    config["vae"] = ["diffusers", "AutoencoderKL"]
    index.write_text(json.dumps(config))
    assert not (tmp_path / "transformer").exists() and not (tmp_path / "vae").exists()
    loaded = FluxTextEncoder.from_pretrained(
        tmp_path, revision="offline-fixture", device="cpu", torch_dtype=torch.float32)
    assert loaded.pipeline.transformer is None and loaded.pipeline.vae is None
    assert type(loaded.pipeline.text_encoder).__name__ == "CLIPTextModel"
    assert type(loaded.pipeline.text_encoder_2).__name__ == "T5EncoderModel"
    expected = helper(real_flux_pipeline).encode(["red cube", "blue sphere"], max_sequence_length=5,
                                               num_images_per_prompt=2)
    actual = loaded.encode(["red cube", "blue sphere"], max_sequence_length=5,
                           num_images_per_prompt=2)
    for a, b in zip(tensors(expected), tensors(actual)):
        torch.testing.assert_close(a, b)
    assert all(not e.training and all(not p.requires_grad for p in e.parameters())
               for e in encoders(loaded.pipeline))


def test_real_hub_cache_uses_exact_revision_offline(real_flux_pipeline, tmp_path, monkeypatch):
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    revision = "a" * 40
    cache = tmp_path / "hub"
    repo = cache / "models--offline-fixtures--tiny-flux"
    snapshot = repo / "snapshots" / revision
    real_flux_pipeline.save_pretrained(snapshot, safe_serialization=True)
    # A cached main must not be used as a fallback for a missing explicit revision.
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    loaded = FluxTextEncoder.from_pretrained(
        "offline-fixtures/tiny-flux", revision=revision, device="cpu", torch_dtype=torch.float32)
    expected = helper(real_flux_pipeline).encode("red cube", max_sequence_length=5)
    actual = loaded.encode("red cube", max_sequence_length=5)
    for a, b in zip(tensors(expected), tensors(actual)):
        torch.testing.assert_close(a, b)
    with pytest.raises(LocalEntryNotFoundError):
        FluxTextEncoder.from_pretrained(
            "offline-fixtures/tiny-flux", revision="b" * 40, device="cpu", torch_dtype=torch.float32)


@pytest.mark.parametrize("guidance", [None, 3.5])
def test_real_flux_adapter_gradients_and_replay_pack_conditioning(real_flux_pipeline, guidance):
    diffusers = pytest.importorskip("diffusers")
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        conditioning = helper(real_flux_pipeline).encode(
            ["red cube", "blue sphere"], max_sequence_length=5, num_images_per_prompt=2)
    model = diffusers.FluxTransformer2DModel(
        patch_size=1, in_channels=8, out_channels=8, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
        pooled_projection_dim=8, guidance_embeds=guidance is not None, axes_dims_rope=(4, 6, 6),
    ).eval()
    adapter = FluxAdapter(model, nn.Linear(1, 1), FluxConfig(
        1., 0., latent_channels=2, embedded_guidance_scale=guidance))
    policy = ConditionedImagePolicy(adapter, conditioning)
    rows = torch.tensor([3, 0, 3, 1, 2, 0])
    latents = torch.randn(6, 2, 4, 6, requires_grad=True)
    sigma = torch.linspace(.1, .6, 6)
    calls = []
    handle = model.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs),
                                              with_kwargs=True)
    try:
        output = policy(latents, sigma, rows)
    finally:
        handle.remove()
    call = calls[0]
    torch.testing.assert_close(call["hidden_states"], pack_latents(latents))
    torch.testing.assert_close(call["encoder_hidden_states"], conditioning.prompt_embeds[rows])
    torch.testing.assert_close(call["pooled_projections"], conditioning.pooled_prompt_embeds[rows])
    torch.testing.assert_close(call["txt_ids"], conditioning.text_ids)
    assert call["txt_ids"].shape == (5, 3)
    if guidance is None:
        assert call["guidance"] is None
    else:
        torch.testing.assert_close(call["guidance"], torch.full((6,), guidance))
    assert output.shape == latents.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    for parameter in (model.context_embedder.weight,
                      model.time_text_embed.text_embedder.linear_1.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.count_nonzero() > 0
    assert latents.grad is not None and torch.isfinite(latents.grad).all()
    assert all(p.grad is None and not p.requires_grad
               for e in encoders(real_flux_pipeline) for p in e.parameters())
