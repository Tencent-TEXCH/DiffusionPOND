"""No downloaded weights: native CPU VAE oracle plus explicit loader/ABI spies."""

import hashlib
import random
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from visual_rl.models import wan_assets as assets
from visual_rl.models.wan import WanI2VAdapter, WanI2VConditioning, first_frame_condition

diffusers = pytest.importorskip("diffusers")
Image = pytest.importorskip("PIL.Image")

from fixtures.wan_assets import (
    FluxSpy,
    PipeSpy,
    Weight,
    assert_rng_unchanged,
    call_condition,
    consume_rng,
    rng_snapshot,
)

def test_scoped_seed_canonical_little_endian_and_separate_streams():
    digest = hashlib.sha256(b"42:3:17:flux").digest()
    assert assets.scoped_seed(42, 3, 17, "flux") == int.from_bytes(digest[:8], "little") % (2**63 - 1)
    assert len({assets.scoped_seed(s, r, a, stream) for s, r, a, stream in (
        (42, 3, 17, "flux"), (43, 3, 17, "flux"), (42, 4, 17, "flux"),
        (42, 3, 18, "flux"), (42, 3, 17, "image_vae"),
    )}) == 5
    for args in ((True, 0, 0, "x"), (0, -1, 0, "x"), (0, 0, True, "x"), (0, 0, 0, "")):
        with pytest.raises(ValueError):
            assets.scoped_seed(*args)


@pytest.mark.parametrize("fail", [False, True])
def test_rng_restores_all_cpu_streams_even_on_exception(fail):
    before = rng_snapshot()
    try:
        with assets.isolated_rng(987, "cpu"):
            first = consume_rng()
            if fail:
                raise RuntimeError("expected")
    except RuntimeError:
        pass
    assert_rng_unchanged(before)
    with assets.isolated_rng(987, "cpu"):
        again = consume_rng()
    assert first[:2] == again[:2]
    assert torch.equal(first[2], again[2])
    assert_rng_unchanged(before)


@pytest.mark.parametrize("cfg", [False, True])
def test_condition_native_abi_cpu_outputs_precision_and_sequential_staging(cfg):
    pipe = PipeSpy()
    before = rng_snapshot()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = call_condition(pipe, cfg=cfg)
    assert_rng_unchanged(before)
    assert isinstance(result, WanI2VConditioning)
    text = pipe.calls["text"]
    assert text == dict(prompt="A moving scene", negative_prompt="",
                        do_classifier_free_guidance=cfg, num_videos_per_prompt=1,
                        max_sequence_length=512, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert result.prompt_embeds.dtype == result.image_embeds.dtype == torch.bfloat16
    assert (result.negative_prompt_embeds is not None) == cfg
    assert result.image_condition.dtype == torch.float32
    assert result.image_condition.shape == (1, 4, 3, 4, 4)
    for value in (result.prompt_embeds, result.image_embeds, result.image_condition):
        assert value.device.type == "cpu" and not value.requires_grad
    assert pipe.events == [(name, "offload") for name in ("text", "clip", "vae")] + [
        (name, event) for name in ("text", "clip", "vae") for event in ("stage", "offload")]
    vae = pipe.calls["vae"]
    assert vae["batch_size"] == 1 and vae["num_channels_latents"] == 2
    assert vae["num_frames"] == 5 and vae["dtype"] == torch.float32
    assert torch.all(vae["image"] == 0.25)


@pytest.mark.parametrize("stage", ["text", "clip", "vae"])
def test_condition_failures_offload_frozen_weights_and_restore_rng(stage):
    pipe, before = PipeSpy(fail=stage), rng_snapshot()
    with pytest.raises(RuntimeError, match=f"{stage} failure"):
        call_condition(pipe)
    assert_rng_unchanged(before)
    assert all(not m.active and not m.weight.requires_grad
               for m in (pipe.text_encoder, pipe.image_encoder, pipe.vae))


def test_staging_transfer_failure_cleans_all_pipeline_modules():
    events = []
    first, second, third = [Weight(name, events) for name in ("first", "second", "third")]
    second.fail_move = True
    with pytest.raises(RuntimeError, match="transfer failure"):
        pipe = SimpleNamespace(components={"one": first, "two": second, "three": third})
        with assets.staged(pipe, "cpu"):
            pytest.fail("must not enter")
    assert events[-3:] == [(name, "offload") for name in ("first", "second", "third")]
    assert all(not m.active and not m.training and not m.weight.requires_grad
               for m in (first, second, third))


def test_staging_continues_cleanup_and_reports_uncertain_residency(monkeypatch):
    events = []
    first, second = Weight("first", events), Weight("second", events)
    original = first.to

    def fail_offload(device):
        if device == "cpu":
            raise RuntimeError("cannot copy")
        return original(device)

    monkeypatch.setattr(first, "to", fail_offload)
    with pytest.raises(RuntimeError, match="residency is not guaranteed"):
        with assets.staged(SimpleNamespace(components={"one": first, "two": second}), "cpu"):
            pass
    assert not second.active


@pytest.mark.parametrize("field,value", [
    ("expand_timesteps", True), ("boundary_ratio", 0.9),
])
def test_condition_rejects_wan22_without_model_calls(field, value):
    pipe = PipeSpy()
    setattr(pipe.config, field, value)
    with pytest.raises(ValueError, match="Wan2.1"):
        call_condition(pipe)
    assert not pipe.calls and not pipe.events


@pytest.mark.parametrize("kwargs", [{"frames": 4}, {"height": 7}, {"width": 6}, {"cfg": 1}])
def test_condition_rejects_rounding_or_implicit_cfg(kwargs):
    with pytest.raises(ValueError):
        call_condition(PipeSpy(), **kwargs)


def test_condition_rejects_wrong_dtype_hooks_and_bad_native_mask():
    pipe = PipeSpy()
    pipe.image_encoder.bfloat16()
    with pytest.raises(ValueError, match="weights must"):
        call_condition(pipe)
    pipe = PipeSpy()
    pipe.vae._hf_hook = object()
    with pytest.raises(ValueError, match="offload hooks"):
        call_condition(pipe)
    pipe = PipeSpy()
    original = pipe.prepare_latents

    def corrupt(**kwargs):
        noise, condition = original(**kwargs)
        condition[:, :2, -1] = 1
        return noise, condition

    pipe.prepare_latents = corrupt
    with pytest.raises(ValueError, match="first-frame-only"):
        call_condition(pipe)
    assert not pipe.vae.active


def test_condition_rejects_group_offload_hooks_and_unknown_native_abi(monkeypatch):
    pipe = PipeSpy()
    pipe.vae._diffusers_hook = object()
    with pytest.raises(ValueError, match="offload hooks"):
        call_condition(pipe)
    monkeypatch.setattr(diffusers, "__version__", "0.41.0")
    with pytest.raises(RuntimeError, match="unsupported Wan conditioning ABI"):
        call_condition(PipeSpy())


@pytest.mark.parametrize("fail", [False, True])
def test_reference_online_flux_abi_jpeg_roundtrip_and_rng_isolation(fail):
    flux, before = FluxSpy(fail), rng_snapshot()
    kwargs = dict(height=16, width=32, device="cpu", seed=456)
    if fail:
        with pytest.raises(RuntimeError, match="online generation failed"):
            assets.generate_reference(flux, "Scene", **kwargs)
    else:
        result = assets.generate_reference(flux, "Scene", **kwargs)
        with BytesIO() as buffer:
            flux.image.save(buffer, format="JPEG")
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                assert result.tobytes() == decoded.convert("RGB").tobytes()
        assert result.mode == "RGB" and result.size == (32, 16)
        assert result.tobytes() != flux.image.tobytes()
        assets.generate_reference(flux, "Scene", **kwargs)
        assert len(flux.calls) == 2  # no cached reference substitution
    assert_rng_unchanged(before)
    assert all(not m.active for m in flux.components.values())
    prompt, call = flux.calls[0]
    generator = call.pop("generator")
    assert prompt == "Scene" and generator.device.type == "cpu" and generator.initial_seed() == 456
    assert call == dict(height=16, width=32, num_inference_steps=30,
                        guidance_scale=3.5, max_sequence_length=512)


def test_staging_reuses_empty_native_diffusers_cleanup_registry():
    from diffusers import DiffusionPipeline
    from diffusers.hooks import HookRegistry, ModelHook
    from diffusers.models.cache_utils import CacheMixin

    class Frozen(torch.nn.Module, CacheMixin):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.0]))

        def forward(self, value):
            return value * self.weight

    class Pipe(DiffusionPipeline):
        def __init__(self, transformer):
            super().__init__()
            self.register_modules(transformer=transformer)

    pipe = Pipe(Frozen())
    outputs = []
    for _ in range(2):
        with assets.staged(pipe, "cpu"):
            outputs.append(pipe.transformer(torch.tensor([3.0])))
            pipe.maybe_free_model_hooks()
        assert pipe.transformer.weight.device.type == "cpu"
        assert not pipe.transformer.weight.requires_grad
    assert torch.equal(outputs[0], outputs[1])
    registry = pipe.transformer._diffusers_hook
    assert isinstance(registry, HookRegistry) and not registry.hooks
    registry.register_hook(ModelHook(), "active")
    with pytest.raises(ValueError, match="offload hooks"):
        with assets.staged(pipe, "cpu"):
            pass


def test_genuine_native_wan_vae_full_zero_pixel_video_oracle(monkeypatch):
    if diffusers.__version__ != "0.40.0":
        pytest.skip("this tiny VAE constructor oracle targets locked diffusers 0.40.0")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with assets.isolated_rng(41, "cpu"):
            vae = diffusers.AutoencoderKLWan(
                base_dim=4, z_dim=2, dim_mult=[1, 2], num_res_blocks=1,
                temperal_downsample=[True], latents_mean=[0.1, -0.2], latents_std=[2.0, 3.0],
                scale_factor_temporal=2, scale_factor_spatial=2,
            ).float().eval()
        pipe = diffusers.WanImageToVideoPipeline(
            tokenizer=None, text_encoder=torch.nn.Linear(2, 2).bfloat16(), vae=vae,
            scheduler=diffusers.FlowMatchEulerDiscreteScheduler(),
            image_encoder=torch.nn.Linear(2, 2), image_processor=None, transformer=None,
        )
        # Actual native preprocessing, pipeline prepare_latents and VAE encoding;
        # text/CLIP need no tokenizer downloads and are separate ABI spies above.
        monkeypatch.setattr(pipe, "encode_prompt", lambda **kw: (torch.ones(1, 512, 4), None))
        monkeypatch.setattr(pipe, "encode_image", lambda image, device: torch.ones(1, 5, 4))
        videos = []
        encode = vae.encode

        def observe(video, *args, **kwargs):
            videos.append(video.detach().clone())
            return encode(video, *args, **kwargs)

        monkeypatch.setattr(vae, "encode", observe)
        import diffusers.pipelines.wan.pipeline_wan_i2v as native

        def no_random_noise(*args, **kwargs):
            pytest.fail("supplied zero noise must bypass native randn_tensor")

        monkeypatch.setattr(native, "randn_tensor", no_random_noise)
        before = rng_snapshot()
        result = call_condition(pipe)
        assert_rng_unchanged(before)
        assert len(videos) == 1 and videos[0].shape == (1, 3, 5, 8, 8)
        assert torch.count_nonzero(videos[0][:, :, 1:]) == 0
        with torch.no_grad():
            raw = encode(videos[0]).latent_dist.mode()
            mean = torch.tensor([0.1, -0.2]).view(1, 2, 1, 1, 1)
            std = torch.tensor([2.0, 3.0]).view(1, 2, 1, 1, 1)
            expected = first_frame_condition((raw - mean) / std, 2)
            single = encode(videos[0][:, :, :1]).latent_dist.mode()
        torch.testing.assert_close(result.image_condition, expected)
        assert torch.count_nonzero(result.image_condition[:, 2:, 1:]) > 0
        wrong = torch.cat([(single - mean) / std, torch.zeros_like(raw[:, :, 1:])], dim=2)
        assert not torch.allclose(result.image_condition[:, 2:], wrong)
        assert all(p.device.type == "cpu" and not p.requires_grad for p in vae.parameters())
    finally:
        torch.set_num_threads(threads)


