"""Wan asset loader pinning, FSDP dtype fix, compile cache, and causal loader checks."""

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

from fixtures.wan_assets import FluxSpy, PipeSpy, Weight

def config(distributed="none"):
    return SimpleNamespace(
        model=SimpleNamespace(checkpoint="/converted", revision="policy-pin", options={
            "base_checkpoint": "/base", "base_revision": "base-pin",
            "reference_checkpoint": "/flux", "reference_revision": "flux-pin",
            "finetune": {"mode": "full"}, "gradient_checkpointing": True,
        }), runtime=SimpleNamespace(distributed=distributed),
        sampling=SimpleNamespace(guidance_scale=1.0),
    )


def test_loader_rejects_current_runtime_before_any_weight_load(monkeypatch):
    monkeypatch.setattr(diffusers, "__version__", "0.40.0")
    with pytest.raises(RuntimeError, match="require diffusers==0.33.1"):
        assets.load_models(config(), "cpu")
    with pytest.raises(RuntimeError, match="silent ABI upgrade"):
        assets.require_native_version("0.40.0")


@pytest.mark.parametrize("distributed", ["none", "fsdp"])
@pytest.mark.parametrize("mode", [None, "online_flux", "fixed_images"])
def test_pinned_loader_paths_dtypes_policy_preparation_and_shared_vae(monkeypatch, distributed, mode):
    import transformers

    # Loader contract spy, NOT a claim that installed 0.40 executes native 0.33.
    monkeypatch.setattr(diffusers, "__version__", "0.33.1")
    calls, events, patches = [], [], []
    pipe = PipeSpy()
    pipe.set_progress_bar_config = lambda **kwargs: None
    flux = FluxSpy()
    flux.set_progress_bar_config = lambda **kwargs: None
    policy = Weight("policy", events)
    policy.config = SimpleNamespace(in_channels=6, out_channels=2, image_dim=4)
    policy.enable_gradient_checkpointing = lambda: calls.append(("checkpointing",))
    monkeypatch.setattr(assets, "stabilize_wan_time_embedder_dtype_lookup", patches.append)

    def loader(name, value):
        def load(path, **kwargs):
            calls.append((name, path, kwargs))
            if name == "pipe":
                assert kwargs["vae"] is pipe.vae
                assert kwargs["image_encoder"] is pipe.image_encoder
            if kwargs.get("output_loading_info"):
                return value, {}
            return value
        return load

    monkeypatch.setattr(diffusers.WanTransformer3DModel, "load_config",
                        lambda path, **kwargs: {"_class_name": "WanTransformer3DModel"})
    for cls, name, value in (
        (diffusers.WanTransformer3DModel, "policy", policy),
        (diffusers.AutoencoderKLWan, "vae", pipe.vae),
        (transformers.CLIPVisionModel, "clip", pipe.image_encoder),
        (diffusers.WanImageToVideoPipeline, "pipe", pipe),
        (diffusers.FluxPipeline, "flux", flux),
    ):
        monkeypatch.setattr(cls, "from_pretrained", loader(name, value))
    c = config(distributed)
    if mode is not None:
        c.model.options["reference_mode"] = mode
    if mode == "fixed_images":
        c.model.options.pop("reference_checkpoint")
        c.model.options.pop("reference_revision")
    adapter, got_pipe, got_flux = assets.load_models(c, "cpu")
    assert isinstance(adapter, WanI2VAdapter) and adapter.transformer is policy
    assert got_pipe is pipe and adapter.vae is pipe.vae
    assert got_flux is (None if mode == "fixed_images" else flux)
    assert adapter.config.cfg_scale is None and adapter.config.temporal_compression == 2
    assert policy.weight.requires_grad and not pipe.vae.weight.requires_grad
    assert [c[0] for c in calls].count("vae") == 1
    records = {c[0]: c[1:] for c in calls if len(c) == 3}
    assert records["policy"] == ("/converted", dict(revision="policy-pin", output_loading_info=True,
                                                  local_files_only=True, torch_dtype=torch.float32))
    assert records["vae"] == ("/base", dict(subfolder="vae", revision="base-pin",
                                           local_files_only=True, torch_dtype=torch.float32))
    assert records["clip"][1]["torch_dtype"] == torch.float32
    assert records["pipe"][1]["torch_dtype"] == torch.bfloat16
    assert records["pipe"][1]["transformer"] is None
    assert "transformer_2" not in records["pipe"][1]  # not a 0.33.1 constructor option
    if mode == "fixed_images":
        assert "flux" not in records and not flux.events and not flux.calls
    else:
        assert records["flux"] == ("/flux", dict(revision="flux-pin", local_files_only=True,
                                                torch_dtype=torch.bfloat16))
    assert patches == ([policy] if distributed == "fsdp" else [])
    assert (("checkpointing",) in calls) == (distributed != "fsdp")
    assert bool(events) == (distributed != "fsdp")


@pytest.mark.parametrize("references", ["omitted", "null"])
def test_fixed_loader_never_imports_or_acquires_flux(monkeypatch, references):
    import builtins

    monkeypatch.setattr(diffusers, "__version__", "0.33.1")
    c = config()
    c.model.options["reference_mode"] = "fixed_images"
    for key in ("reference_checkpoint", "reference_revision"):
        if references == "omitted":
            c.model.options.pop(key)
        else:
            c.model.options[key] = None
    adapter = SimpleNamespace(vae=object())
    calls = []
    pipe = SimpleNamespace(set_progress_bar_config=lambda **kw: calls.append(kw))
    monkeypatch.setattr(assets, "load_adapter", lambda c, device: adapter)

    def components(c, *, vae):
        assert vae is adapter.vae
        return pipe

    monkeypatch.setattr(assets, "load_components", components)
    original = builtins.__import__

    def guard(name, globals=None, locals=None, fromlist=(), level=0):
        assert not (name == "diffusers" and "FluxPipeline" in (fromlist or ()))
        return original(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guard)
    assert assets.load_models(c, "cpu") == (adapter, pipe, None)
    assert calls == [{"disable": True}]


def test_loader_rejects_invalid_reference_mode_before_loading(monkeypatch):
    monkeypatch.setattr(diffusers, "__version__", "0.33.1")
    c = config()
    c.model.options["reference_mode"] = "fixed_image"
    monkeypatch.setattr(assets, "load_adapter", lambda *args: pytest.fail("unexpected weight load"))
    with pytest.raises(ValueError, match="reference_mode"):
        assets.load_models(c, "cpu")


def test_fsdp_dtype_fix_bound_instance_and_empty_parameter_iterator(monkeypatch):
    monkeypatch.setattr(diffusers, "__version__", "0.33.1")

    def legacy_forward(self, timestep, text, image=None):
        timestep = self.timesteps_proj(timestep)
        timestep = timestep.to(next(self.time_embedder.parameters()).dtype)
        temb = self.time_embedder(timestep).type_as(text)
        return temb, self.time_proj(self.act_fn(temb)), self.text_embedder(text), (
            self.image_embedder(image) if image is not None else None)

    cls = type("WanTimeTextImageEmbedding", (torch.nn.Module,), {
        "__module__": "diffusers.models.transformers.transformer_wan", "forward": legacy_forward,
    })

    def embedding():
        result = cls()
        result.timesteps_proj = torch.nn.Identity()
        result.time_embedder = torch.nn.Linear(2, 2)
        result.time_proj = torch.nn.Linear(2, 2)
        result.text_embedder = torch.nn.Linear(2, 2)
        result.image_embedder = torch.nn.Linear(2, 2)
        result.act_fn = torch.nn.SiLU()
        return result

    first, second = embedding(), embedding()
    args = (torch.ones(1, 2), torch.ones(1, 2), torch.ones(1, 2))
    before = first(*args)
    model = SimpleNamespace(condition_embedder=first)
    assert assets.stabilize_wan_time_embedder_dtype_lookup(model)
    assert not assets.stabilize_wan_time_embedder_dtype_lookup(model)
    assert cls.forward is legacy_forward and second.forward.__func__ is legacy_forward
    assert first.forward.__self__ is first
    monkeypatch.setattr(first.time_embedder, "parameters", lambda: iter(()))
    for actual, expected in zip(first(*args), before):
        torch.testing.assert_close(actual, expected)
    assert first(*args[:2])[-1] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this test host")
def test_selected_cuda_rng_is_restored_on_failure():
    before = torch.cuda.get_rng_state(0).clone()
    with pytest.raises(RuntimeError):
        with assets.isolated_rng(88, "cuda:0"):
            torch.rand(2, device="cuda:0")
            raise RuntimeError("failure")
    assert torch.equal(before, torch.cuda.get_rng_state(0))


@pytest.mark.parametrize("blocks", [30, 40])  # Wan2.1 T2V 1.3B and 14B depths
def test_compile_raises_both_dynamo_cache_limits_for_model_depth(monkeypatch, blocks):
    """Every block shares one forward code object, so both limits must cover the model.

    Raising only cache_size_limit leaves the accumulated limit at its default
    256, which 14B's 40 blocks exceed once grad-enabled variants appear.
    """
    config = torch._dynamo.config
    monkeypatch.setattr(config, "cache_size_limit", 8)
    monkeypatch.setattr(config, "accumulated_cache_size_limit", 256)
    compiled = []
    monkeypatch.setattr(assets.torch, "compile", lambda fn, **kwargs: compiled.append(fn) or fn)
    model = SimpleNamespace(blocks=[SimpleNamespace(forward=lambda: None) for _ in range(blocks)])
    assert assets.compile_blocks(model) is model
    assert len(compiled) == blocks
    assert config.cache_size_limit == 16 * blocks
    assert config.accumulated_cache_size_limit == max(256, 16 * blocks)
    # An already larger limit is never lowered.
    monkeypatch.setattr(config, "cache_size_limit", 16 * blocks + 1)
    monkeypatch.setattr(config, "accumulated_cache_size_limit", 16 * blocks + 1)
    assets.compile_blocks(model)
    assert config.cache_size_limit == config.accumulated_cache_size_limit == 16 * blocks + 1


def test_causal_load_adapter_reports_causal_errors_and_rejects_anyflow_checkpoint(monkeypatch):
    from visual_rl.models.wan_causal_transformer import CausalWanTransformer3DModel

    monkeypatch.setattr(diffusers, "__version__", "0.33.1")
    c = config("fsdp")
    c.model.name = "wan_causal"

    monkeypatch.setattr(diffusers.WanTransformer3DModel, "load_config",
                        lambda path, **kwargs: {"_class_name": "AnyFlowTransformer3DModel"})
    with pytest.raises(ValueError, match="Causal Wan cannot load an AnyFlow checkpoint"):
        assets.load_adapter(c, "cpu")

    monkeypatch.setattr(diffusers.WanTransformer3DModel, "load_config",
                        lambda path, **kwargs: {"_class_name": "CausalWanTransformer3DModel"})
    monkeypatch.setattr(CausalWanTransformer3DModel, "from_pretrained",
                        lambda path, **kwargs: (Weight("policy", []), {"missing_keys": ["blocks.0.weight"]}))
    with pytest.raises(ValueError, match="Causal Wan checkpoint did not load strictly"):
        assets.load_adapter(c, "cpu")
