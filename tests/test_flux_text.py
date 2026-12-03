"""Offline FLUX text contracts; real_flux_pipeline is reusable by runner tests."""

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


class Pipeline:
    def __init__(self):
        for suffix in ("", "_2"):
            setattr(self, "text_encoder" + suffix, nn.Sequential(nn.Linear(1, 2), nn.Dropout(.8)))
            setattr(self, "tokenizer" + suffix, lambda *args, **kwargs: None)
        self.calls = []
        self.output = None
        self.transformer = nn.Linear(1, 1)
        self.vae = nn.Linear(1, 1)

    def encode_prompt(self, **kwargs):
        self.calls.append(kwargs)
        assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        assert not torch.is_autocast_enabled("cpu")
        assert all(not m.training for encoder in encoders(self) for m in encoder.modules())
        ids = torch.tensor([[sum(map(ord, item)) + 1.] for item in kwargs["prompt"]],
                           device=kwargs["device"], dtype=self.text_encoder[0].weight.dtype)
        repeats, length = kwargs["num_images_per_prompt"], kwargs["max_sequence_length"]
        tokens = self.text_encoder_2(ids)[:, None].expand(-1, length, -1)
        pooled = self.text_encoder(ids)
        self.output = (tokens.repeat_interleave(repeats, 0), pooled.repeat_interleave(repeats, 0),
                       torch.zeros(length, 3, device=ids.device, dtype=ids.dtype))
        return self.output


def helper(pipeline=None, dtype=torch.float32):
    return FluxTextEncoder(pipeline or Pipeline(), device="cpu", torch_dtype=dtype)


def test_named_fields_prompt_major_repeats_and_embedded_guidance():
    pipeline = Pipeline()
    text = helper(pipeline)
    single = text.encode(("red cube", "blue sphere"), max_sequence_length=5)
    result = text.encode(["red cube", "blue sphere"], max_sequence_length=5,
                         num_images_per_prompt=3)
    assert isinstance(result, FluxConditioning)
    for one, repeated in zip(tensors(single)[:2], tensors(result)[:2]):
        torch.testing.assert_close(repeated, one.repeat_interleave(3, 0))
    torch.testing.assert_close(result.text_ids, torch.zeros(5, 3))
    assert pipeline.calls[-1] == dict(prompt=["red cube", "blue sphere"], prompt_2=None,
                                     device=torch.device("cpu"), num_images_per_prompt=3,
                                     max_sequence_length=5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_freeze_fresh_storage_outer_contexts_and_no_cache(dtype):
    pipeline = Pipeline()
    for encoder in encoders(pipeline):
        for parameter in encoder.parameters():
            parameter.grad = torch.ones_like(parameter)
    text = helper(pipeline, dtype)
    for encoder in encoders(pipeline):
        assert not encoder.training
        assert all(not p.requires_grad and p.grad is None and p.dtype == dtype
                   and p.device.type == "cpu" for p in encoder.parameters())
    assert pipeline.transformer.training and pipeline.vae.training
    assert all(p.requires_grad and p.dtype == torch.float32
               for m in (pipeline.transformer, pipeline.vae) for p in m.parameters())
    first = text.encode("red", max_sequence_length=3)
    for encoder in encoders(pipeline):
        encoder.train().requires_grad_(True)
        for parameter in encoder.parameters():
            parameter.grad = torch.ones_like(parameter)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        second = text.encode("red", max_sequence_length=3)
    for a, b, raw in zip(tensors(first), tensors(second), pipeline.output):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert b.dtype == dtype and b.device.type == "cpu"
        assert not b.requires_grad and b.grad_fn is None and not b.is_inference()
        assert len({a.data_ptr(), b.data_ptr(), raw.data_ptr()}) == 3
    policies = [nn.Linear(value.shape[-1], 1, dtype=dtype) for value in tensors(second)]
    sum(policy(value).sum() for policy, value in zip(policies, tensors(second))).backward()
    assert all(p.weight.grad is not None for p in policies)
    assert all(p.grad is None and not p.requires_grad for e in encoders(pipeline) for p in e.parameters())
    for value in tensors(second):
        value.fill_(123)
    fresh = text.encode("red", max_sequence_length=3)
    for a, b in zip(tensors(first), tensors(fresh)):
        torch.testing.assert_close(a, b)
    changed = text.encode("blue", max_sequence_length=3)
    assert not torch.equal(changed.prompt_embeds, fresh.prompt_embeds)
    assert len(pipeline.calls) == 4


@pytest.mark.parametrize("length", [1, 128, 512])
def test_sequence_bounds(length):
    result = helper().encode("red", max_sequence_length=length)
    assert result.prompt_embeds.shape == (1, length, 2)
    assert result.text_ids.shape == (length, 3)


@pytest.mark.parametrize("prompt,options", [
    (None, {}), ("", {}), (" \t", {}), ([], {}), (["red", ""], {}),
    (["red", 2], {}), ({"red"}, {}), (iter(["red"]), {}),
    ("red", {"max_sequence_length": 0}), ("red", {"max_sequence_length": 513}),
    ("red", {"max_sequence_length": True}), ("red", {"max_sequence_length": 3.5}),
    ("red", {"num_images_per_prompt": 0}), ("red", {"num_images_per_prompt": -1}),
    ("red", {"num_images_per_prompt": True}), ("red", {"num_images_per_prompt": 1.5}),
])
def test_invalid_requests_fail_before_encoding(prompt, options):
    pipeline = Pipeline()
    text = helper(pipeline)
    with pytest.raises(ValueError):
        text.encode(prompt, **(dict(max_sequence_length=4) | options))
    assert pipeline.calls == []


@pytest.mark.parametrize("options", [{"cfg_scale": 1}, {"negative_prompt": ""},
                                     {"guidance_scale": 3.5}, {"prompt_2": "blue"}])
def test_no_cfg_negative_or_override_api(options):
    pipeline = Pipeline()
    with pytest.raises(TypeError):
        helper(pipeline).encode("red", max_sequence_length=4, **options)
    assert pipeline.calls == []


@pytest.mark.parametrize("attribute", ["encode_prompt", "text_encoder", "text_encoder_2",
                                       "tokenizer", "tokenizer_2"])
def test_incomplete_pipeline_rejected_without_partial_freeze(attribute):
    pipeline = Pipeline()
    original = encoders(pipeline)
    setattr(pipeline, attribute, None)
    with pytest.raises(ValueError):
        helper(pipeline)
    assert all(e.training and all(p.requires_grad for p in e.parameters()) for e in original)


@pytest.mark.parametrize("slot,bad", [
    (0, None), (0, torch.zeros(4, 4)), (0, torch.zeros(1, 4, 2)),
    (0, torch.zeros(4, 3, 2)), (0, torch.zeros(4, 4, 0)),
    (0, torch.zeros(4, 4, 2, dtype=torch.int64)),
    (0, torch.zeros(4, 4, 2, device="meta")),
    (0, torch.zeros(4, 4, 2).to_sparse()),
    (1, None), (1, torch.zeros(1, 2)), (1, torch.zeros(4, 2, 1)),
    (1, torch.zeros(4, 0)), (1, torch.zeros(4, 2, dtype=torch.int64)),
    (2, None), (2, torch.zeros(4, 4, 3)), (2, torch.zeros(3, 3)),
    (2, torch.zeros(4, 2)), (2, torch.ones(4, 3)),
    (2, torch.full((4, 3), float("nan"))),
    (2, torch.zeros(4, 3, dtype=torch.int64)),
])
def test_bad_pipeline_outputs_rejected(slot, bad):
    pipeline = Pipeline()
    original = pipeline.encode_prompt

    def invalid(**kwargs):
        output = list(original(**kwargs))
        output[slot] = bad
        return tuple(output)

    pipeline.encode_prompt = invalid
    name = ("prompt_embeds", "pooled_prompt_embeds", "text_ids")[slot]
    with pytest.raises(ValueError, match=name):
        helper(pipeline).encode(["red", "blue"], max_sequence_length=4, num_images_per_prompt=2)


@pytest.mark.parametrize("options", [
    {"model_id_or_path": " "}, {"model_id_or_path": None},
    {"revision": None}, {"revision": ""}, {"revision": " "}, {"revision": 42},
    {"device": None}, {"device": "invalid-device"}, {"device": "meta"},
    {"torch_dtype": None}, {"torch_dtype": "float32"}, {"torch_dtype": torch.int64},
    {"local_files_only": "false"},
])
def test_invalid_loader_options_do_not_import_or_load(monkeypatch, options):
    def fail(*args, **kwargs):
        raise AssertionError("loader must not run for invalid options")

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        FluxPipeline=SimpleNamespace(from_pretrained=fail)))
    arguments = dict(model_id_or_path="org/model", revision="pinned", device="cpu",
                     torch_dtype=torch.float32, local_files_only=False)
    with pytest.raises(ValueError):
        FluxTextEncoder.from_pretrained(**(arguments | options))


@pytest.mark.parametrize("online", [False, True])
def test_loader_text_only_strict_revision_route_and_offline_default(monkeypatch, online):
    calls = []
    pipeline = Pipeline()

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return pipeline

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        FluxPipeline=SimpleNamespace(from_pretrained=load)))
    options = {"local_files_only": False} if online else {}
    result = FluxTextEncoder.from_pretrained(
        Path("local-model"), revision="immutable-revision", device="cpu", torch_dtype=torch.float64,
        **options)
    assert result.pipeline is pipeline
    assert calls == [("local-model", dict(revision="immutable-revision", local_files_only=not online,
                                         torch_dtype=torch.float64, transformer=None, vae=None))]
    with pytest.raises(TypeError, match="revision"):
        FluxTextEncoder.from_pretrained("local-model", device="cpu", torch_dtype=torch.float32)
    assert len(calls) == 1


def test_revision_failure_is_not_retried_without_revision(monkeypatch):
    calls = []

    def load(path, **kwargs):
        calls.append(kwargs)
        raise OSError("revision not cached")

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        FluxPipeline=SimpleNamespace(from_pretrained=load)))
    with pytest.raises(OSError, match="revision not cached"):
        FluxTextEncoder.from_pretrained("org/model", revision="missing-revision",
                                       device="cpu", torch_dtype=torch.float32)
    assert len(calls) == 1 and calls[0]["revision"] == "missing-revision"


def test_optional_imports_are_lazy_in_clean_process():
    source = Path(__file__).resolve().parents[1] / "src"
    code = f"""
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('diffusers', 'transformers'):
            raise AssertionError('optional dependency imported: ' + fullname)
sys.meta_path.insert(0, Block())
import visual_rl
visual_rl.__path__.insert(0, {str(source / 'visual_rl')!r})
import visual_rl.models.flux_text as module
assert module.__file__ == {str(source / 'visual_rl/models/flux_text.py')!r}
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                            timeout=30, env=dict(os.environ, PYTHONPATH=str(source)))
    assert result.returncode == 0, result.stderr


