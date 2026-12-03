"""Shared spy modules and RNG helpers for Wan asset and conditioning tests."""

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


class Weight(torch.nn.Module):
    def __init__(self, name, events, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))
        self.name, self.events, self.active = name, events, False
        self.fail_move = False

    def to(self, device, *args, **kwargs):
        self.active = isinstance(device, torch.device)
        self.events.append((self.name, "stage" if self.active else "offload"))
        if self.active and self.fail_move:
            raise RuntimeError("transfer failure")
        # CPU spies record the requested placement without pretending to run CUDA.
        return super().to("cpu", *args, **kwargs)


def consume_rng():
    return random.random(), np.random.random(), torch.rand(3)


def rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def assert_rng_unchanged(before):
    after = rng_snapshot()
    assert before[0] == after[0]
    assert before[1][0] == after[1][0]
    np.testing.assert_array_equal(before[1][1], after[1][1])
    assert before[1][2:] == after[1][2:]
    assert torch.equal(before[2], after[2])


class PipeSpy:
    def __init__(self, fail=None):
        self.events, self.calls, self.fail = [], {}, fail
        self.text_encoder = Weight("text", self.events, torch.bfloat16)
        self.image_encoder = Weight("clip", self.events)
        self.vae = Weight("vae", self.events)
        self.vae.config = SimpleNamespace(
            latents_mean=[0.1, -0.2], latents_std=[2.0, 3.0], z_dim=2,
            temperal_downsample=[True], scale_factor_temporal=2, patch_size=None,
        )
        self.vae_scale_factor_temporal = self.vae_scale_factor_spatial = 2
        self.config = SimpleNamespace(expand_timesteps=False, boundary_ratio=None)
        self.transformer = self.transformer_2 = None
        self.video_processor = SimpleNamespace(preprocess=self.preprocess)

    def stage(self, name):
        active = [m.name for m in (self.text_encoder, self.image_encoder, self.vae) if m.active]
        assert active == [name]
        for m in (self.text_encoder, self.image_encoder, self.vae):
            assert not m.training and not m.weight.requires_grad and m.weight.grad is None
        assert not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        consume_rng()
        if self.fail == name:
            raise RuntimeError(f"{name} failure")

    def encode_prompt(self, **kwargs):
        self.stage("text")
        self.calls["text"] = kwargs
        positive = torch.ones(1, 512, 4)
        return positive, -positive if kwargs["do_classifier_free_guidance"] else None

    def encode_image(self, image, *, device):
        self.stage("clip")
        self.calls["clip"] = (image, device)
        return torch.ones(1, 5, 3)

    def preprocess(self, image, *, height, width):
        assert not any(m.active for m in (self.text_encoder, self.image_encoder, self.vae))
        self.calls["preprocess"] = (image, height, width)
        return torch.full((1, 3, height, width), 0.25)

    def prepare_latents(self, **kwargs):
        self.stage("vae")
        self.calls["vae"] = kwargs
        assert torch.count_nonzero(kwargs["latents"]) == 0
        assert "generator" not in kwargs
        shape = kwargs["latents"].shape
        encoded = torch.full(shape, 0.7)
        return kwargs["latents"], first_frame_condition(encoded, 2)


def call_condition(pipe, **overrides):
    kwargs = dict(height=8, width=8, frames=5, device="cpu", seed=123)
    kwargs.update(overrides)
    return assets.condition_image(pipe, "A moving scene", Image.new("RGB", (8, 8)), **kwargs)



class FluxSpy:
    def __init__(self, fail=False):
        self.events, self.calls, self.fail = [], [], fail
        self.components = {name: Weight(name, self.events) for name in ("flux", "text", "vae")}
        array = np.arange(16 * 32 * 3, dtype=np.uint8).reshape(16, 32, 3)
        self.image = Image.fromarray(array)

    def __call__(self, prompt, **kwargs):
        assert all(m.active and not m.weight.requires_grad for m in self.components.values())
        self.calls.append((prompt, kwargs))
        consume_rng()
        if self.fail:
            raise RuntimeError("online generation failed")
        return SimpleNamespace(images=[self.image])


