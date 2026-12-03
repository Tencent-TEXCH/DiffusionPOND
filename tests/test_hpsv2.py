"""CPU HPSv2 contract checks with tiny injected models and no weight downloads."""

import builtins
import hashlib
import pickle
import sys
from contextlib import contextmanager
from types import ModuleType

import numpy as np
import pytest
import torch
from PIL import Image

from visual_rl.rewards.composite import CompositeImageReward
from visual_rl.rewards.hpsv2 import HPSv2Score
from visual_rl.rewards.scalar import FixedNormalization, ScoreResult

MEAN = (0.48145466, 0.4578275, 0.40821073)
from fixtures.hpsv2 import MEAN, REVISION, STD, Preprocess, TinyModel, Tokenizer, make_scorer

@pytest.mark.parametrize("microbatch", [1, 2, 10])
def test_historical_score_pairing_quantization_and_microbatches(microbatch):
    scorer = make_scorer()
    images = torch.rand(5, 3, 7, 11, generator=torch.Generator().manual_seed(11))
    images.requires_grad_()
    prompts = ["3", "1", "8", "2", "4"]
    torch.nn.Sequential(scorer).train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = scorer(images, prompts, [{"id": i} for i in range(5)], microbatch=microbatch)
    pixels = (images.detach() * 255).round().clamp(0, 255).to(torch.uint8)
    image_features = torch.nn.functional.normalize(pixels.float().mean((2, 3)) / 255, dim=-1)
    text_features = torch.nn.functional.normalize(
        torch.tensor([[int(p), 1, -int(p)] for p in prompts]).float(), dim=-1
    )
    expected = (image_features * text_features).sum(-1)
    assert isinstance(result, ScoreResult)
    assert set(result.raw) == {"hpsv2"}
    torch.testing.assert_close(result.raw["hpsv2"], expected)
    torch.testing.assert_close(result.weighted, expected)
    assert result.space == "raw" and result.fixed_normalized is None
    assert result.normalization is None and result.weights == {"hpsv2": 1.0}
    assert result.weighted.device.type == "cpu" and result.weighted.dtype == torch.float32
    assert not result.weighted.requires_grad and images.grad is None
    assert not scorer.training and not scorer.model.training
    assert all(not p.requires_grad for p in scorer.parameters())
    assert all(not call[2] for call in scorer.model.calls)
    assert [p for batch in scorer.tokenizer.calls for p in batch] == prompts
    assert [len(batch) for batch in scorer.tokenizer.calls] == [
        len(prompts[i:i + microbatch]) for i in range(0, 5, microbatch)
    ]
    actual_pixels = torch.stack([
        torch.from_numpy(np.array(im)).permute(2, 0, 1) for im in scorer.preprocess.images
    ])
    torch.testing.assert_close(actual_pixels, pixels, rtol=0, atol=0)


def test_rounding_ties_and_rectangular_pil_inputs():
    scorer = make_scorer()
    images = torch.tensor([0.5, 1.5, 2.5, 3.5, 254.5, 255.0]).reshape(1, 3, 1, 2) / 255
    scorer(images, ["1"], microbatch=1)
    assert np.array(scorer.preprocess.images[0]).reshape(-1).tolist() == [0, 2, 254, 2, 4, 255]
    pil = [Image.new("RGB", (9, 3), (17, 127, 255)),
           Image.new("RGB", (3, 12), (233, 16, 83))]
    first = scorer(pil, ["2", "3"], microbatch=2)
    second = scorer(pil, ["2", "3"], microbatch=1)
    torch.testing.assert_close(first.weighted, second.weighted, rtol=0, atol=0)
    assert [im.size for im in scorer.preprocess.images[1:3]] == [(9, 3), (3, 12)]


def test_no_renormalization_logit_scale_or_early_fp32_cast(monkeypatch):
    scorer = make_scorer()
    image = torch.tensor([[2.001, 3.002, 4.004]], dtype=torch.float16)
    text = torch.tensor([[5.003, 6.002, 7.003]], dtype=torch.float16)
    monkeypatch.setattr(scorer.model, "forward", lambda *args: {
        "image_features": image, "text_features": text, "logit_scale": float("nan")
    })
    result = scorer(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)
    torch.testing.assert_close(result.weighted, (image * text).sum(-1).float(), rtol=0, atol=0)
    assert result.weighted.item() > 1
    assert not torch.equal(result.weighted, (image.float() * text.float()).sum(-1))


def test_cuda_autocast_policy_without_gpu(monkeypatch):
    scorer = make_scorer()
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda:0")))
    original_to = torch.Tensor.to

    def host_only_to(self, *args, **kwargs):
        kwargs.pop("device", None)
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", host_only_to)
    contexts = []

    @contextmanager
    def autocast(**kwargs):
        contexts.append(kwargs)
        yield

    monkeypatch.setattr(torch, "autocast", autocast)
    monkeypatch.setattr(scorer.model, "forward", lambda *args: {
        "image_features": torch.tensor([[0.6, 0.8]]),
        "text_features": torch.tensor([[0.8, 0.6]])
    })
    scorer(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)
    assert contexts == [{"device_type": "cuda", "enabled": True}]


def test_composite_owns_weights_normalization_and_microbatch():
    scorer = make_scorer()
    images = torch.rand(5, 3, 4, 7)
    prompts = ["1", "2", "3", "4", "5"]
    expected = scorer(images, prompts, microbatch=5).weighted
    scorer.tokenizer.calls.clear()
    composite = CompositeImageReward(
        {"hpsv2": scorer}, {"hpsv2": 2.0}, space="fixed_normalized",
        normalization={"hpsv2": FixedNormalization(0.1, 0.5, "test")},
        microbatches={"hpsv2": 2},
    )
    result = composite(images, prompts, microbatch=4, metadata=[None] * 5)
    torch.testing.assert_close(result.raw["hpsv2"], expected)
    torch.testing.assert_close(result.weighted, 2 * (expected - 0.1) / 0.5)
    assert [len(batch) for batch in scorer.tokenizer.calls] == [2, 2, 1]


@pytest.mark.parametrize("images", [
    None, [], ["bad"], [Image.new("L", (2, 2))], [Image.new("RGB", (0, 2))],
    torch.zeros(1, 2, 2, 2), torch.zeros(3, 2, 2), torch.zeros(0, 3, 2, 2),
    torch.zeros(1, 3, 0, 2), torch.ones(1, 3, 2, 2, dtype=torch.uint8),
    torch.full((1, 3, 2, 2), -0.1), torch.full((1, 3, 2, 2), 1.1),
    torch.full((1, 3, 2, 2), float("nan")), torch.full((1, 3, 2, 2), float("inf")),
])
def test_invalid_images(images):
    with pytest.raises(ValueError):
        make_scorer()(images, ["1"], microbatch=1)


@pytest.mark.parametrize("prompts", [None, "1", b"1", [], [""], [" "], [1], ["1", "2"]])
def test_invalid_prompts_and_lengths(prompts):
    with pytest.raises(ValueError):
        make_scorer()(torch.ones(1, 3, 2, 2), prompts, microbatch=1)


@pytest.mark.parametrize("microbatch", [0, -1, True, 1.5, None])
def test_invalid_microbatch(microbatch):
    with pytest.raises(ValueError, match="microbatch"):
        make_scorer()(torch.ones(1, 3, 2, 2), ["1"], microbatch=microbatch)


@pytest.mark.parametrize("metadata", [[], {}, "bad", [1], [None, None]])
def test_invalid_metadata(metadata):
    with pytest.raises(ValueError, match="metadata"):
        make_scorer()(torch.ones(1, 3, 2, 2), ["1"], metadata, microbatch=1)


@pytest.mark.parametrize("value", [None, torch.zeros(3), torch.zeros(1, 0),
                                      torch.zeros(2, 3), torch.ones(1, 3, dtype=torch.int64),
                                      torch.full((1, 3), float("nan")),
                                      torch.full((1, 3), float("inf"))])
@pytest.mark.parametrize("key", ["image_features", "text_features"])
def test_invalid_features(monkeypatch, value, key):
    scorer = make_scorer()
    outputs = {"image_features": torch.ones(1, 3), "text_features": torch.ones(1, 3)}
    outputs[key] = value
    monkeypatch.setattr(scorer.model, "forward", lambda *args: outputs)
    with pytest.raises(ValueError, match="features"):
        scorer(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)


@pytest.mark.parametrize("outputs", [None, (), {},
    {"image_features": torch.ones(1, 3), "text_features": torch.ones(1, 2)},
    {"image_features": torch.full((1, 3), 1e30), "text_features": torch.full((1, 3), 1e30)},
])
def test_invalid_model_outputs(monkeypatch, outputs):
    scorer = make_scorer()
    monkeypatch.setattr(scorer.model, "forward", lambda *args: outputs)
    with pytest.raises(ValueError):
        scorer(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)


@pytest.mark.parametrize("value", [None, torch.zeros(2, 2), torch.zeros(4, 2, 2),
    torch.zeros(3, 0, 2), torch.ones(3, 2, 2, dtype=torch.uint8),
    torch.full((3, 2, 2), float("nan"))])
def test_invalid_preprocess(monkeypatch, value):
    scorer = make_scorer()
    scorer.preprocess = lambda image: value
    with pytest.raises(ValueError, match="preprocess"):
        scorer(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)


@pytest.mark.parametrize("value", [None, torch.ones(2), torch.ones(2, 77, dtype=torch.int64),
                                  torch.zeros(1, 0, dtype=torch.int64), torch.ones(1, 77)])
def test_invalid_tokenizer(value):
    scorer = make_scorer()
    scorer.tokenizer = lambda prompts: value
    with pytest.raises(ValueError, match="tokenizer"):
        scorer(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)


