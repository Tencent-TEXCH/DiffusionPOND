"""CPU HPSv2 checkpoint loader, SHA256 verification, and vendor architecture tests."""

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

@pytest.fixture
def vendor(monkeypatch):
    api = ModuleType("hpsv2.src.open_clip")
    constants = ModuleType("hpsv2.src.open_clip.constants")
    constants.OPENAI_DATASET_MEAN, constants.OPENAI_DATASET_STD = MEAN, STD
    api.calls = []
    api.model = TinyModel()
    api.preprocess, api.tokenizer = Preprocess(), Tokenizer()

    def create(name, **kwargs):
        api.calls.append((name, kwargs))
        assert kwargs["pretrained"] is None
        return api.model, None, api.preprocess

    def tokenizer(name):
        api.calls.append(("tokenizer", name))
        return api.tokenizer

    api.create_model_and_transforms, api.get_tokenizer = create, tokenizer
    monkeypatch.setitem(sys.modules, "hpsv2.src.open_clip", api)
    monkeypatch.setitem(sys.modules, "hpsv2.src.open_clip.constants", constants)
    return api


def save_checkpoint(tmp_path, checkpoint=None):
    path = tmp_path / "HPS_v2.1_compressed.pt"
    if checkpoint is None:
        checkpoint = {"state_dict": {"weight": torch.tensor([1.0, 2.0, 3.0])}}
    torch.save(checkpoint, path)
    return dict(model_path=str(path), model_revision=REVISION, device="cpu",
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_loader_local_strict_weights_only_and_vendor_settings(tmp_path, vendor, monkeypatch):
    options = save_checkpoint(tmp_path)
    original_load = torch.load
    loads = []

    def checked_load(stream, **kwargs):
        assert stream.tell() == 0
        assert hashlib.sha256(stream.read()).hexdigest() == options["checkpoint_sha256"].lower()
        stream.seek(0)
        loads.append(kwargs)
        return original_load(stream, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    options["checkpoint_sha256"] = options["checkpoint_sha256"].upper()
    scorer = HPSv2Score.from_pretrained(**options)
    assert loads == [{"map_location": "cpu", "weights_only": True}]
    assert vendor.model.strict == [True]
    torch.testing.assert_close(scorer.model.weight, torch.tensor([1.0, 2.0, 3.0]))
    assert vendor.calls == [
        ("ViT-H-14", dict(pretrained=None, precision="amp", device="cpu", jit=False,
                         force_quick_gelu=False, force_custom_text=False,
                         force_patch_dropout=False, force_image_size=None, pretrained_image=False,
                         image_mean=MEAN, image_std=STD, light_augmentation=True, aug_cfg={},
                         output_dict=True, with_score_predictor=False, with_region_predictor=False)),
        ("tokenizer", "ViT-H-14"),
    ]
    assert scorer.model_revision == REVISION
    assert scorer.model_path == options["model_path"]
    assert scorer.checkpoint_sha256 == options["checkpoint_sha256"].lower()
    assert scorer.model.weight.dtype == torch.float32 and not scorer.model.weight.requires_grad


@pytest.mark.parametrize("key,value", [
    ("model_path", ""), ("model_path", "xswu/HPSv2"), ("model_path", None),
    ("model_revision", ""), ("model_revision", None), ("checkpoint_sha256", None),
    ("checkpoint_sha256", "0" * 63), ("checkpoint_sha256", "g" * 64),
    ("checkpoint_sha256", "0" * 64),
])
def test_loader_rejects_invalid_options_before_deserialization(tmp_path, vendor, monkeypatch,
                                                              key, value):
    options = save_checkpoint(tmp_path)
    options[key] = value
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("unexpected load"))
    with pytest.raises(ValueError):
        HPSv2Score.from_pretrained(**options)
    assert vendor.calls == []


@pytest.mark.parametrize("checkpoint", [[], {"weight": torch.ones(3)}, {"state_dict": {}},
    {"state_dict": None}, {"state_dict": {"weight": "bad"}},
    {"state_dict": {1: torch.ones(3)}},
    {"state_dict": {"weight": torch.full((3,), float("nan"))}},
    {"state_dict": {"weight": torch.full((3,), float("inf"))}},
    {"state_dict": {"weight": torch.ones(3, dtype=torch.complex64)}},
    {"state_dict": {"weight": torch.ones(3, device="meta")}},
])
def test_malformed_checkpoint_before_model_construction(tmp_path, vendor, checkpoint):
    with pytest.raises(ValueError, match="state_dict"):
        HPSv2Score.from_pretrained(**save_checkpoint(tmp_path, checkpoint))
    assert vendor.calls == []


def test_unsafe_serialized_object_is_not_loaded(tmp_path, vendor):
    options = save_checkpoint(tmp_path, {"state_dict": {"weight": object()}})
    with pytest.raises(pickle.UnpicklingError):
        HPSv2Score.from_pretrained(**options)
    assert vendor.calls == []


def test_corrupt_serialization_is_not_loaded(tmp_path, vendor):
    options = save_checkpoint(tmp_path)
    from pathlib import Path

    path = Path(options["model_path"])
    path.write_bytes(b"not a torch checkpoint")
    options["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(pickle.UnpicklingError):
        HPSv2Score.from_pretrained(**options)
    assert vendor.calls == []


@pytest.mark.parametrize("state", [{"unexpected": torch.ones(3)},
    {"weight": torch.ones(4)}, {"weight": torch.ones(3), "extra": torch.ones(1)}])
def test_partial_or_wrong_architecture_never_falls_back_to_laion(tmp_path, vendor, state):
    with pytest.raises(RuntimeError):
        HPSv2Score.from_pretrained(**save_checkpoint(tmp_path, {"state_dict": state}))
    assert vendor.model.strict == [True]
    assert len(vendor.calls) == 1 and vendor.calls[0][1]["pretrained"] is None


def test_missing_optional_vendor_only_fails_at_load(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "hpsv2.src.open_clip", None)
    make_scorer()(torch.ones(1, 3, 2, 2), ["1"], microbatch=1)
    with pytest.raises(ImportError, match="hpsv2==1.2.0"):
        HPSv2Score.from_pretrained(**save_checkpoint(tmp_path))


def test_missing_vendor_bpe_fails_before_checkpoint_read(tmp_path, monkeypatch):
    options = save_checkpoint(tmp_path)
    original_import = builtins.__import__

    def missing_bpe(name, *args, **kwargs):
        if name == "hpsv2.src.open_clip":
            raise FileNotFoundError("bpe_simple_vocab_16e6.txt.gz")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_bpe)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("unexpected load"))
    with pytest.raises(ImportError, match="asset-complete.*bpe_simple_vocab_16e6"):
        HPSv2Score.from_pretrained(**options)


def test_vendor_tiny_architecture_without_pretrained_weights(tmp_path, monkeypatch):
    pytest.importorskip("hpsv2")
    from hpsv2.src.open_clip import create_model_and_transforms, factory, get_tokenizer
    from hpsv2.src.open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

    assert OPENAI_DATASET_MEAN == MEAN and OPENAI_DATASET_STD == STD
    laion = factory.get_pretrained_cfg("ViT-H-14", "laion2B-s32B-b79K")
    assert laion["mean"] is None and laion["std"] is None
    config = factory.get_model_config("ViT-H-14")
    assert config["embed_dim"] == 1024
    assert config["vision_cfg"] == {
        "image_size": 224, "layers": 32, "width": 1280, "head_width": 80, "patch_size": 14,
    }
    assert config["text_cfg"] == {
        "context_length": 77, "vocab_size": 49408, "width": 1024, "heads": 16, "layers": 24,
    }

    tiny_config = {
        "embed_dim": 8,
        "vision_cfg": {"image_size": 28, "layers": 1, "width": 32,
                       "head_width": 16, "patch_size": 14},
        "text_cfg": {"context_length": 77, "vocab_size": 49408,
                     "width": 32, "heads": 2, "layers": 1},
    }
    monkeypatch.setitem(factory._MODEL_CONFIGS, "ViT-H-14", tiny_config)
    monkeypatch.setattr(factory, "download_pretrained",
                        lambda *args, **kwargs: pytest.fail("unexpected pretrained download"))
    model, _, preprocess = create_model_and_transforms(
        "ViT-H-14", pretrained=None, precision="amp", device="cpu", output_dict=True,
        light_augmentation=True, image_mean=None, image_std=None,
    )
    tokenizer = get_tokenizer("ViT-H-14")
    images = [Image.new("RGB", (41, 19), (100, 170, 50)),
              Image.new("RGB", (17, 39), (70, 23, 210))]
    prompts = ["a green landscape", "a blue flower"]
    model.eval()
    pixels = torch.stack([preprocess(im) for im in images])
    tokens = tokenizer(prompts)
    assert pixels.shape == (2, 3, 28, 28) and tokens.shape == (2, 77)
    with torch.no_grad():
        outputs = model(pixels, tokens)
    for key in ("image_features", "text_features"):
        torch.testing.assert_close(outputs[key].norm(dim=-1), torch.ones(2))
    reference = (outputs["image_features"] * outputs["text_features"]).sum(-1)
    options = save_checkpoint(tmp_path, {"state_dict": model.state_dict()})
    scorer = HPSv2Score.from_pretrained(**options)
    torch.testing.assert_close(torch.stack([scorer.preprocess(im) for im in images]),
                               pixels, rtol=0, atol=0)
    actual = scorer(images, prompts, microbatch=2)
    torch.testing.assert_close(actual.weighted, reference, rtol=0, atol=0)
    torch.testing.assert_close(scorer(images, prompts, microbatch=1).weighted, reference)
