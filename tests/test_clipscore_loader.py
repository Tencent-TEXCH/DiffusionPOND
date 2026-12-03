"""Offline CLIPScore from_pretrained revision routing and argument validation tests."""

from types import SimpleNamespace

import pytest
import torch

from visual_rl.rewards.clipscore import CLIPScore
from visual_rl.rewards.scalar import ScoreResult

T = pytest.importorskip("torchvision.transforms")
Image = pytest.importorskip("PIL.Image")


from fixtures.clipscore import CaptureModel, ImageConfig, Processor

@pytest.mark.parametrize("local_files_only", [True, False])
def test_loader_offline_revision_routing_and_pil_config(monkeypatch, local_files_only):
    transformers = pytest.importorskip("transformers")
    processor, image_config, calls = Processor(), ImageConfig(), []

    def loader(name, result):
        def load(path, **kwargs):
            calls.append((name, path, kwargs))
            return result

        return load

    image_class = getattr(transformers, "CLIPImageProcessorPil", None)
    if image_class is None:
        image_class = transformers.CLIPImageProcessor
    monkeypatch.setattr(
        transformers.CLIPProcessor, "from_pretrained", loader("processor", processor)
    )
    monkeypatch.setattr(image_class, "from_pretrained", loader("image", image_config))
    monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", loader("model", CaptureModel()))
    options = {} if local_files_only else {"local_files_only": False}
    scorer = CLIPScore.from_pretrained(
        model_path="weights",
        processor_path="processor",
        model_revision="model-sha",
        processor_revision="processor-sha",
        space="fixed_normalized",
        antialias=False,
        **options,
    )
    assert calls == [
        (
            "processor",
            "processor",
            {"revision": "processor-sha", "local_files_only": local_files_only},
        ),
        ("image", "processor", {"revision": "processor-sha", "local_files_only": local_files_only}),
        ("model", "weights", {"revision": "model-sha", "local_files_only": local_files_only}),
    ]
    assert scorer.processor.image_processor is image_config
    assert next(scorer.model.parameters()).dtype == torch.float32
    assert next(scorer.model.parameters()).device.type == "cpu"
    assert not scorer.antialias and not scorer.model.training
    assert not scorer.model.weight.requires_grad


@pytest.mark.parametrize(
    "override",
    [
        {"model_path": ""},
        {"processor_path": None},
        {"model_revision": " "},
        {"processor_revision": 3},
        {"dtype": torch.int64},
        {"space": "probability"},
        {"local_files_only": 1},
        {"antialias": None},
    ],
)
def test_loader_invalid_arguments_before_loading(override):
    options = dict(
        model_path="weights",
        processor_path="processor",
        model_revision="model-sha",
        processor_revision="processor-sha",
        space="raw",
    )
    with pytest.raises(ValueError):
        CLIPScore.from_pretrained(**(options | override))
