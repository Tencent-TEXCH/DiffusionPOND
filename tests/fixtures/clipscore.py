"""Shared tiny CLIPScore stubs and canonical transform helpers."""

from types import SimpleNamespace

import pytest
import torch

from visual_rl.rewards.clipscore import CLIPScore
from visual_rl.rewards.scalar import ScoreResult

T = pytest.importorskip("torchvision.transforms")
Image = pytest.importorskip("PIL.Image")


class ImageConfig:
    image_mean = [0.48145466, 0.4578275, 0.40821073]
    image_std = [0.26862954, 0.26130258, 0.27577711]

    def __init__(self, **overrides):
        self.config = dict(
            size={"shortest_edge": 6},
            crop_size={"height": 4, "width": 4},
            do_resize=True,
            do_center_crop=True,
            do_normalize=True,
            resample=3,
            do_rescale=True,
            rescale_factor=1 / 255,
        )
        self.config.update(overrides)

    def to_dict(self):
        return dict(self.config)

    def __call__(self, *args, **kwargs):
        raise AssertionError("image processor must not process pixels")


class Processor:
    def __init__(self, image_processor=None):
        self.image_processor = image_processor or ImageConfig()
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        assert set(kwargs) == {"text", "padding", "truncation", "return_tensors"}
        assert kwargs["padding"] == "max_length"
        assert kwargs["truncation"] is True and kwargs["return_tensors"] == "pt"
        return tokens(kwargs["text"])


def tokens(prompts):
    # Eight is this asset's context length, not a hard-coded scorer limit of 77.
    return {
        "input_ids": torch.tensor([[1, int(p), 2, 0, 0, 0, 0, 0] for p in prompts]),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0] for _ in prompts]),
    }


def canonical_transform(config, *, antialias=True, interpolation=T.InterpolationMode.BILINEAR):
    """Independent transcription of the reference's size and transform rules."""

    def size(value):
        if isinstance(value, int):
            return (value, value)
        if "height" in value and "width" in value:
            return (value["height"], value["width"])
        return value["shortest_edge"]

    options = config.to_dict()
    return T.Compose(
        [
            T.Resize(size(options["size"]), interpolation=interpolation, antialias=antialias)
            if options["do_resize"]
            else torch.nn.Identity(),
            T.CenterCrop(size(options["crop_size"]))
            if options["do_center_crop"]
            else torch.nn.Identity(),
            T.Normalize(config.image_mean, config.image_std)
            if options["do_normalize"]
            else torch.nn.Identity(),
        ]
    )


class CaptureModel(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0, dtype=dtype))
        self.dropout = torch.nn.Dropout(0.9)
        self.pixels = []
        self.text = []

    def forward(self, *, pixel_values, input_ids, attention_mask):
        assert not self.training and not self.dropout.training
        assert not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
        assert pixel_values.dtype == self.weight.dtype
        assert input_ids.dtype == attention_mask.dtype == torch.int64
        self.pixels.append(pixel_values.detach().clone())
        self.text.append(input_ids.detach().clone())
        values = self.dropout(pixel_values).mean((1, 2, 3)) * self.weight
        logits = values[:, None] * input_ids[:, 1].to(values.dtype)[None, :]
        return SimpleNamespace(logits_per_image=logits)


