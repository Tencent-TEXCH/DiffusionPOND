"""Shared tiny HPSv2 scorer stubs and constants."""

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
STD = (0.26862954, 0.26130258, 0.27577711)
REVISION = "697403c78157020a1ae59d23f111aa58ced35b0a"


class Preprocess:
    def __init__(self):
        self.images = []

    def __call__(self, image):
        self.images.append(image.copy())
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        return pixels.mean(dim=(1, 2), keepdim=True)


class Tokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, prompts):
        self.calls.append(prompts)
        return torch.tensor([[int(prompt), 1] for prompt in prompts])


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))
        self.dropout = torch.nn.Dropout(0.9)
        self.calls = []
        self.strict = []

    def forward(self, pixels, tokens):
        self.calls.append((pixels.clone(), tokens.clone(), torch.is_autocast_enabled("cpu")))
        image = self.dropout(pixels.flatten(1) * self.weight)
        text = torch.stack((tokens[:, 0], tokens[:, 1], -tokens[:, 0]), dim=1).float()
        return {"image_features": torch.nn.functional.normalize(image, dim=-1),
                "text_features": torch.nn.functional.normalize(text, dim=-1),
                "logit_scale": torch.tensor(1000.0)}

    def load_state_dict(self, state_dict, strict=True):
        self.strict.append(strict)
        return super().load_state_dict(state_dict, strict=strict)


def make_scorer():
    return HPSv2Score(TinyModel(), Preprocess(), Tokenizer())


