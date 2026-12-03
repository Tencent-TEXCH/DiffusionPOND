"""Shared reward scorer stubs, bundle fixtures, and GenEval/pairwise helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from visual_rl.rewards.geneval import TAGS
from visual_rl.rewards.paddle_loader import MODEL_FILES, VERSIONS
from visual_rl.rewards.scalar import FixedNormalization, weighted_score


class Processor:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if "images" in kwargs:
            return {
                "pixel_values": torch.stack(
                    [
                        torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
                        for im in kwargs["images"]
                    ]
                )
            }
        return {"input_ids": torch.tensor([[int(p), 1] for p in kwargs["text"]])}


@pytest.fixture
def bundle(tmp_path):
    files = {}
    for name in MODEL_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {
        "schema_version": 1,
        "versions": VERSIONS,
        "ocr_version": "PP-OCRv4",
        "files": files,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(document))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


class CompositeScorer(torch.nn.Module):
    def __init__(self, name, multiplier):
        super().__init__()
        self.name, self.multiplier = name, multiplier
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def forward(self, images, prompts, *, microbatch):
        assert not self.training and not torch.is_grad_enabled()
        self.calls.append((tuple(prompts), microbatch))
        values = images[:, 0, 0, 0] * self.multiplier * self.scale
        return weighted_score(
            {self.name: values},
            {self.name: 1.0},
            space="fixed_normalized",
            normalization={self.name: FixedNormalization(50.0, 100.0, "child-not-used")},
        )


def composite_config(normalization="fixed"):
    def component(aesthetic=False):
        options = {
            "processor": "processor",
            "processor_revision": "processor-rev",
            "microbatch": 2,
            "local_files_only": True,
        }
        if aesthetic:
            options.update(head_path="head.pth", head_sha256="a" * 64)
        return {"checkpoint": "model", "revision": "model-rev", "options": options}

    return {
        "name": "composite",
        "normalization": normalization,
        "weights": {"pickscore": 2.0, "aesthetic": 3.0},
        "options": {
            "microbatch": 4,
            "components": {"pickscore": component(), "aesthetic": component(True)},
            "fixed_statistics": {
                "pickscore": {"mean": 1.0, "std": 26.0, "source": "test"},
                "aesthetic": {"mean": -2.0, "std": 3.0, "source": "test"},
            },
        },
    }


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixel_score(encoded):
    with Image.open(BytesIO(encoded)) as image:
        assert image.format == "JPEG" and image.mode == "RGB" and image.size == (4, 4)
        return -2.0 + float(np.asarray(image).mean()) / 255.0


class JPEGEngine:
    def __init__(self, rows):
        self.expected = {row["prompt"]: row["metadata"] for row in rows}
        self.calls = []
        self.closed = 0

    def __call__(self, images, metadata, *, only_strict):
        assert not torch.is_grad_enabled()
        assert 0 < len(images) == len(metadata) <= 2
        assert all(isinstance(image, bytes) for image in images)
        assert metadata == [self.expected[row["prompt"]] for row in metadata]
        dense = [pixel_score(image) for image in images]
        strict = [float(row["tag"] == "colors") for row in metadata]
        ordinary = [0.0 if only_strict else 1.0 - value for value in strict]
        grouped = {
            tag: [
                value if row["tag"] == tag else -10.0
                for value, row in zip(ordinary, metadata, strict=True)
            ]
            for tag in TAGS
        }
        grouped_strict = {
            tag: [
                value if row["tag"] == tag else -10.0
                for value, row in zip(strict, metadata, strict=True)
            ]
            for tag in TAGS
        }
        reply = dense, ordinary, strict, grouped, grouped_strict
        self.calls.append((list(images), copy.deepcopy(metadata), only_strict, reply))
        return reply

    def close(self):
        self.closed += 1


def geneval_config(tmp_path):
    from fixtures.sd3 import config_file

    path = config_file(tmp_path)
    config = yaml.safe_load(path.read_text())
    dataset = Path(config["data"]["manifest"])
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    for index, row in enumerate(rows):
        row["metadata"] = {
            "prompt": row["prompt"],
            "tag": "single_object" if index < 3 else "colors",
            "include": [{"class": "cat", "count": 1}],
        }
    config["data"]["sha256"] = write_rows(dataset, rows)
    validation = tmp_path / "validation.jsonl"
    config["evaluation"]["manifest"] = str(validation)
    config["evaluation"]["manifest_sha256"] = write_rows(validation, rows)
    bundle_path = tmp_path / "reward-manifest.json"
    bundle_path.write_text(json.dumps({"fixture": "injected JPEG engine"}))
    config["reward"] = {
        "name": "geneval",
        "checkpoint": str(bundle_path),
        "revision": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        "normalization": "raw",
        "weights": {"geneval": 1.0},
        "options": {
            "worker_python": sys.executable,
            "detector_microbatch": 1,
            "color_workers": 0,
            "microbatch": 2,
        },
    }
    path.write_text(yaml.safe_dump(config))
    return path, config, rows


def pairwise_scores(values):
    values = torch.as_tensor(values, dtype=torch.float32)
    raw = {"VQ": values, "MQ": values * 0.4, "TA": values * 0.2}
    return weighted_score(
        raw,
        {"VQ": 1.0, "MQ": 0.0, "TA": 0.0},
        space="fixed_normalized",
        normalization={key: FixedNormalization(0.0, 1.0, "test") for key in raw},
    )
