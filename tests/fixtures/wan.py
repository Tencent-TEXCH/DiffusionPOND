"""Shared Wan I2V, Wan T2V, fixed-reference, and zero-signal test fixtures."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
import yaml
from fixtures.image_ddp import ddp_configured
from fixtures.sd3 import config_file as sd3_config_file
from fixtures.video import (
    VAE,
    ReFLScorer as BaseReFLScorer,
    Scorer as BaseScorer,
    config_file as hunyuan_config_file,
)
from PIL import Image
from torch import nn

from visual_rl.backends import wan, wan_t2v
from visual_rl.config import load_config
from visual_rl.evaluation.manifest import file_sha256
from visual_rl.models import wan_assets as assets
from visual_rl.models.wan import (
    WanI2VAdapter,
    WanI2VConditioning,
    WanI2VConfig,
    WanT2VAdapter,
    first_frame_condition,
)
from visual_rl.rewards.scalar import weighted_score


class WanI2VTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.config = SimpleNamespace(in_channels=36, out_channels=16, image_dim=4)

    def forward(
        self, hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image, **kwargs
    ):
        assert timestep.is_floating_point()
        assert hidden_states.shape[1] == 36
        assert len(encoder_hidden_states) == len(hidden_states)
        offset = encoder_hidden_states.flatten(1).mean(1).reshape(-1, 1, 1, 1, 1)
        return (hidden_states[:, :16] * self.scale + offset * 0.001,)


class WanScorer(BaseScorer):
    def score_paths(self, paths, prompts):
        return weighted_score(
            super().score_paths(paths, prompts).raw,
            {"VQ": 0.5, "MQ": 0.5, "TA": 0.0},
            space="raw",
        )


class WanReFLScorer(BaseReFLScorer):
    def __init__(self):
        super().__init__()
        self.weights = {"VQ": 0.5, "MQ": 0.5, "TA": 0.0}


def wan_components(c, device):
    vae = VAE()
    vae.config = SimpleNamespace(z_dim=16, latents_mean=(0.1,) * 16, latents_std=(0.5,) * 16)
    adapter = WanI2VAdapter(
        WanI2VTransformer(), vae, WanI2VConfig((0.1,) * 16, (0.5,) * 16, cfg_scale=None)
    ).to(device).eval()
    scorer = WanReFLScorer() if c.algorithm.name == "refl" else WanScorer()
    decoder = (
        (lambda raw: adapter.vae.decode(raw, return_dict=False)[0])
        if c.algorithm.name == "refl"
        else None
    )
    return wan.Components(adapter, scorer, None, None, decoder)


def reference(flux, prompt, *, height, width, device, seed):
    return Image.new("RGB", (width, height), (seed % 256, 40, 80))


def condition(pipe, prompt, image, *, height, width, frames, device, seed, cfg):
    assert not cfg
    value = sum(image.getpixel((0, 0))) / 255
    image_latents = torch.full((1, 16, (frames - 1) // 4 + 1, height // 8, width // 8), value)
    return WanI2VConditioning(
        torch.full((1, 4, 4), value), torch.ones(1, 3, 4), first_frame_condition(image_latents)
    )


def install_wan_components():
    wan.load_components = wan_components
    assets.generate_reference = reference
    assets.condition_image = condition


def wan_config_file(tmp_path, algorithm="diffusionart"):
    path = hunyuan_config_file(tmp_path, algorithm)
    c = yaml.safe_load(path.read_text())
    c.update(name="tiny-wan", task="i2v")
    c["model"]["name"] = "wan_i2v_distilled"
    c["model"]["options"].update({key: "injected" for key in wan.ASSET_KEYS})
    c["reward"]["weights"] = {"VQ": 0.5, "MQ": 0.5, "TA": 0.0}
    count = (
        4 if algorithm == "diffusionnft"
        else 1 if algorithm in ("flow_grpo_fast", "refl")
        else 3
    )
    c["sampling"]["options"].update(
        train_timestep_count=count,
        train_timestep_pool=(
            [3] if algorithm == "refl" else list(range(4 if algorithm == "diffusionnft" else 3))
        ),
    )
    evaluation = tmp_path / "wan-eval.jsonl"
    rows = []
    for i in range(2):
        image = tmp_path / f"reference-{i}.png"
        Image.new("RGB", (16, 16), (i * 50, 80, 30)).save(image)
        rows.append({
            "sample_id": str(i), "prompt": f"scene {i}",
            "image": image.name, "image_sha256": file_sha256(image),
        })
    evaluation.write_text("".join(json.dumps(row) + "\n" for row in rows))
    c["evaluation"].update(
        sampling_steps=4, height=16, width=16,
        manifest=str(evaluation), manifest_sha256=file_sha256(evaluation),
    )
    path.write_text(yaml.safe_dump(c))
    return path


def fixed_config(tmp_path, algorithm="diffusionart", references="omitted"):
    path = wan_config_file(tmp_path, algorithm)
    values = yaml.safe_load(path.read_text())
    options = values["model"]["options"]
    options["reference_mode"] = "fixed_images"
    for key in wan.ASSET_KEYS[2:]:
        if references == "omitted":
            options.pop(key, None)
        elif references == "null":
            options[key] = None
    records = []
    for index in range(2):
        image = tmp_path / f"train-{index}.jpg"
        pixels = Image.new("RGB", (16, 16))
        pixels.putdata([(i % 256, index * 60 + i % 100, (i * 17) % 256) for i in range(256)])
        pixels.save(image, format="JPEG")
        records.append(dict(
            sample_id=str(index), prompt=f"scene {index}",
            image=image.name, image_sha256=file_sha256(image),
        ))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    values["data"].update(manifest=str(manifest), sha256=file_sha256(manifest))
    if algorithm != "refl":
        values["sampling"]["samples_per_prompt"] = 8
    path.write_text(yaml.safe_dump(values))
    return load_config(path)


def prediction_spy(monkeypatch):
    calls, selected = [], []

    def encode(pipe, prompt, image, **kwargs):
        calls.append((prompt, image.tobytes(), kwargs.copy()))
        return condition(pipe, prompt, image, **kwargs)

    def predict(state, times, conditioning):
        selected.append(conditioning)
        return state

    monkeypatch.setattr(assets, "condition_image", encode)
    parts = SimpleNamespace(
        pipe=object(), flux=object(), adapter=SimpleNamespace(predict_velocity=predict)
    )
    return parts, calls, selected


class WanT2VTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.config = SimpleNamespace(in_channels=16, out_channels=16, image_dim=None)

    def forward(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
        assert "encoder_hidden_states_image" not in kwargs and hidden_states.shape[1] == 16
        assert hidden_states.dtype == timestep.dtype == torch.float32
        assert len(encoder_hidden_states) == len(hidden_states)
        offset = encoder_hidden_states.flatten(1).mean(1).reshape(-1, 1, 1, 1, 1)
        return (hidden_states * self.scale + offset * 0.001,)


def wan_t2v_components(c, device):
    vae = VAE()
    vae.config = SimpleNamespace(z_dim=16, latents_mean=(0.1,) * 16, latents_std=(0.5,) * 16)
    adapter = WanT2VAdapter(
        WanT2VTransformer(), vae, WanI2VConfig((0.1,) * 16, (0.5,) * 16, cfg_scale=None)
    ).to(device).eval()
    parts = wan_t2v.Components(
        adapter, WanReFLScorer() if c.algorithm.name == "refl" else WanScorer(), None
    )
    if c.algorithm.name == "refl":
        parts.refl_decode = lambda raw: adapter.vae.decode(raw, return_dict=False)[0]
    return parts


def wan_t2v_encode(pipe, prompts, *, device):
    return torch.stack([torch.full((4, 4), float(len(text))) for text in prompts])


def wan_t2v_config_file(tmp_path, algorithm="diffusionnft"):
    path = hunyuan_config_file(tmp_path, algorithm)
    c = yaml.safe_load(path.read_text())
    c.update(name="tiny-wan-t2v")
    c["model"]["name"] = "wan_t2v"
    c["model"]["options"].update(base_checkpoint="injected", base_revision=None)
    c["reward"]["weights"] = {"VQ": 0.5, "MQ": 0.5, "TA": 0.0}
    c["sampling"]["options"].update(
        train_timestep_count=(
            4 if algorithm == "diffusionnft" else 3 if algorithm == "diffusionart" else 1
        ),
        train_timestep_pool=list(range(4 if algorithm == "diffusionnft" else 3)),
    )
    if algorithm == "refl":
        c["sampling"]["options"]["train_timestep_pool"] = [3]
    c["evaluation"]["sampling_steps"] = 4
    path.write_text(yaml.safe_dump(c))
    return path


def zero_signal_configured(tmp_path, family, distributed):
    if family == "flux":
        path = ddp_configured(tmp_path, "diffusionart", "flux", "bf16")
    elif family == "wan":
        path = wan_config_file(tmp_path)
    elif family == "image":
        path = sd3_config_file(tmp_path)
    else:
        path = hunyuan_config_file(tmp_path)
    values = yaml.safe_load(path.read_text())
    values["runtime"]["distributed"] = distributed
    values["evaluation"]["every_updates"] = 0
    values["evaluation"].pop("manifest")
    values["evaluation"].pop("manifest_sha256")
    values["sampling"]["prompts_per_rollout"] = 2
    path.write_text(yaml.safe_dump(values))
    return path
