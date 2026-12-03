"""Shared Hunyuan video runner stubs, config builder, CLI harness, and FSDP worker."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml
from fixtures.common import assert_tree_equal
from torch import nn

from visual_rl.backends import hunyuan
from visual_rl.evaluation.manifest import EvaluationManifest, audit_manifest, file_sha256
from visual_rl.models.hunyuan import HunyuanVideoAdapter
from visual_rl.models.hunyuan_assets import NATIVE_REVISION
from visual_rl.rewards.scalar import FixedNormalization, weighted_score
from visual_rl.train import main


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.config = SimpleNamespace(in_channels=16, out_channels=16)

    def forward(self, hidden_states, encoder_hidden_states, timestep, guidance, **kwargs):
        assert guidance.item() == torch.tensor(6018.0, dtype=torch.bfloat16).item()
        assert timestep.dtype == torch.int64
        return (hidden_states * self.scale + encoder_hidden_states.mean() * 0.001,)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(1.0))
        self.config = SimpleNamespace(scaling_factor=0.476986, latent_channels=16)

    def decode(self, latents, **kwargs):
        return (
            F.interpolate(
                latents[:, :3],
                size=((latents.shape[2] - 1) * 4 + 1, latents.shape[3] * 8, latents.shape[4] * 8),
            ).tanh(),
        )


class Scorer(nn.Module):
    def score_paths(self, paths, prompts):
        values = []
        for path in paths:
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, check=True, timeout=10,
            ).stdout
            values.append(sum(raw) / len(raw) / 255)
        x = torch.tensor(values)
        return weighted_score(
            {"VQ": x, "MQ": x * 0.5, "TA": x * 0.25},
            {"VQ": 0.2, "MQ": 0.1, "TA": 0.7},
            space="raw",
        )


class ReFLScorer(Scorer):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(1, 1, bias=False).requires_grad_(False)
        self.model.weight.data.fill_(1)
        self.weights = {"VQ": 0.2, "MQ": 0.1, "TA": 0.7}
        self.normalization = {key: FixedNormalization(0.0, 1.0, "test") for key in self.weights}

    def forward(self, inputs):
        inputs.validate()
        x = self.model(((inputs.frames.float() + 1) * 0.5).flatten(1).mean(1, keepdim=True)).flatten()
        return weighted_score(
            {"VQ": x, "MQ": x * 0.5, "TA": x * 0.25},
            self.weights, space="fixed_normalized", normalization=self.normalization,
        )

    def score_paths(self, paths, prompts):
        raw = super().score_paths(paths, prompts).raw
        return weighted_score(
            raw, self.weights, space="fixed_normalized", normalization=self.normalization
        )


class PairwiseScorer(Scorer):
    def score_paths(self, paths, prompts):
        raw = super().score_paths(paths, prompts).raw
        return weighted_score(
            raw, {"VQ": 1.0, "MQ": 0.0, "TA": 0.0}, space="fixed_normalized",
            normalization={key: FixedNormalization(0.0, 1.0, "test") for key in raw},
        )


def components(c, device):
    scorer = (
        ReFLScorer() if c.algorithm.name == "refl"
        else PairwiseScorer() if "pairwise" in c.algorithm.options
        else Scorer()
    )
    return hunyuan.Components(HunyuanVideoAdapter(Transformer(), VAE()).to(device).eval(), scorer)


def config_file(tmp_path, algorithm="diffusionart"):
    from safetensors.torch import save_file

    records = []
    for i in range(2):
        text = f"scene {i}"
        tensor = tmp_path / f"embedding-{i}.safetensors"
        save_file(
            {"prompt_embeds": torch.ones(5, 4) * i, "attention_mask": torch.ones(4)},
            str(tensor),
            metadata={
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "native_revision": NATIVE_REVISION,
            },
        )
        records.append({
            "sample_id": str(i), "prompt": text,
            "metadata": {"hunyuan_conditioning": {"path": tensor.name, "sha256": file_sha256(tensor)}},
        })
    manifest = tmp_path / "prompts.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    c = {
        "name": "tiny-hunyuan-art", "task": "t2v", "seed": 42,
        "algorithm": {"name": "diffusionart", "options": {"covariance": {}, "loss": {}, "restore_zero_signal": False}},
        "model": {
            "name": "hunyuan_public", "checkpoint": "injected", "revision": "test",
            "options": {
                "native_root": "injected", "finetune": {"mode": "full"},
                "gradient_checkpointing": False, "ffmpeg": "ffmpeg", "ffprobe": "ffprobe",
                "allow_tf32": False,
            },
        },
        "reward": {
            "name": "video_reward", "checkpoint": "injected", "revision": "test",
            "normalization": "raw", "weights": {"VQ": 0.2, "MQ": 0.1, "TA": 0.7},
            "options": {"backbone": "injected"},
        },
        "data": {"manifest": str(manifest), "sha256": file_sha256(manifest), "shuffle": True},
        "sampling": {
            "steps": 4, "prompts_per_rollout": 1, "samples_per_prompt": 2, "microbatch": 2,
            "height": 16, "width": 16, "frames": 5, "fps": 8, "guidance_scale": 1,
            "options": {"shift": 5.0, "train_timestep_count": 2, "train_timestep_pool": [0, 1, 2]},
        },
        "training": {"max_updates": 4, "microbatch": 1, "learning_rate": 0.001, "precision": "bf16"},
        "evaluation": {
            "every_updates": 2, "sampling_steps": 5, "fps": 8, "reward_fps": 4,
            "manifest": str(manifest), "manifest_sha256": file_sha256(manifest),
            "seed": 312, "height": 32, "width": 16,
        },
        "runtime": {
            "output_dir": str(tmp_path / "run"), "device": "cpu",
            "distributed": "none", "checkpoint_every": 2,
        },
    }
    if algorithm == "pairwise":
        c["algorithm"]["options"].update(
            restore_zero_signal=True, covariance={"zero_signal_mode": "historical"}
        )
        c["algorithm"]["options"]["pairwise"] = {"seed": 42}
        c["reward"].update(normalization="fixed", weights={"VQ": 1.0, "MQ": 0.0, "TA": 0.0})
    elif algorithm == "refl":
        c["algorithm"] = {"name": "refl", "options": {"reward_loss_scale": 1.0}}
        c["sampling"]["samples_per_prompt"] = 1
        c["sampling"]["options"].update(train_timestep_pool=[3], train_timestep_count=1)
        c["reward"]["normalization"] = "fixed"
    elif algorithm == "diffusionnft":
        c["algorithm"] = {
            "name": algorithm,
            "options": {
                "old_policy": {"mode": "slow-ema", "rate": 0.1, "maximum": 0.6},
                "advantage_epsilon": 1e-4,
                "loss": {"nft_beta": 1.0, "adv_clip_max": 5.0, "adv_mode": "all"},
            },
        }
        c["sampling"]["options"]["train_timestep_pool"] = [0, 1, 2, 3]
    elif algorithm != "diffusionart":
        c["algorithm"] = {
            "name": algorithm,
            "options": {
                "advantage_epsilon": 1e-4 if algorithm == "flow_grpo_fast" else 1e-8,
                "loss": {
                    "ratio_clip": 1e-5 if algorithm == "flow_grpo_fast" else 1e-4,
                    "advantage_clip": 5.0,
                },
            },
        }
        c["sampling"]["options"]["noise_level"] = 0.8 if algorithm == "flow_grpo_fast" else 0.25
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(c))
    return path


def run_native_video_cli_test(tmp_path, monkeypatch, algorithm, *, config_fn=config_file):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("native video integration requires FFmpeg and ffprobe")
    torch.set_num_threads(1)
    path = config_fn(tmp_path, algorithm)
    monkeypatch.setattr(hunyuan, "load_components", components)
    assert main(["--config", str(path)]) == 0
    root = tmp_path / "run"
    checkpoint = json.loads((root / "checkpoints/latest.json").read_text())
    expected = torch.load(root / "checkpoints" / checkpoint["file"], weights_only=True)
    manifests = list(root.glob("evaluation/*/*/manifest.json"))
    assert len(manifests) == 3
    for file in manifests:
        manifest = EvaluationManifest.from_json(file.read_text())
        assert audit_manifest(manifest, media_root=root).complete
        assert [s.seed for s in manifest.samples] == [312, 313]
        assert all(s.fps == 8 and s.framecount == 5 for s in manifest.samples)
        assert not (file.parent / "index.html").exists()
        assert (file.parent / "summary.json").is_file()
    status = json.loads((root / "status.json").read_text())
    assert status["optimizer_steps"] == 4
    assert not list(root.glob(".train-media-*"))
    assert not (root / "train-media").exists()
    assert status["completed_rollouts"] == (4 if algorithm in ("diffusionnft", "refl") else 2)
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [row["train/optimizer_step"] for row in metrics] == [1, 2, 3, 4]
    assert all(row["cost/elapsed_gpu_hours"] == 0 for row in metrics)
    if algorithm == "diffusionnft":
        assert [row["nft/old_policy_decay"] for row in metrics] == pytest.approx([0.0, 0.1, 0.2, 0.3])
        assert "nft_old_policy" in expected["stateful"]
    if algorithm == "refl":
        assert not any(key.startswith("train/refl/update_") for row in metrics for key in row)
        assert all(row["train/loss"] == pytest.approx(row["train/refl/loss"]) for row in metrics)
        assert all(row["train/grad_norm/before_clip"] > 0 for row in metrics)
    recs = {
        name: (root / name).read_bytes() for name in ("metrics.jsonl", "status.json", "cost.json")
    }
    assert main(["--config", str(path), "--resume", str(root / "checkpoints/latest.json"), "--eval-only"]) == 0
    assert recs == {name: (root / name).read_bytes() for name in recs}
    assert len(list(root.glob("evaluation/*/*/manifest.json"))) == 4
    save = hunyuan.save_checkpoint

    def stop(*args, **kwargs):
        value = save(*args, **kwargs)
        if kwargs["progress"].optimizer_steps == 2:
            raise RuntimeError("test checkpoint interruption")
        return value

    monkeypatch.setattr(hunyuan, "save_checkpoint", stop)
    interrupted = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="test checkpoint"):
        main(["--config", str(path), "--output-dir", str(interrupted)])
    monkeypatch.setattr(hunyuan, "save_checkpoint", save)
    receipt = json.loads((interrupted / "checkpoints/latest.json").read_text())["receipt"]
    assert (
        main(["--config", str(path), "--output-dir", str(interrupted), "--resume", str(interrupted / "checkpoints" / receipt)])
        == 0
    )
    actual_path = json.loads((interrupted / "checkpoints/latest.json").read_text())["file"]
    actual = torch.load(interrupted / "checkpoints" / actual_path, weights_only=True)
    assert_tree_equal(expected["model"], actual["model"])
    assert_tree_equal(expected["optimizer"], actual["optimizer"])
    assert_tree_equal(expected["stateful"], actual["stateful"])
