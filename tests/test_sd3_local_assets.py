"""Offline local real-asset SD3 CLI integration tests."""

import hashlib
import json
import socket
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from fixtures.common import assert_tree_equal
from fixtures.sd3 import config_file, payload, real_pipeline, threads, tiny_parts  # noqa: F401

from visual_rl.backends import sd3
from visual_rl.config import ConfigError, load_config
from visual_rl.evaluation import EvaluationManifest, audit_manifest
from visual_rl.models import SD3Adapter, SD3Conditioning, SD3Config
from visual_rl.registry import get_backend
from visual_rl.rewards.pickscore import PickScore
from visual_rl.train import main
from visual_rl.training.image_contracts import sd3_schedule


def test_fp16_real_asset_cli(tmp_path, monkeypatch, request):
    test_actual_local_asset_loaders_run_without_network(
        tmp_path, monkeypatch, request, "diffusionart", "pickscore", False, precision="fp16"
    )


@pytest.mark.parametrize(
    "algorithm,joint",
    [
        ("diffusionart", False),
        ("diffusionart", True),
        ("diffusionnft", False),
        ("flow_grpo", False),
        ("flow_grpo_fast", False),
        ("flow_dppo", False),
    ],
)
@pytest.mark.parametrize(
    "reward", ["pickscore", "aesthetic", "composite", "clipscore", "composite_clip"]
)
def test_actual_local_asset_loaders_run_without_network(
    tmp_path, monkeypatch, request, algorithm, reward, joint, precision="fp32"
):
    if reward in ("clipscore", "composite_clip"):
        pytest.importorskip("torchvision")
    pipeline = request.getfixturevalue("real_pipeline")
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def no_network(*args, **kwargs):
        raise AssertionError("local-asset run must not use network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    pipeline.register_modules(
        transformer=diffusers.SD3Transformer2DModel(
            sample_size=4,
            patch_size=2,
            in_channels=2,
            out_channels=2,
            num_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=24,
            caption_projection_dim=16,
            pooled_projection_dim=10,
            pos_embed_max_size=4,
        ),
        vae=diffusers.AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(8,),
            layers_per_block=1,
            latent_channels=2,
            norm_num_groups=4,
            sample_size=4,
            scaling_factor=2.0,
            shift_factor=0.25,
        ),
    )
    base = tmp_path / "sd3-asset"
    pipeline.save_pretrained(base, safe_serialization=True)
    rm = tmp_path / "reward-asset"
    model = transformers.CLIPModel(
        transformers.CLIPConfig(
            projection_dim=4 if reward in ("pickscore", "clipscore") else 768,
            text_config=dict(
                vocab_size=8,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=77,
                bos_token_id=0,
                eos_token_id=1,
            ),
            vision_config=dict(
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=4,
                patch_size=2,
            ),
        )
    )
    model.save_pretrained(rm)
    vocab = {
        "<|startoftext|>": 0,
        "<|endoftext|>": 1,
        "2</w>": 2,
        "3</w>": 3,
        "4</w>": 4,
        "5</w>": 5,
    }
    import inspect

    if "vocab" in inspect.signature(transformers.CLIPTokenizer).parameters:
        tokenizer = transformers.CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77)
    else:
        (rm / "vocab.json").write_text(json.dumps(vocab))
        (rm / "merges.txt").write_text("#version: 0.2\n")
        tokenizer = transformers.CLIPTokenizer(
            vocab_file=str(rm / "vocab.json"),
            merges_file=str(rm / "merges.txt"),
            model_max_length=77,
        )
    image_cls = getattr(transformers, "CLIPImageProcessorPil", None)
    if image_cls is None:
        image_cls = transformers.CLIPImageProcessor
    processor = transformers.CLIPProcessor(
        tokenizer=tokenizer,
        image_processor=image_cls(size={"shortest_edge": 4}, crop_size={"height": 4, "width": 4}),
    )
    processor.save_pretrained(rm)
    path = config_file(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["training"]["precision"] = precision
    config["model"]["checkpoint"] = str(base)
    config["reward"]["checkpoint"] = str(rm)
    config["reward"]["options"]["processor"] = str(rm)
    if reward == "clipscore":
        config["reward"]["name"] = "clipscore"
        config["reward"]["weights"] = {"clipscore": 1.0}
        config["reward"]["options"]["antialias"] = True
    if reward in ("aesthetic", "composite", "composite_clip"):
        from visual_rl.rewards.aesthetic import AestheticMLP

        head = tmp_path / "aesthetic-head.pth"
        torch.save(AestheticMLP().state_dict(), head)
        config["reward"]["name"] = "aesthetic"
        config["reward"]["normalization"] = "raw"
        config["reward"]["weights"] = {"aesthetic": 1.0}
        config["reward"]["options"].update(
            head_path=str(head), head_sha256=hashlib.sha256(head.read_bytes()).hexdigest()
        )
        if reward.startswith("composite"):
            aesthetic = {
                key: config["reward"][key] for key in ("checkpoint", "revision", "options")
            }
            pickscore = dict(aesthetic)
            pickscore["options"] = {
                key: value
                for key, value in aesthetic["options"].items()
                if key not in ("head_path", "head_sha256")
            }
            config["reward"] = {
                "name": "composite",
                "normalization": "fixed",
                "weights": {"aesthetic": 3.0, "pickscore": 2.0},
                "options": {
                    "microbatch": 2,
                    "components": {"aesthetic": aesthetic, "pickscore": pickscore},
                    "fixed_statistics": {
                        "aesthetic": {"mean": 0.2, "std": 2.0, "source": "fixture-only"},
                        "pickscore": {"mean": 1.0, "std": 26.0, "source": "fixture-only"},
                    },
                },
            }
            if reward == "composite_clip":
                clip = {**pickscore, "options": {**pickscore["options"], "antialias": True}}
                config["reward"]["weights"]["clipscore"] = 0.5
                config["reward"]["options"]["components"]["clipscore"] = clip
                config["reward"]["options"]["fixed_statistics"]["clipscore"] = {
                    "mean": 0.0,
                    "std": 30.0,
                    "source": "fixture-clip-logit-divisor-30",
                }
    if joint:
        config["algorithm"]["options"]["multi_reward_advantage"] = {
            "weights": dict(config["reward"]["weights"]),
            "score_space": "fixed_normalized"
            if config["reward"]["normalization"] == "fixed"
            else "raw",
            "eps": 1e-4,
            "renormalize_combined": False,
        }
    if algorithm == "diffusionnft":
        config["algorithm"] = {
            "name": "diffusionnft",
            "options": {
                "loss": {"nft_beta": 1.0},
                "old_policy": {"rate": 0.001, "maximum": 0.5, "delay": 0},
                "evaluation_ema": {"enabled": True, "decay": 0.9},
            },
        }
        config["sampling"]["options"] = {
            "shift": 1.0,
            "solver": "dpm2",
            "train_timestep_count": 2,
            "timestep_selection": "random_per_row",
        }
    elif algorithm in ("flow_grpo", "flow_grpo_fast", "flow_dppo"):
        config["algorithm"] = {
            "name": algorithm,
            "options": {
                "loss": (
                    {"kl_mask_threshold": 1e-5, "advantage_clip": 5.0}
                    if algorithm == "flow_dppo"
                    else {"ratio_clip": 1e-5, "advantage_clip": 5.0}
                ),
                "updates_per_rollout": 2,
                "training_batches": 2,
                "shuffle_rows": algorithm != "flow_grpo_fast",
                "zero_advantage_mode": "retain",
                "max_empty_rollouts": 2,
                "evaluation_ema": {"enabled": True, "decay": 0.9, "refresh": "logical_batch"},
            },
        }
        config["sampling"]["options"] = {
            "shift": 1.0,
            "transition_kind": "sde" if algorithm == "flow_grpo" else "cps",
            "likelihood": "gaussian" if algorithm == "flow_grpo" else "mse",
            "noise_level": 0.8,
            "selection": "fixed",
            "pool": [0, 1],
            "count": 2,
            "logical_batch_size": 2,
            "unselected_noise": "all" if algorithm == "flow_grpo" else "ode",
        }
    path.write_text(yaml.safe_dump(config))
    # Do not replace load_components: exercise the real loaders and tokenizer.
    assert main(["--config", str(path)]) == 0
    assert json.loads((tmp_path / "run/status.json").read_text())["optimizer_steps"] == 4
    assert len(list((tmp_path / "run").glob("evaluation/step-*/*/manifest.json"))) == 3
    history = [
        json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()
    ]
    assert len(history) == 4
    assert ("grad_scaler" in payload(tmp_path / "run")["stateful"]) == (precision == "fp16")
    for row in history:
        assert not any(key.startswith("train/multi_reward/") for key in row)
        if reward.startswith("composite"):
            expected = (
                3 * (row["train/reward/raw/aesthetic"] - 0.2) / 2
                + 2 * (row["train/reward/raw/pickscore"] - 1) / 26
            )
            if reward == "composite_clip":
                expected += 0.5 * row["train/reward/raw/clipscore"] / 30
                assert "train/reward/fixed_normalized/clipscore" in row
            assert row["train/reward"] == pytest.approx(expected, abs=1e-6)
            assert "train/reward/fixed_normalized/aesthetic" in row
            assert "train/reward/fixed_normalized/pickscore" in row
        else:
            assert f"train/reward/raw/{reward}" in row
        if reward == "aesthetic":
            assert row["train/reward"] == row["train/reward/raw/aesthetic"]
            assert not any("pickscore" in key for key in row)
        if reward == "clipscore":
            assert row["train/reward"] == pytest.approx(
                row["train/reward/raw/clipscore"] / 30, abs=1e-6
            )
    for path in (tmp_path / "run").glob("evaluation/step-*/*/summary.json"):
        summary = json.loads(path.read_text())
        if reward.startswith("composite"):
            expected = (
                3 * (summary["eval/reward/raw/aesthetic"] - 0.2) / 2
                + 2 * (summary["eval/reward/raw/pickscore"] - 1) / 26
            )
            if reward == "composite_clip":
                expected += 0.5 * summary["eval/reward/raw/clipscore"] / 30
            assert summary["eval/reward"] == pytest.approx(expected, abs=1e-6)
            manifest = EvaluationManifest.from_json(path.with_name("manifest.json").read_text())
            for sample in manifest.samples:
                assert set(sample.scores.raw) == set(config["reward"]["weights"])
                assert sample.scores.weights == config["reward"]["weights"]
                assert sample.scores.space == "fixed_normalized"
        else:
            assert f"eval/reward/raw/{reward}" in summary
        if reward == "aesthetic":
            assert summary["eval/reward"] == summary["eval/reward/raw/aesthetic"]
            assert not any("pickscore" in key for key in summary)
        if reward == "clipscore":
            assert summary["eval/reward"] == pytest.approx(
                summary["eval/reward/raw/clipscore"] / 30, abs=1e-6
            )
