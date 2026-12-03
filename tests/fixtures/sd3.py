"""Shared SD3/image runner fixtures, config builders, and DDP worker helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest
import torch
import yaml
from fixtures.common import threads  # noqa: F401
from fixtures.rewards import Processor

from visual_rl.backends import sd3
from visual_rl.config import load_config
from visual_rl.models import SD3Adapter, SD3Conditioning, SD3Config
from visual_rl.rewards.pickscore import PickScore


@pytest.fixture
def real_pipeline():
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {
                "<pad>": 0, "<unk>": 1, "red": 2, "blue": 3, "cube": 4,
                "sphere": 5, "negative": 6, "<s>": 7, "</s>": 8,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 7), ("</s>", 8)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, model_max_length=6,
        pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>",
    )

    def clip(projection):
        return transformers.CLIPTextModelWithProjection(
            transformers.CLIPTextConfig(
                vocab_size=9, hidden_size=8, intermediate_size=16, projection_dim=projection,
                num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=6,
                attention_dropout=0.7, pad_token_id=0, bos_token_id=7, eos_token_id=8,
            )
        )

    torch.manual_seed(123)
    return diffusers.StableDiffusion3Pipeline(
        transformer=None, vae=None, scheduler=diffusers.FlowMatchEulerDiscreteScheduler(),
        text_encoder=clip(4), text_encoder_2=clip(6),
        text_encoder_3=transformers.T5EncoderModel(
            transformers.T5Config(
                vocab_size=9, d_model=24, d_ff=32, d_kv=12, num_heads=2, num_layers=1,
                dropout_rate=0.7, pad_token_id=0, eos_token_id=8,
            )
        ),
        tokenizer=tokenizer, tokenizer_2=tokenizer, tokenizer_3=tokenizer,
    )


def config_file(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text(
        "".join(json.dumps({"sample_id": str(i), "prompt": str(i + 2)}) + "\n" for i in range(4))
    )
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    config = {
        "name": "sd3-native-test",
        "task": "t2i",
        "seed": 17,
        "algorithm": {
            "name": "diffusionart",
            "options": {"covariance": {}, "loss": {}, "restore_zero_signal": False},
        },
        "model": {
            "name": "sd3",
            "checkpoint": "injected",
            "revision": "test-only",
            "options": {
                "scaling_factor": 2.0, "shift_factor": 0.25, "latent_channels": 2,
                "spatial_factor": 1, "max_sequence_length": 3, "finetune": {"mode": "full"},
                "decode_microbatch": 1, "gradient_checkpointing": False,
            },
        },
        "reward": {
            "name": "pickscore",
            "checkpoint": "injected",
            "revision": "test-only",
            "normalization": "fixed",
            "weights": {"pickscore": 1.0},
            "options": {"processor": "injected", "processor_revision": "test-only", "microbatch": 2},
        },
        "sampling": {
            "steps": 3, "height": 4, "width": 4, "frames": 1, "guidance_scale": 1,
            "prompts_per_rollout": 2, "samples_per_prompt": 2, "microbatch": 2,
            "options": {"shift": 1.0, "train_timesteps": [0, 1]},
        },
        "training": {"max_updates": 4, "learning_rate": 1e-3, "precision": "fp32", "microbatch": 3},
        "evaluation": {
            "every_updates": 2, "manifest": str(dataset),
            "manifest_sha256": digest, "sampling_steps": 3,
        },
        "data": {"manifest": str(dataset), "sha256": digest, "shuffle": True},
        "runtime": {"device": "cpu", "output_dir": str(tmp_path / "run"), "checkpoint_every": 2},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def tiny_parts(c):
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    model = diffusers.SD3Transformer2DModel(
        sample_size=4, patch_size=2, in_channels=2, out_channels=2, num_layers=1,
        attention_head_dim=8, num_attention_heads=2, joint_attention_dim=12,
        caption_projection_dim=16, pooled_projection_dim=8, pos_embed_max_size=4,
    ).eval()
    vae = diffusers.AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",), block_out_channels=(8,), layers_per_block=1,
        latent_channels=2, norm_num_groups=4, sample_size=4, scaling_factor=2.0, shift_factor=0.25,
    )
    adapter = SD3Adapter(model, vae, SD3Config(2.0, 0.25, latent_channels=2)).eval()

    class Text:
        def encode(self, prompts, *, num_images_per_prompt, **kwargs):
            x = torch.tensor([float(p) for p in prompts])
            return SD3Conditioning(
                x[:, None, None].expand(-1, 3, 12).repeat_interleave(num_images_per_prompt, 0),
                x[:, None].expand(-1, 8).repeat_interleave(num_images_per_prompt, 0),
            )

    clip = transformers.CLIPModel(
        transformers.CLIPConfig(
            projection_dim=4,
            text_config=dict(
                vocab_size=16, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8,
            ),
            vision_config=dict(
                hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                num_attention_heads=2, image_size=4, patch_size=2,
            ),
        )
    )
    return sd3.Components(adapter, Text(), PickScore(clip, Processor(), space="fixed_normalized"))


def payload(root):
    latest = json.loads((root / "checkpoints/latest.json").read_text())
    return torch.load(root / "checkpoints" / latest["file"], weights_only=True)


def grpo_config(tmp_path, algorithm="flow_grpo_fast"):
    c = load_config(config_file(tmp_path))
    loss = {"advantage_clip": 5.0, "ratio_clip": 1e-5}
    sampling = {
        "shift": 1.0, "transition_kind": "cps", "likelihood": "mse", "noise_level": 0.8,
        "selection": "contiguous", "pool": [0, 1], "count": 1,
        "logical_batch_size": 4, "unselected_noise": "ode",
    }
    if algorithm == "flow_grpo":
        sampling.update(
            transition_kind="sde", likelihood="gaussian", unselected_noise="all",
            selection="fixed", count=2,
        )
    if algorithm == "flow_dppo":
        loss = {"advantage_clip": 5.0, "kl_mask_threshold": 1e-5}
    if algorithm == "dancegrpo":
        sampling.update(
            transition_kind="dance", likelihood="gaussian", unselected_noise="all",
            selection="random_per_row", pool=[0, 1, 2], count=2, same_latent=True,
            endpoint_kind="last_x0",
        )
    return replace(
        c,
        algorithm=replace(
            c.algorithm,
            name=algorithm,
            options={
                "loss": loss, "updates_per_rollout": 2, "training_batches": 4,
                "shuffle_rows": algorithm != "flow_grpo_fast",
                "zero_advantage_mode": "retain", "max_empty_rollouts": 2,
                "evaluation_ema": {"enabled": True, "decay": 0.9, "refresh": "logical_batch"},
                **({"advantage_mode": "group_sample_std"} if algorithm == "dancegrpo" else {}),
            },
        ),
        sampling=replace(c.sampling, samples_per_prompt=4, options=sampling),
    )


def nft_config(tmp_path):
    c = load_config(config_file(tmp_path))
    return replace(
        c,
        algorithm=replace(
            c.algorithm,
            name="diffusionnft",
            options={
                "loss": {"nft_beta": 1.0, "adv_clip_max": 5.0},
                "old_policy": {"rate": 0.001, "maximum": 0.5, "delay": 0},
                "evaluation_ema": {"enabled": True, "decay": 0.9},
            },
        ),
        sampling=replace(
            c.sampling,
            options={
                "shift": 1.0, "solver": "dpm2",
                "train_timestep_count": 2, "timestep_selection": "random_per_row",
            },
        ),
        training=replace(c.training, max_updates=3),
        evaluation=replace(c.evaluation, every_updates=1),
        runtime=replace(c.runtime, checkpoint_every=1),
    )
