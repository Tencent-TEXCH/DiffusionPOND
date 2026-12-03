"""Shared image DDP configuration, model parts, and multi-rank worker helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
import yaml
from fixtures.common import assert_tree_equal
from fixtures.sd3 import config_file, tiny_parts

from visual_rl.backends import image_ddp, sd3
from visual_rl.config import load_config
from visual_rl.train import main


def ddp_configured(tmp_path, algorithm, model="sd3", precision="fp32"):
    path = config_file(tmp_path)
    content = yaml.safe_load(path.read_text())
    content["runtime"]["distributed"] = "ddp"
    content["training"]["precision"] = precision
    if algorithm == "diffusionart_one_update":
        content["algorithm"]["options"]["updates_per_rollout"] = 1
        algorithm = "diffusionart"
    nft_updates = 2 if algorithm == "diffusionnft_two_updates" else 1
    if algorithm == "diffusionnft_two_updates":
        algorithm = "diffusionnft"
    val = tmp_path / "validation.jsonl"
    val.write_text(
        "".join(json.dumps({"sample_id": f"v{i}", "prompt": str(i + 2)}) + "\n" for i in range(3))
    )
    content["evaluation"].update(
        manifest=str(val), manifest_sha256=hashlib.sha256(val.read_bytes()).hexdigest()
    )
    if algorithm == "diffusionnft":
        content["algorithm"] = {
            "name": algorithm,
            "options": {
                "loss": {}, "old_policy": {"rate": 0.001, "maximum": 0.5, "delay": 0},
                "evaluation_ema": {"enabled": True, "decay": 0.9},
            },
        }
        if nft_updates == 2:
            content["algorithm"]["options"]["updates_per_rollout"] = 2
        content["sampling"]["options"] = {
            "shift": 1.0, "solver": "euler",
            "train_timestep_count": 2, "timestep_selection": "random_per_row",
        }
    elif algorithm in ("flow_grpo", "flow_grpo_fast", "flow_dppo", "dancegrpo"):
        content["algorithm"] = {
            "name": algorithm,
            "options": {
                "loss": (
                    {"kl_mask_threshold": 1e-5, "advantage_clip": 5.0}
                    if algorithm == "flow_dppo"
                    else {"ratio_clip": 1e-5, "advantage_clip": 5.0}
                ),
                "updates_per_rollout": 2, "training_batches": 2,
                "shuffle_rows": algorithm != "flow_grpo_fast",
                "zero_advantage_mode": "filter_pad", "max_empty_rollouts": 2,
                "evaluation_ema": {"enabled": True, "decay": 0.9, "refresh": "logical_batch"},
            },
        }
        content["sampling"]["options"] = {
            "shift": 1.0, "transition_kind": "sde" if algorithm == "flow_grpo" else "cps",
            "likelihood": "gaussian" if algorithm == "flow_grpo" else "mse",
            "noise_level": 0.8, "selection": "fixed", "pool": [0, 1], "count": 2,
            "logical_batch_size": 2, "unselected_noise": "all" if algorithm == "flow_grpo" else "ode",
        }
        if algorithm == "dancegrpo":
            content["algorithm"]["options"]["advantage_mode"] = "group_sample_std"
            content["sampling"]["options"].update(
                transition_kind="dance", likelihood="gaussian", unselected_noise="all",
                selection="random_per_row", pool=[0, 1, 2], count=2, same_latent=True,
                endpoint_kind="last_x0",
            )
    if model == "flux":
        content["model"]["name"] = "flux"
        content["model"]["options"]["scheduler"] = dict(
            use_dynamic_shifting=True, shift=1.0, base_image_seq_len=256,
            max_image_seq_len=4096, base_shift=0.5, max_shift=1.15,
        )
        content["sampling"]["options"].pop("shift")
        if algorithm == "flow_dppo":
            content["sampling"]["options"].update(
                transition_kind="sde", likelihood="gaussian", noise_level=0.7
            )
            content["algorithm"]["options"]["evaluation_ema"]["enabled"] = False
    path.write_text(yaml.safe_dump(content))
    return path


def parts_for_model(c):
    parts = tiny_parts(c)
    if c.model.name == "sd3":
        return parts
    from diffusers import FluxTransformer2DModel

    from visual_rl.models import FluxAdapter, FluxConditioning, FluxConfig

    transformer = FluxTransformer2DModel(
        patch_size=1, in_channels=8, out_channels=8, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=24,
        pooled_projection_dim=8, guidance_embeds=True, axes_dims_rope=(4, 6, 6),
    )

    class Text:
        def encode(self, prompts, *, num_images_per_prompt, **kwargs):
            x = torch.tensor([float(prompt) for prompt in prompts])
            return FluxConditioning(
                x[:, None, None].expand(-1, 3, 24).repeat_interleave(num_images_per_prompt, 0),
                x[:, None].expand(-1, 8).repeat_interleave(num_images_per_prompt, 0),
                torch.zeros(3, 3),
            )

    adapter = FluxAdapter(
        transformer, parts.adapter.vae,
        FluxConfig(
            2.0, 0.25, 2, embedded_guidance_scale=c.sampling.guidance_scale,
            vae_affine_dtype=torch.bfloat16 if c.training.precision == "bf16" else torch.float32,
        ),
    ).eval()
    return sd3.Components(adapter, Text(), parts.scorer)


def saved_state(root):
    latest = json.loads((root / "checkpoints/latest.json").read_text())
    manifest = root / "checkpoints" / latest["manifest"]
    return manifest, torch.load(manifest.parent / "shared.pt", weights_only=True)


def ddp_worker(rank, path, root, verify_modes=False):
    torch.set_num_threads(1)
    os.environ.update(
        RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
        VISUAL_RL_COLLECTIVE_TIMEOUT_SECONDS="30",
    )
    sd3.load_components = parts_for_model
    advantages = image_ddp.prompt_advantages

    def global_advantages(rewards, prompts):
        assert len(rewards) == len(prompts) == 4
        assert len(set(prompts)) == 2
        return advantages(rewards, prompts)

    image_ddp.prompt_advantages = global_advantages
    policy_advantages = sd3._policy_advantages

    def joint_advantages(c, scores, prompts):
        assert len(scores.weighted) == len(prompts) == 4
        assert len(set(prompts)) == 2
        return policy_advantages(c, scores, prompts)

    sd3._policy_advantages = joint_advantages
    session, counter = image_ddp.distributed_session, [0]

    def file_session(*args, **kwargs):
        counter[0] += 1
        return session(*args, **kwargs, init_method=f"file://{root}/rendezvous-{counter[0]}")

    image_ddp.distributed_session = file_session
    assert main(["--config", path]) == 0
    config = load_config(path)
    expected_manifest, expected = saved_state(Path(config.runtime.output_dir))
    interrupted = str(Path(root, "interrupted"))
    save = image_ddp.save_ddp_checkpoint

    def stop(*args, **kwargs):
        receipt = save(*args, **kwargs)
        if kwargs["progress"].optimizer_steps == 2:
            raise RuntimeError("test interruption after full checkpoint")
        return receipt

    image_ddp.save_ddp_checkpoint = stop
    with pytest.raises(RuntimeError, match="test interruption"):
        main(["--config", path, "--output-dir", interrupted])
    image_ddp.save_ddp_checkpoint = save
    receipt, _ = saved_state(Path(interrupted))
    assert main(["--config", path, "--output-dir", interrupted, "--resume", str(receipt)]) == 0
    actual_manifest, actual = saved_state(Path(interrupted))
    for key, tensor in expected["model"].items():
        torch.testing.assert_close(tensor, actual["model"][key], rtol=0, atol=0)
    for component, state in expected["replicated_stateful"].items():
        for key, tensor in state.items():
            torch.testing.assert_close(
                tensor, actual["replicated_stateful"][component][key], rtol=0, atol=0
            )
    assert_tree_equal(expected["optimizer"], actual["optimizer"])
    expected_rank = torch.load(expected_manifest.parent / f"rank-{rank:05d}.pt", weights_only=True)
    actual_rank = torch.load(actual_manifest.parent / f"rank-{rank:05d}.pt", weights_only=True)
    assert expected_rank["stateful"] == actual_rank["stateful"]
    assert torch.equal(
        expected_rank["generators"]["sampling"], actual_rank["generators"]["sampling"]
    )
    before = (Path(interrupted) / "metrics.jsonl").read_bytes()
    assert main(["--config", path, "--output-dir", interrupted, "--resume", str(actual_manifest)]) == 0
    assert (Path(interrupted) / "metrics.jsonl").read_bytes() == before
    if verify_modes:
        directory = Path(interrupted)
        recs = {
            name: (directory / name).read_bytes()
            for name in ("metrics.jsonl", "cost.json", "status.json")
        }
        assert (
            main(["--config", path, "--output-dir", interrupted, "--resume", str(actual_manifest), "--eval-only"])
            == 0
        )
        assert recs == {name: (directory / name).read_bytes() for name in recs}
        (previous,) = directory.glob("checkpoints/step-000000002-*/manifest.json")
        assert (
            main(["--config", path, "--output-dir", interrupted, "--resume", str(previous), "--resume-rewind"])
            == 0
        )
        _, replayed = saved_state(directory)
        assert_tree_equal(expected["model"], replayed["model"])
        assert_tree_equal(expected["optimizer"], replayed["optimizer"])
        assert_tree_equal(expected["replicated_stateful"], replayed["replicated_stateful"])
        assert len(list(directory.glob("resume-history/*/resume.json"))) == 1
