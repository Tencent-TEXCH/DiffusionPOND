"""Ref2VA conditions stay fixed; only generated audio/video are training targets."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from verl_omni.pipelines.minimax_h3_bondmd.common import validate_pipeline
from verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter import (
    MiniMaxH3BoNDMDPipeline,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    pack_video_audio_rows,
    serialize_ref_blocks,
)


@pytest.mark.parametrize("draw_seed", [17, 43])
@pytest.mark.parametrize("steps,schedule", [(2, [1, 0.75, 0]), (6, [1, 0.75, 0.5, 0.25, 0.1, 0.04, 0])])
def test_ref2va_fixed_augmented_conditions_and_target_only_replay(monkeypatch, steps, schedule, draw_seed):
    from vllm_omni.diffusion.models.minimax_h3.condition_noise import (
        minimax_h3_imgvid_cond_noise_aug_rows,
    )
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
        minimax_h3_pack_audio_latent,
        minimax_h3_patchify_video_latent,
    )

    import verl_omni.pipelines.minimax_h3_bondmd.vllm_omni_rollout_adapter as mod

    validate_pipeline(
        NS(
            task="ref2va",
            num_frames=124,
            true_cfg_scale=1,
            num_inference_steps=steps,
            video_flow_shift=12,
            audio_flow_shift=3,
            base_schedule=schedule,
        )
    )
    pipeline = object.__new__(MiniMaxH3BoNDMDPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.default_video_shift = 12
    pipeline._bondmd_base_schedule = schedule
    pipeline._bondmd_capture_trajectory = True
    pipeline._bondmd_trajectory = []
    blocks = [{"kind": "video", "latent_t": 2, "latent_h": 2, "latent_w": 4, "ref_audio_t": 3}]
    video, audio = torch.randn(4, 96), torch.randn(6, 32)
    fixed = minimax_h3_imgvid_cond_noise_aug_rows(
        video,
        condition_shapes=[(2, 2, 4)],
        target_latent_t=1,
        imgvid_cond_num_frames=1,
        seed=42,
        noise_aug=0.999,
    )
    seen = []
    build = pipeline._build_denoise_inputs

    def record_inputs(**kwargs):
        result = build(**kwargs)
        branch = result["branch"]

        def check(**kw):
            torch.testing.assert_close(kw["video_rows"][~branch.update_mask_dev], fixed, rtol=0, atol=0)
            torch.testing.assert_close(kw["audio_rows"][~branch.audio_update_mask_dev], audio, rtol=0, atol=0)
            assert kw["imgvid_cond_timestep"] == 0.999
            assert kw["audio_ref_cond_timestep"] == 1
            seen.append(kw)
            return {"video": kw["video_rows"], "audio": kw["audio_rows"]}

        branch.forward_kwargs = check
        return result

    pipeline._build_denoise_inputs = record_inputs
    pipeline.transformer = lambda video, audio: (video * -0.1, audio * -0.2)
    pipeline._transformer_for_task = lambda task: pipeline.transformer
    pipeline._resident_dit_layers_on_device = lambda **kw: nullcontext()
    monkeypatch.setattr(mod, "minimax_h3_publish_denoise_progress", lambda *args: None)
    result = pipeline.diffuse(
        task="ref2va",
        text_embeddings=torch.zeros(2, 5120),
        text_tags=torch.zeros(2, dtype=torch.long),
        seed=draw_seed,
        reference_seed=42,
        latent_t=1,
        latent_h=2,
        latent_w=4,
        audio_t=2,
        num_frames=124,
        num_steps=steps,
        video_shift=12,
        audio_shift=3,
        base_schedule=schedule,
        visual_condition=video,
        visual_condition_shape=None,
        audio_condition=audio,
        ref_audio_t=None,
        ref_blocks=blocks,
        visual_condition_shapes=[(2, 2, 4)],
        audio_condition_lengths=[3],
        keyframe_frame_indices=None,
    )
    target = pack_video_audio_rows(
        minimax_h3_patchify_video_latent(result[0], patch_size=(1, 2, 2)),
        minimax_h3_pack_audio_latent(result[1]),
    )
    assert len(seen) == steps
    assert target.shape == (1, 2 * 96 + 4 * 32)
    assert all(x.shape == target.shape for x in pipeline._bondmd_trajectory)
    torch.testing.assert_close(pipeline._bondmd_trajectory[-1], target)
    capture = pipeline._nft_capture
    torch.testing.assert_close(capture["condition_video_rows"], fixed, rtol=0, atol=0)
    torch.testing.assert_close(capture["condition_audio_rows"], audio, rtol=0, atol=0)
    torch.testing.assert_close(capture["ref_block_meta"], serialize_ref_blocks(blocks)[0])


def test_ref2va_loss_discards_reference_predictions(monkeypatch):
    from verl_omni.pipelines.minimax_h3_bondmd.diffusers_training_adapter import (
        MiniMaxH3BoNDMD,
    )

    meta, count = serialize_ref_blocks(
        [
            {
                "kind": "video",
                "latent_t": 1,
                "latent_h": 2,
                "latent_w": 2,
                "ref_audio_t": 1,
            }
        ]
    )
    target_video = torch.randn(1, 2, 96, requires_grad=True)
    target_audio = torch.randn(1, 4, 32, requires_grad=True)
    inputs = {
        "video_rows": target_video,
        "audio_rows": target_audio,
        "condition_video_rows": torch.randn(1, 1, 96),
        "condition_audio_rows": torch.randn(1, 2, 32),
        "condition_video_row_count": torch.tensor([[1]]),
        "condition_audio_row_count": torch.tensor([[2]]),
        "keyframe_anchors": (),
        "ref_block_meta": meta[None],
        "ref_block_count": torch.tensor([[count]]),
        "prompt_token_tags": torch.zeros(1, 2, dtype=torch.long),
        "encoder_hidden_states": torch.zeros(1, 2, 5120),
        "encoder_mask": torch.ones(1, 2),
        "timestep": torch.tensor([0.2]),
        "audio_timestep": torch.tensor([0.6]),
        "latent_meta": [2, 4, 1, 2, 4, 2],
    }

    def forward_samples(cls, module, samples, sp_size):
        sample = samples[0]
        times = sample["timestep"][sample["timestep_indices"]]
        assert times[sample["video_indices"][0]].item() == pytest.approx(0.999)
        torch.testing.assert_close(times[sample["audio_indices"][:2]], torch.ones(2))
        v, a = sample["hidden_states"].clone(), sample["audio_hidden_states"].clone()
        # NaNs in reference predictions must not enter the FM or DMD output.
        v[:, :1] = float("nan")
        a[:, :2] = float("nan")
        return [(v, a)]

    monkeypatch.setattr(MiniMaxH3BoNDMD, "_forward_samples", classmethod(forward_samples))
    prediction = MiniMaxH3BoNDMD.forward(NS(), NS(), inputs)
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert torch.isfinite(target_video.grad).all() and torch.isfinite(target_audio.grad).all()


def test_smd_cached_request_uses_native_packing_and_rejects_prompt_mismatch(tmp_path):
    import json

    from safetensors.torch import save_file
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
        minimax_h3_pack_audio_latent,
        minimax_h3_patchify_video_latent,
    )

    from verl_omni.pipelines.minimax_h3_bondmd.ref2va_cache import load_ref2va_cache

    text = {
        "prompt_embeds": torch.randn(3, 5120).bfloat16(),
        "text_token_tags": torch.tensor([0, 1, 0]),
    }
    reference = {
        "ref2va_video": torch.randn(24, 2, 2, 4).half(),
        "ref2va_audio": torch.randn(2, 32, 3).half(),
    }
    save_file(text, str(tmp_path / "text.safetensors"))
    save_file(reference, str(tmp_path / "ref.safetensors"))
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "schema": "bondmd.ref2va-cache/v1",
                "prompt_sha256": "test-prompt",
                "condition_file": "text.safetensors",
                "reference_files": ["ref.safetensors"],
            }
        )
    )
    condition = load_ref2va_cache(path, prompt_sha256="test-prompt")
    torch.testing.assert_close(condition["text_embeddings"], text["prompt_embeds"], rtol=0, atol=0)
    torch.testing.assert_close(condition["text_tags"], text["text_token_tags"])
    torch.testing.assert_close(
        condition["visual_condition"],
        minimax_h3_patchify_video_latent(reference["ref2va_video"].float().unsqueeze(0), patch_size=(1, 2, 2)),
    )
    torch.testing.assert_close(
        condition["audio_condition"],
        minimax_h3_pack_audio_latent(reference["ref2va_audio"].float()),
    )
    assert condition["ref_blocks"] == [{"kind": "video", "latent_t": 2, "latent_h": 2, "latent_w": 4, "ref_audio_t": 3}]
    with pytest.raises(ValueError, match="prompt"):
        load_ref2va_cache(path, prompt_sha256="another-prompt")

    pipeline = object.__new__(MiniMaxH3BoNDMDPipeline)
    prepared = []
    pipeline._quality_policy = NS(resolve=lambda **kw: NS(cache_dit=None))
    pipeline._cache_dit_runtime = NS(prepare=prepared.append)
    sampling = NS(
        height=32,
        width=64,
        num_frames=124,
        fps=24,
        seed=17,
        quality=None,
        num_inference_steps=2,
        extra_args={
            "task": "ref2va",
            "h3_ref2va_cache": str(path),
            "h3_ref2va_prompt_sha256": "test-prompt",
            "h3_reference_seed": 42,
            "base_schedule": [1, 0.75, 0],
            "video_flow_shift": 12,
            "audio_flow_shift": 3,
        },
    )
    context = pipeline._prepare_request_inputs(sampling=sampling, multi_modal_data=None)
    denoise = pipeline._denoise_kwargs(context)
    assert denoise["reference_seed"] == 42 and denoise["seed"] == 17
    assert denoise["video_shift"] == 12 and denoise["audio_shift"] == 3
    assert denoise["latent_h"] == 2 and denoise["latent_w"] == 4
    assert denoise["ref_blocks"] == condition["ref_blocks"] and prepared == [None]
    with pytest.raises(ValueError, match="mixed"):
        pipeline._prepare_request_inputs(sampling=sampling, multi_modal_data={"image": "unexpected"})


@pytest.mark.parametrize("prompt", ["a reference-conditioned scene", "a reference-conditioned scene\n", "  a reference-conditioned scene  "])
def test_ref2va_agent_keeps_condition_seed_independent_of_candidate_seed(monkeypatch, prompt):
    import asyncio
    import hashlib

    from omegaconf import OmegaConf

    from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop
    from verl_omni.pipelines.minimax_h3_diffusion_nft.agent_loop import (
        MiniMaxH3DiffusionSingleTurnAgentLoop,
    )

    agent = object.__new__(MiniMaxH3DiffusionSingleTurnAgentLoop)
    pipeline = {
        "task": "ref2va",
        "num_inference_steps": 2,
        "base_schedule": [1, 0.75, 0],
        "video_flow_shift": 12,
        "audio_flow_shift": 3,
    }
    agent.config = OmegaConf.create(
        {"actor_rollout_ref": {"model": {"algorithm": "bondmd", "pipeline": pipeline, "bondmd": {}}}}
    )
    agent.rollout_config = OmegaConf.create({"seed": 42})

    async def capture(self, sampling_params, **kwargs):
        return sampling_params

    monkeypatch.setattr(DiffusionSingleTurnAgentLoop, "run", capture)
    kwargs = {
        "raw_prompt": [{"role": "user", "content": prompt}],
        "extra_info": {"h3_ref2va_cache": "/shared/condition.json"},
    }
    a = asyncio.run(agent.run(dict(pipeline, seed=17, global_steps=7), **kwargs))
    b = asyncio.run(agent.run(dict(pipeline, seed=43, global_steps=7), bondmd_score_online=True, **kwargs))
    assert a["seed"] == 17 and b["seed"] == 43
    assert a["h3_reference_seed"] == b["h3_reference_seed"]
    later = asyncio.run(agent.run(dict(pipeline, seed=17, global_steps=8), **kwargs))
    assert later["h3_reference_seed"] != a["h3_reference_seed"]
    assert a["h3_ref2va_cache"] == b["h3_ref2va_cache"] == "/shared/condition.json"
    assert a["h3_ref2va_prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
