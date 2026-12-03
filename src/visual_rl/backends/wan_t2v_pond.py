"""Wan2.1 T2V POND component loading, conditioning, and Family implementation."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import torch
from diffusers import WanPipeline
from diffusers.models.transformers.transformer_wan import WanTransformerBlock

from visual_rl.backends import hunyuan, hunyuan_fsdp, video_reward_queue
from visual_rl.backends.hunyuan_validation import VideoComponents
from visual_rl.backends.wan_t2v_validation import (
    POND_MODEL_KEYS as POND_MODEL_KEYS,
    POND_OPTIONAL_MODEL_KEYS as POND_OPTIONAL_MODEL_KEYS,
    validate_compile as validate_compile,
    validate_pond as validate_pond,
    validate_video_settings as validate_video_settings,
)
from visual_rl.config import Experiment
from visual_rl.data import Prompt, PromptDataset
from visual_rl.models import wan_assets
from visual_rl.models.base import VelocityAdapter
from visual_rl.models.finetune import FineTuneConfig
from visual_rl.models.hunyuan_assets import load_reward
from visual_rl.models.wan import WanT2VAdapter, WanT2VConditioning
from visual_rl.models.wan_anyflow import AnyFlowPolicy
from visual_rl.models.wan_causal import CausalWanPolicy
from visual_rl.models.wan_optimizations import compile_blocks
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.rewards.video_worker import VideoRewardWorker
from visual_rl.sampling import trigflow_to_rf_schedule
from visual_rl.schema.wan import activation_checkpoint_policy
from visual_rl.training import sharding
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.pond.family import (
    ChunkObserver,
    Components,
    Family,
    Policy,
    Scoring,
    _EvaluationWeights,
)
from visual_rl.training.pond.options import options
from visual_rl.training.pond.rollout import GeneratorSpec, renoise_rollout
from visual_rl.training.pond.updates import ScoreModels
from visual_rl.training.runtime import inference_policy

_shape = hunyuan._shape
EVALUATION_NOISE_DTYPE = torch.float32


def score_videos(
    c: Experiment,
    parts: VideoComponents,
    endpoints: torch.Tensor,
    prompts: Sequence[str],
    directory: Path,
    device: torch.device,
    *,
    evaluation: bool = False,
) -> tuple[list[Path], ScoreResult]:
    # The 1.3B policy leaves room to keep the frozen VAE and VideoReward resident.
    return hunyuan.score_videos(
        c, parts, endpoints, prompts, directory, device,
        evaluation=evaluation, decode_bf16=False, offload=False,
    )


class BlockCompiler(Protocol):
    """Regional block compiler accepted by FSDP wrapping."""

    def __call__(self, module: torch.nn.Module, *, fullgraph: bool = False) -> torch.nn.Module: ...


@dataclass(kw_only=True)
class PONDComponents(Components):
    adapter: WanT2VAdapter
    pipe: WanPipeline
    teacher: WanT2VAdapter | None = None
    negative_embeds: torch.Tensor | None = None  # the teacher's negative prompt, encoded once


def load_pond_components(c: Experiment, device: torch.device) -> PONDComponents:
    m, a = c.model.options, options(c)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = m["allow_tf32"]
    adapter, pipe = wan_assets.load_t2v_models(c, device)
    shared = FineTuneConfig(**m["finetune"]).mode == "lora"
    if shared:
        # The generator and both score adapters share one base: a second copy of a
        # 1.3B fp32 transformer costs 5.2 GB per rank and doubles every load.
        score_adapter = WanT2VAdapter(adapter.transformer, adapter.vae, adapter.config)
    else:
        # A fully trained generator has no frozen base to host the score adapters.
        score_adapter = wan_assets.load_adapter(c, device, vae=adapter.vae, adapter_cls=WanT2VAdapter)
        wan_assets.configure_wan_attention(score_adapter.transformer, m, device=device)
    scores = ScoreModels(
        score_adapter,
        a.score_lora,
        lr=a.fake_lr,
        betas=c.training.betas,
        grad_clip=a.fake_grad_clip,
        shared=shared,
    )
    scorer = VideoRewardWorker(c, device) if m.get("async_reward", False) else load_reward(c)
    teacher: WanT2VAdapter | None = None
    negative: torch.Tensor | None = None
    if a.cfg_scale:
        teacher_config = replace(
            c,
            model=replace(
                c.model,
                checkpoint=m["teacher_checkpoint"],
                revision=m["teacher_revision"],
                options={**m, "finetune": {"mode": "full"}},
            ),
        )
        # FP32 like the generator; left on CPU until shard() places its FSDP shards.
        teacher = wan_assets.load_adapter(
            teacher_config, device, vae=adapter.vae, adapter_cls=WanT2VAdapter
        )
        teacher.transformer.requires_grad_(False).eval()
        teacher.config = replace(teacher.config, cfg_scale=1 + a.cfg_scale)
        wan_assets.configure_wan_attention(teacher.transformer, m, device=device)
        negative = wan_assets.encode_prompts(
            pipe, [a.negative_prompt], device=pipe.text_encoder.device
        )
    return PONDComponents(
        adapter=adapter,
        scorer=scorer,
        pipe=pipe,
        scores=scores,
        teacher=teacher,
        negative_embeds=negative,
    )


def conditioned_policy(
    adapter: WanT2VAdapter, embeds: torch.Tensor | WanT2VConditioning
) -> Policy | CausalWanPolicy | AnyFlowPolicy:
    if getattr(adapter, "causal_chunks", None) is not None:
        return CausalWanPolicy(adapter, embeds)
    device = next(adapter.trainable_module.parameters()).device
    negative: torch.Tensor | None = None
    if isinstance(embeds, WanT2VConditioning):
        assert embeds.negative_prompt_embeds is not None
        negative, embeds = embeds.negative_prompt_embeds.to(device), embeds.prompt_embeds
    embeds = embeds.to(device)
    anyflow = getattr(getattr(adapter.transformer, "config", None), "deltatime_type", None) is not None

    def predict(
        state: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        target_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = rows.to(device)
        if target_sigma is not None and not anyflow:
            raise ValueError("target_sigma requires an AnyFlow transformer")
        # Keep latent and timestep inputs FP32; autocast controls compute precision.
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if adapter.config.cfg_scale is not None:
                assert negative is not None
                selected = WanT2VConditioning(embeds[rows], negative[rows])
                return adapter.predict_velocity(state.float(), sigma.float(), selected).float()
            # Score FM and DMD queries default to the instantaneous field u(t,t).
            times = (
                {}
                if not anyflow
                else {"r_timestep": (sigma if target_sigma is None else target_sigma).float() * 1000}
            )
            return adapter.transformer(
                hidden_states=state.float(),
                timestep=sigma.float() * 1000,
                encoder_hidden_states=embeds[rows],
                return_dict=False,
                **times,
            )[0].float()

    return predict


class WanT2VFamily(Family):
    """Video hooks of the shared loop."""

    task = "t2v"
    clean_replay = True
    rollout = staticmethod(renoise_rollout)
    evaluation_dtype = torch.float64

    def validate(self, c: Experiment) -> None:
        validate_pond(c)

    def load(self, c: Experiment, device: torch.device) -> PONDComponents:
        return load_pond_components(c, device)

    def policy(
        self,
        adapter: VelocityAdapter,
        conditioning: object,
        *,
        on_chunk: ChunkObserver | None = None,
    ) -> Policy:
        if on_chunk is not None:
            raise ValueError("chunk observers require a streaming policy")
        return conditioned_policy(adapter, conditioning)

    def _wrap(
        self,
        c: Experiment,
        session: DistributedSession,
        model: torch.nn.Module,
        block_type: type[torch.nn.Module],
        compile_fn: BlockCompiler,
        *,
        frozen: bool = False,
    ) -> torch.nn.Module:
        m = c.model.options
        policy = activation_checkpoint_policy(m)
        return sharding.wrap_video_policy(
            model,
            device=session.device,
            block_types=(block_type,),
            activation_checkpointing=policy != "none" and not frozen,
            checkpoint_policy="block" if policy == "none" else policy,
            # Without a backward, a frozen model frees its gathered blocks after each forward.
            reshard_after_forward=frozen or m.get("fsdp_reshard_after_forward", True),
            compile_fn=compile_fn if m.get("compile", False) else None,
            frozen=frozen,
        )

    def wrap_policy(
        self, c: Experiment, parts: Components, session: DistributedSession
    ) -> torch.nn.Module:
        return self._wrap(
            c, session, parts.adapter.trainable_module, WanTransformerBlock, compile_blocks
        )

    def shard(
        self, c: Experiment, parts: Components, session: DistributedSession
    ) -> torch.nn.Module:
        wrapped = self.wrap_policy(c, parts, session)
        def wrap_score(model: torch.nn.Module) -> torch.nn.Module:
            return self._wrap(c, session, model, WanTransformerBlock, compile_blocks)
        parts.scores.shard(wrap_score)
        if parts.teacher is not None:
            parts.teacher.transformer = self._wrap(
                c, session, parts.teacher.transformer, WanTransformerBlock, compile_blocks, frozen=True
            )
        return wrapped

    def encode(
        self, c: Experiment, parts: PONDComponents, prompts: list[str]
    ) -> torch.Tensor | WanT2VConditioning:
        embeds = wan_assets.encode_prompts(
            parts.pipe, prompts, device=parts.pipe.text_encoder.device
        )
        if parts.teacher is None:
            return embeds
        assert parts.negative_embeds is not None
        return WanT2VConditioning(embeds, parts.negative_embeds.expand(len(prompts), -1, -1))

    def noise(
        self,
        c: Experiment,
        rows: int,
        generator: GeneratorSpec,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.randn(_shape(c, rows), generator=generator, device=device)

    def score(
        self,
        c: Experiment,
        parts: Components,
        latents: torch.Tensor,
        prompts: list[str],
        metadata: list[dict[str, object]],
    ) -> ScoreResult:
        return hunyuan.score_training_videos(
            sys.modules[__name__], c, parts, latents.detach().float().cpu(), prompts, latents.device
        )

    def ranking_components(self, scores: ScoreResult) -> dict[str, torch.Tensor]:
        """VideoReward fixed calibration belongs to the reward, before POND normalization."""
        if scores.fixed_normalized is None:
            raise ValueError("POND VideoReward requires fixed calibration")
        return scores.fixed_normalized

    def scoring(self, c: Experiment, parts: Components, device: torch.device) -> Scoring:
        if not c.model.options.get("async_reward", False):
            return super().scoring(c, parts, device)
        return video_reward_queue.CandidateVideoScoring(c, parts, device)

    def sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        return trigflow_to_rf_schedule(
            c.sampling.options["sigma_max"],
            c.sampling.options["rollout_mid_angles"],
            device=device,
        )

    def evaluation_sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        return self.sigmas(c, device)

    def evaluation_sample(
        self,
        c: Experiment,
        predict: Policy,
        noise: torch.Tensor,
        *,
        generator: GeneratorSpec,
    ) -> torch.Tensor:
        """Shared online/offline sampler; the family owns schedule and state precision."""
        sigmas = self.evaluation_sigmas(c, noise.device)
        return self.rollout(
            predict,
            noise,
            sigmas,
            torch.arange(len(noise), device=noise.device),
            steps=len(sigmas) - 1,
            generator=generator,
            dtype=self.evaluation_dtype,
        ).detach().float()

    def evaluate(
        self,
        session: DistributedSession,
        c: Experiment,
        parts: PONDComponents,
        wrapped: torch.nn.Module,
        dataset: PromptDataset,
        step: int,
        root: Path,
        weights: _EvaluationWeights,
    ) -> None:
        def policy(
            c: Experiment,
            parts: PONDComponents,
            rows: Sequence[Prompt],
            manifest: PromptDataset,
            repeats: int,
            device: torch.device,
            **kwargs: object,
        ) -> Policy:
            embeds = wan_assets.encode_prompts(
                parts.pipe, [row.text for row in rows], device=device
            )
            return self.policy(parts.adapter, embeds.repeat_interleave(repeats, 0))

        def sample(
            predict: Policy, shape: tuple[int, ...], seed: int, device: torch.device
        ) -> torch.Tensor:
            generator = torch.Generator(device=device).manual_seed(seed)
            noise = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
            return self.evaluation_sample(c, predict, noise, generator=generator).cpu()

        with inference_policy(parts.adapter, wrapped), weights.evaluation():
            hunyuan_fsdp.evaluate(
                session,
                c,
                parts,
                dataset,
                step,
                root,
                backend=sys.modules[__name__],
                sampler=sample,
                policy=policy,
            )


FAMILY = WanT2VFamily()
