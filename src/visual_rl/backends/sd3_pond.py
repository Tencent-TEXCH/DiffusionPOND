"""SD3 POND component loading and Family implementation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch

from visual_rl.backends.image_eval import ImageEvaluator, evaluate_distributed
from visual_rl.backends.sd3_validation import validate_pond
from visual_rl.config import Experiment
from visual_rl.data import PromptDataset
from visual_rl.models.base import VelocityAdapter
from visual_rl.models.finetune import FineTuneConfig, prepare_policy
from visual_rl.models.sd3 import SD3Adapter, SD3Conditioning, SD3Config
from visual_rl.models.sd3_text import SD3TextEncoder
from visual_rl.rewards.image_factory import load_image_reward, validate_reward_prompts
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.image import ConditionedImagePolicy, decode_and_score_images
from visual_rl.training.pond.family import (
    ChunkObserver,
    Components,
    Family,
    Policy,
    _EvaluationWeights,
)
from visual_rl.training.pond.options import options
from visual_rl.training.pond.rollout import GeneratorSpec
from visual_rl.training.pond.updates import ScoreModels


@dataclass(kw_only=True)
class PONDComponents(Components):
    """sd3.evaluate-compatible components plus the score models and teacher."""

    adapter: SD3Adapter
    text: SD3TextEncoder
    teacher: SD3Adapter | None = None


def load_pond_components(c: Experiment, device: torch.device) -> PONDComponents:
    from diffusers import AutoencoderKL, SD3Transformer2DModel, StableDiffusion3Pipeline

    m, a = c.model.options, options(c)
    kwargs = dict(revision=c.model.revision, local_files_only=m.get("local_files_only", True))
    transformer = SD3Transformer2DModel.from_pretrained(
        c.model.checkpoint, subfolder="transformer", torch_dtype=torch.float32, **kwargs
    )
    teacher = (
        copy.deepcopy(transformer).to(device, torch.bfloat16).requires_grad_(False)
        if a.cfg_scale
        else None
    )
    transformer.load_lora_adapter(
        StableDiffusion3Pipeline.lora_state_dict(m["turbo_lora"]),
        prefix="transformer",
        adapter_name="turbo",
    )
    transformer.fuse_lora(lora_scale=1.0)
    transformer.unload_lora()
    transformer.to(device, torch.bfloat16)
    score_base = copy.deepcopy(transformer)
    if m["gradient_checkpointing"]:
        transformer.enable_gradient_checkpointing()
        score_base.enable_gradient_checkpointing()
    vae = AutoencoderKL.from_pretrained(
        c.model.checkpoint, subfolder="vae", torch_dtype=torch.float32, **kwargs
    ).to(device)
    config = SD3Config(m["scaling_factor"], m["shift_factor"], m["latent_channels"])
    adapter = SD3Adapter(transformer, vae, config)
    adapter.transformer = prepare_policy(adapter.transformer, FineTuneConfig(**m["finetune"]))
    adapter.eval()
    scores = ScoreModels(
        SD3Adapter(score_base, vae, config),
        a.score_lora,
        lr=a.fake_lr,
        betas=c.training.betas,
        grad_clip=a.fake_grad_clip,
    )
    # v_c + s (v_c - v_u) is ordinary adapter CFG with weight 1 + s.
    teacher_adapter = (
        None
        if teacher is None
        else SD3Adapter(
            teacher,
            vae,
            SD3Config(
                m["scaling_factor"],
                m["shift_factor"],
                m["latent_channels"],
                cfg_scale=1 + a.cfg_scale,
            ),
        )
    )
    text = SD3TextEncoder.from_pretrained(
        c.model.checkpoint,
        revision=c.model.revision,
        device=device,
        torch_dtype=torch.bfloat16,
        local_files_only=m.get("local_files_only", True),
    )
    return PONDComponents(
        adapter=adapter,
        text=text,
        scorer=load_image_reward(c.reward, device=device),
        scores=scores,
        teacher=teacher_adapter,
    )


class SD3Family(Family):
    """Image hooks of the shared loop: text, policy, noise, scoring, schedule, eval."""

    task = "t2i"

    def __init__(self, evaluator: ImageEvaluator) -> None:
        self._evaluator = evaluator

    def validate(self, c: Experiment) -> None:
        validate_pond(c)

    def load(self, c: Experiment, device: torch.device) -> PONDComponents:
        return load_pond_components(c, device)

    def check_prompts(self, c: Experiment, dataset: PromptDataset) -> None:
        validate_reward_prompts(
            c.reward, [r.text for r in dataset.rows], metadata=[r.metadata for r in dataset.rows]
        )

    def encode(self, c: Experiment, parts: PONDComponents, prompts: list[str]) -> SD3Conditioning:
        return parts.text.encode(
            prompts,
            max_sequence_length=c.model.options["max_sequence_length"],
            cfg_scale=1.0 if parts.teacher else None,
            negative_prompt=options(c).negative_prompt if parts.teacher else None,
        )

    def policy(
        self,
        adapter: VelocityAdapter,
        conditioning: object,
        *,
        on_chunk: ChunkObserver | None = None,
    ) -> Policy:
        if on_chunk is not None:
            raise ValueError("chunk observers require a streaming policy")
        return ConditionedImagePolicy(adapter, conditioning, autocast_dtype=torch.bfloat16)

    def noise(
        self,
        c: Experiment,
        rows: int,
        generator: GeneratorSpec,
        device: torch.device,
    ) -> torch.Tensor:
        m = c.model.options
        return torch.randn(
            (
                rows,
                m["latent_channels"],
                c.sampling.height // m["spatial_factor"],
                c.sampling.width // m["spatial_factor"],
            ),
            generator=generator,
            device=device,
        )

    def sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        return torch.tensor(c.sampling.options["sigmas"], dtype=torch.float32, device=device)

    def score(
        self,
        c: Experiment,
        parts: Components,
        latents: torch.Tensor,
        prompts: list[str],
        metadata: list[dict[str, object]],
    ) -> ScoreResult:
        return decode_and_score_images(
            parts.adapter,
            latents,
            prompts,
            parts.scorer,
            decode_microbatch=c.model.options["decode_microbatch"],
            score_microbatch=c.reward.options["microbatch"],
            metadata=metadata,
        ).scores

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
        evaluate_distributed(
            session, c, parts, wrapped, dataset, step, root, weights, backend=self._evaluator
        )
