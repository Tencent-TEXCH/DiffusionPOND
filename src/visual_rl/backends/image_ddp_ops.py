"""Per-rollout sampling and objective preparation helpers for DDP image training."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Protocol

import torch

from visual_rl.backends.image_eval import ImageBackend, ImageComponents
from visual_rl.config import Experiment
from visual_rl.data import Prompt, PromptStream
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training import grpo_sampling, nft_sampling
from visual_rl.training.grpo import GRPOState, dance_advantages, prepare_grpo_update
from visual_rl.training.image import ConditionedImagePolicy, ScoredImages
from visual_rl.training.nft import NFTState, nft_windows, prepare_nft_objective
from visual_rl.training.rollout import Rollout, collect_rollout
from visual_rl.training.runtime import inference_policy
from visual_rl.training.update import BatchLoss


class PromptAdvantageFn(Protocol):
    """Callback computing per-prompt group-normalized advantages."""

    def __call__(self, scores: torch.Tensor, prompts: Sequence[str]) -> torch.Tensor: ...


def collect_ddp_rollout(
    c: Experiment,
    backend: ImageBackend,
    parts: ImageComponents,
    wrapped: torch.nn.Module,
    stream: PromptStream,
    *,
    rank: int,
    p: int,
    k: int,
    sigmas: torch.Tensor,
    selected: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device,
    nft: NFTState | None,
    grpo: GRPOState | None,
) -> tuple[list[Prompt], ConditionedImagePolicy, torch.Tensor, Rollout | None, ScoredImages]:
    global_rows = stream.take(c.sampling.prompts_per_rollout)
    rows = global_rows[rank * p : (rank + 1) * p]
    algorithm_state = nft or grpo
    with inference_policy(parts.adapter, wrapped):
        predict = backend._predict(c, parts, [row.text for row in rows], k)
        dtype = (
            backend._precision(c)
            if (algorithm_state or c.model.name == "flux") and c.training.precision != "fp32"
            else torch.float32
        )
        shared_noise = c.algorithm.name == "dancegrpo" and c.sampling.options["same_latent"]
        noise = torch.randn(
            backend._noise_shape(c, p if shared_noise else p * k),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        if shared_noise:
            noise = noise.repeat_interleave(k, dim=0)
        if grpo and c.algorithm.name == "flow_grpo" and c.model.name == "sd3":
            noise = noise.float()
        if nft:
            with nft.old.use():
                endpoints = nft_sampling.collect_nft_endpoints(
                    predict.rollout if c.model.name == "flux" else predict,
                    noise,
                    sigmas,
                    solver=c.sampling.options["solver"],
                    microbatch=c.sampling.microbatch,
                    quantize_model_time=c.model.name != "flux",
                )
            cache = None
        elif grpo:
            options = {
                key: value
                for key, value in c.sampling.options.items()
                if key not in {"shift", "same_latent"}
            }
            options["pool"] = tuple(options["pool"])
            cache = grpo_sampling.collect_grpo_rollout(
                predict.rollout if c.model.name == "flux" else predict,
                noise,
                sigmas,
                microbatch=c.sampling.microbatch,
                generator=generator,
                flux_precision=c.model.name == "flux",
                **options,
            )
            endpoints = cache.endpoints
        else:
            cache = collect_rollout(
                predict.rollout if c.model.name == "flux" else predict,
                noise,
                sigmas,
                selected=selected,
                microbatch=c.sampling.microbatch,
                preserve_state_dtype=c.model.name == "flux",
            )
            endpoints = cache.endpoints
        result = backend._score(
            c,
            parts,
            endpoints,
            [row.text for row in rows for _ in range(k)],
            metadata=[row.metadata for row in rows for _ in range(k)],
        )
    return global_rows, predict, endpoints, cache, result


def prepare_ddp_objective(
    c: Experiment,
    backend: ImageBackend,
    parts: ImageComponents,
    wrapped: torch.nn.Module,
    *,
    rank: int,
    world: int,
    p: int,
    k: int,
    predict: ConditionedImagePolicy,
    endpoints: torch.Tensor,
    cache: Rollout | None,
    result: ScoredImages,
    scores: ScoreResult,
    prompts: list[str],
    sigmas: torch.Tensor,
    selected: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device,
    nft: NFTState | None,
    grpo: GRPOState | None,
    prompt_advantages_fn: PromptAdvantageFn,
) -> tuple[BatchLoss, tuple[tuple[object, ...], ...], dict[str, object]]:
    span = slice(rank * p * k, (rank + 1) * p * k)
    with inference_policy(parts.adapter, wrapped):
        if nft:
            advantages = (
                backend._policy_advantages(c, scores, prompts)
                if "multi_reward_advantage" in c.algorithm.options
                else prompt_advantages_fn(scores.weighted, prompts)
            )[span]
            obj = prepare_nft_objective(
                c, nft, predict, endpoints, sigmas, advantages, generator, device
            )
            return obj, nft_windows(c, obj), {}
        if grpo:
            advantages = (
                backend._policy_advantages(c, scores, prompts)
                if "multi_reward_advantage" in c.algorithm.options
                else dance_advantages(c, scores.weighted, prompts)
                if c.algorithm.name == "dancegrpo"
                else prompt_advantages_fn(scores.weighted, prompts)
            )
            target = None
            if c.algorithm.options["zero_advantage_mode"] == "filter_pad":
                counts = (advantages != 0).reshape(world, p * k).sum(1)
                maximum = int(counts.max())
                batches = c.algorithm.options["training_batches"]
                target = ((maximum + batches - 1) // batches) * batches
            obj, windows, _ = prepare_grpo_update(
                c,
                cache,
                predict,
                scores.weighted[span],
                prompts[span],
                generator,
                device,
                advantages=advantages[span],
                target_count=target,
            )
            metrics: dict[str, object] = {
                "grpo/nonzero_rows": int((advantages != 0).sum()),
                "grpo/retained_rows": (target if target is not None else p * k) * world,
            }
            return obj, windows, metrics
        guidance, guidance_metrics = backend._art_guidance_scores(
            c, SimpleNamespace(scores=scores), prompts
        )
        assert cache is not None
        obj, windows = backend._art_update(
            c,
            cache,
            predict,
            result,
            torch.arange(p).repeat_interleave(k),
            p,
            k,
            selected,
            generator,
            device,
            guidance_scores=guidance[span],
        )
        return obj, windows, dict(guidance_metrics)
