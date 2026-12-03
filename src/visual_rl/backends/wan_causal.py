"""Causal Wan generator with bidirectional score LoRAs; shared POND loop."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_wan import WanTransformerBlock

from visual_rl.backends import video_reward_queue, wan_t2v_pond
from visual_rl.config import ConfigError, Experiment
from visual_rl.models import hunyuan_assets, wan_assets, wan_causal_transformer, wan_decode
from visual_rl.models.base import VelocityAdapter
from visual_rl.models.finetune import FineTuneConfig, prepare_policy
from visual_rl.models.replay import ReplayTrace
from visual_rl.models.wan import WanT2VAdapter
from visual_rl.models.wan_causal import (
    CausalPolicy,
    CausalWanPolicy,
    causal_replay,
    causal_rollout,
    causal_schedule,
    chunk_spans,
    load_generator,
)
from visual_rl.models.wan_optimizations import optimizations_enabled
from visual_rl.rewards.video_worker import VideoRewardWorker
from visual_rl.training import pond
from visual_rl.training.distributed import DistributedSession
from visual_rl.training.pond.family import (
    ChunkObserver,
    Components,
    Family,
    MetricEntry,
    Policy,
    Scoring,
)
from visual_rl.training.pond.rollout import RolloutHistory
from visual_rl.training.pond.updates import ScoreModels

CAUSAL_KEYS = {"score_checkpoint", "first_chunk_t", "chunk_t"}
OPTIONAL_KEYS = wan_t2v_pond.POND_OPTIONAL_MODEL_KEYS - {
    "rollout_mode",
    "teacher_checkpoint",
    "teacher_revision",
}


def schedule(
    c: Experiment, device: str | torch.device | None = None, *, evaluation: bool = False
) -> torch.Tensor:
    sampling_options = dict(c.sampling.options)
    eval_mid_t = sampling_options.pop("eval_mid_t", None)
    steps = c.sampling.steps
    if evaluation:
        steps = c.evaluation.sampling_steps or steps
        if eval_mid_t is not None:
            sampling_options["mid_t"] = eval_mid_t
    return causal_schedule(steps, sampling_options, device)


def validate_config(c: Experiment) -> None:
    pond.validate_algorithm(c, "fsdp", separate_eval_schedule=True)
    m, a, s = c.model.options, pond.options(c), c.sampling
    if (
        a.generator_replay_clean_step is not None
        and a.generator_replay_noise_strategy == "random"
        and not -s.steps <= a.generator_replay_clean_step <= s.steps
    ):
        raise ConfigError("generator_replay_clean_step is outside the configured rollout")
    required = wan_t2v_pond.POND_MODEL_KEYS | CAUSAL_KEYS
    if set(m) - OPTIONAL_KEYS != required:
        raise ConfigError(f"Causal-rCM model.options requires {sorted(required)}")
    if c.task != "t2v" or c.model.name != "wan_causal":
        raise ConfigError("Causal-rCM requires wan_causal T2V")
    if a.cfg_scale != 0 or a.rollout_early_exit or c.evaluation.shift is not None:
        raise ConfigError("Causal-rCM requires complete rollouts, no CFG and explicit RF times")
    if m.get("attention_backend") != "fa3":
        raise ConfigError("The native causal Wan recipe currently requires FA3")
    if c.training.allow_tf32 is not None:
        raise ConfigError("Use model.options.allow_tf32")
    try:
        chunk_spans((s.frames - 1) // 4 + 1, m["first_chunk_t"], m["chunk_t"])
        schedule(c)
        schedule(c, evaluation=True)
        fine = FineTuneConfig(**m["finetune"])
    except (ValueError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    if fine.mode != "lora":
        raise ConfigError("The causal-rCM POND recipe requires generator LoRA")
    wan_t2v_pond.validate_video_settings(c)


def load_components(c: Experiment, device: torch.device) -> wan_t2v_pond.PONDComponents:
    m, a = c.model.options, pond.options(c)
    torch.backends.cuda.matmul.allow_tf32 = m["allow_tf32"]
    score_options = {k: v for k, v in m.items() if k not in CAUSAL_KEYS}
    score_options["finetune"] = {"mode": "full"}
    score_config = replace(
        c,
        model=replace(
            c.model,
            name="wan_t2v",
            checkpoint=m["score_checkpoint"],
            revision=None,
            options=score_options,
        ),
    )
    score_adapter, pipe = wan_assets.load_t2v_models(score_config, device)
    scores = ScoreModels(
        score_adapter,
        a.score_lora,
        lr=a.fake_lr,
        betas=c.training.betas,
        grad_clip=a.fake_grad_clip,
        shared=False,
    )
    model = load_generator(c.model.checkpoint)
    model.set_causal_attention(m["attention_backend"])
    model = prepare_policy(model, FineTuneConfig(**m["finetune"]))
    adapter = WanT2VAdapter(model, score_adapter.vae, score_adapter.config)
    adapter.causal_chunks = (m["first_chunk_t"], m["chunk_t"])
    score_vae_decode = getattr(score_adapter, "vae_decode", None)
    if score_vae_decode is not None:
        adapter.vae_decode = score_vae_decode
    scorer = (
        VideoRewardWorker(c, device)
        if m.get("async_reward", False)
        else hunyuan_assets.load_reward(c)
    )
    return wan_t2v_pond.PONDComponents(
        adapter=adapter, scorer=scorer, pipe=pipe, scores=scores
    )


class CausalWanFamily(wan_t2v_pond.WanT2VFamily):
    clean_replay = True
    replay = replay_exact = staticmethod(causal_replay)
    replay_random = staticmethod(partial(causal_replay, fresh_noise=True))
    new_rollout_history = staticmethod(ReplayTrace)
    rollout = staticmethod(causal_rollout)
    evaluation_dtype = torch.float64

    def __init__(self, *, original_prefix: bool = False) -> None:
        self.original_prefix = original_prefix  # v1/v2 run resumes keep their training objective.

    def replay_cached(
        self,
        predict: CausalPolicy,
        cached: torch.Tensor,
        sigma: torch.Tensor,
        rows: torch.Tensor,
        *,
        exact: bool,
        generator: torch.Generator | None,
        sigmas: torch.Tensor,
        indices: torch.Tensor | None,
        clean_step: int | None,
    ) -> torch.Tensor:
        return causal_replay(
            predict,
            cached,
            sigma,
            rows,
            generator=generator,
            fresh_noise=not exact,
            sigmas=sigmas,
            indices=indices,
            original_prefix=self.original_prefix or (not exact and clean_step is not None),
        )

    def replay_clean(
        self, sample: torch.Tensor, history: RolloutHistory, step: int | None = None
    ) -> torch.Tensor:
        source = Family.replay_clean(sample, history, step)
        if source.ndim == sample.ndim + 1:  # Autoregressive payload already contains rollout noises.
            if not self.original_prefix:
                return source
            source = source[:, 0]
        return torch.stack((source, sample.detach()), dim=1)

    @staticmethod
    def replay_metrics(
        clean_step: int | None, sigma: torch.Tensor, *, exact: bool = True
    ) -> list[MetricEntry]:
        entries = Family.replay_metrics(clean_step, sigma, exact=exact)
        return [*entries, ("pond/replay_exact_noise", int(exact), 1)]

    def validate(self, c: Experiment) -> None:
        validate_config(c)

    def load(self, c: Experiment, device: torch.device) -> wan_t2v_pond.PONDComponents:
        return load_components(c, device)

    def wrap_policy(
        self, c: Experiment, parts: Components, session: DistributedSession
    ) -> torch.nn.Module:
        if not c.model.options.get("compile", False):
            return super().wrap_policy(c, parts, session)
        return self._wrap(
            c,
            session,
            parts.adapter.trainable_module,
            WanTransformerBlock,
            wan_causal_transformer.compile_causal_blocks,
        )

    def candidate_scoring(
        self, c: Experiment, parts: Components, device: torch.device
    ) -> Scoring:
        m, sampling, adapter = c.model.options, c.sampling, parts.adapter
        # Only complete, batch-one causal videos can drive the existing
        # streaming decoder. Ordinary online scoring has no chunk callbacks.
        if (
            not optimizations_enabled()
            or torch.device(device).type != "cuda"
            or not m.get("async_reward", False)
            or not m.get("vae_cuda_graph", False)
            or sampling.microbatch != 1
        ):
            return super().candidate_scoring(c, parts, device)
        first, chunk = m.get("first_chunk_t"), m.get("chunk_t")
        compression = adapter.config.temporal_compression
        if (
            type(chunk) is not int
            or chunk < 1
            or first != chunk
            or getattr(adapter, "causal_chunks", None) != (first, chunk)
            or sampling.frames < 1
            or (sampling.frames - 1) % compression
        ):
            return super().candidate_scoring(c, parts, device)
        latent_frames = (sampling.frames - 1) // compression + 1
        if latent_frames < chunk or latent_frames % chunk:
            return super().candidate_scoring(c, parts, device)
        decoder = getattr(adapter, "chunk_decode", None)
        if decoder is None:
            decoder = adapter.chunk_decode = wan_decode.CudaGraphChunkDecode(
                adapter.vae, latent_frames=latent_frames, chunk_frames=chunk
            )
        elif decoder.vae is not adapter.vae or decoder.frames != latent_frames or decoder.chunk != chunk:
            return super().candidate_scoring(c, parts, device)
        return video_reward_queue.CandidateVideoScoring(c, parts, device, chunk_decoder=decoder)

    def policy(
        self,
        adapter: VelocityAdapter,
        conditioning: object,
        *,
        on_chunk: ChunkObserver | None = None,
    ) -> Policy | CausalWanPolicy:
        if getattr(adapter, "causal_chunks", None) is not None:
            return CausalWanPolicy(adapter, conditioning, on_chunk=on_chunk)
        return super().policy(adapter, conditioning, on_chunk=on_chunk)

    def sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        return schedule(c, device)

    def evaluation_sigmas(self, c: Experiment, device: torch.device) -> torch.Tensor:
        return schedule(c, device, evaluation=True)


FAMILY = CausalWanFamily()


def run(
    c: Experiment,
    *,
    resume: str | Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    family = FAMILY
    if resume and not evaluate_only:
        try:
            record = json.loads((Path(c.runtime.output_dir) / "run.json").read_text())
        except (OSError, ValueError) as exc:
            raise ConfigError("resume requires the original output's run identity/config") from exc
        if record.get("generator_replay_version", 1) in (1, 2):
            family = CausalWanFamily(original_prefix=True)
    return pond.run(
        c,
        family,
        resume=resume,
        resume_rewind=resume_rewind,
        evaluate_only=evaluate_only,
    )
