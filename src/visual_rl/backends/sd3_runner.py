"""Single-device native image training loop shared by SD3 and FLUX."""

from __future__ import annotations

import fcntl
import json
import random
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch

from visual_rl.backends.image_eval import SingleImageBackend
from visual_rl.config import ConfigError, Experiment
from visual_rl.data import PromptDataset, PromptStream
from visual_rl.models.finetune import parameter_inventory
from visual_rl.rewards.image_factory import validate_reward_prompts
from visual_rl.training import grpo_sampling, nft_sampling
from visual_rl.training.checkpoint import load_checkpoint
from visual_rl.training.checkpoint_io import Stateful, atomic_json
from visual_rl.training.grpo import ALGORITHMS as GRPO_ALGORITHMS, GRPOState, prepare_grpo_update
from visual_rl.training.image_contracts import tf32_policy
from visual_rl.training.nft import NFTState, nft_windows
from visual_rl.training.no_signal import NoSignalGuard
from visual_rl.training.resume import prepare_resume_history
from visual_rl.training.runtime import (
    check_run_identity,
    publish_cost,
    restore_cost,
    reward_metrics,
)
from visual_rl.training.state import CostClock, Progress
from visual_rl.wandb_export import open_metrics


def run_single(
    c: Experiment,
    *,
    backend: SingleImageBackend,
    resume: Path | None = None,
    resume_rewind: bool = False,
    evaluate_only: bool = False,
) -> dict[str, object] | None:
    if torch.distributed.is_initialized():
        raise ConfigError("single-device image runner must not enter an existing process group")
    assert c.data is not None
    data = PromptDataset.load(c.data.manifest, expected_sha256=c.data.sha256, task="t2i")
    validation = (
        PromptDataset.load(
            c.evaluation.manifest, expected_sha256=c.evaluation.manifest_sha256, task="t2i"
        )
        if c.evaluation.enabled
        else None
    )
    root = Path(c.runtime.output_dir)
    validate_reward_prompts(
        c.reward, [row.text for row in data.rows], metadata=[row.metadata for row in data.rows]
    )
    if validation is not None:
        validate_reward_prompts(
            c.reward,
            [row.text for row in validation.rows],
            metadata=[row.metadata for row in validation.rows],
        )
    if resume is None:
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir():
        raise ConfigError("resume requires the original output directory")
    with (root / ".owner.lock").open("a") as lock, ExitStack() as resources:
        resources.enter_context(tf32_policy(c.training.allow_tf32))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            check_run_identity(c, root)
        torch.manual_seed(c.seed)
        random.seed(c.seed)
        np.random.seed(c.seed)
        parts = backend.load_components(c)
        for scorer in parts.scorer.modules():
            close = getattr(scorer, "close", None)
            if callable(close):
                resources.callback(close)
        model = parts.adapter.trainable_module
        device = next(model.parameters()).device
        stream = PromptStream(data, seed=c.seed, shuffle=c.data.shuffle)
        generator = torch.Generator(device=device).manual_seed(c.seed)
        nft = NFTState(model, c.algorithm.options) if c.algorithm.name == "diffusionnft" else None
        grpo = GRPOState(model, c.algorithm.options) if c.algorithm.name in GRPO_ALGORITHMS else None
        algorithm_state = nft or grpo
        updates_per_rollout = (
            c.algorithm.options["updates_per_rollout"]
            if grpo is not None
            else c.algorithm.options.get("updates_per_rollout", 1)
            if nft is not None
            else c.algorithm.options.get("updates_per_rollout", 2)
        )
        stateful: dict[str, Stateful] = {
            "prompts": stream,
            **(algorithm_state.stateful() if algorithm_state is not None else {}),
        }
        scaler = backend._scaler(c, device)
        if scaler is not None:
            stateful["grad_scaler"] = scaler
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=c.training.learning_rate,
            betas=c.training.betas,
            eps=c.training.epsilon,
            weight_decay=c.training.weight_decay,
        )
        progress = Progress()
        if resume:
            progress = load_checkpoint(
                resume,
                model=model,
                optimizer=optimizer,
                config_sha256=c.fingerprint(),
                stateful=stateful,
                generators={"sampling": generator},
            )
            if (
                progress.optimizer_steps % updates_per_rollout
                or progress.optimizer_steps > c.training.max_updates
            ):
                raise ConfigError("resume requires a complete rollout update boundary")
            if evaluate_only:
                if validation is None:
                    raise ConfigError("checkpoint evaluation requires a validation manifest")
                with algorithm_state.evaluation() if algorithm_state is not None else nullcontext():
                    return backend.evaluate(c, parts, validation, progress.optimizer_steps, root)
            prepare_resume_history(c, root, progress, receipt=resume, rewind=resume_rewind)
            restore_cost(c, root, progress)
            if (
                progress.optimizer_steps == c.training.max_updates
                and (root / "status.json").exists()
            ):
                # A completed no-op resume must not replace final costs with the
                # checkpoint's pre-publication snapshot.
                return None
        else:
            atomic_json(root / "resolved-config.json", c.to_dict())
            atomic_json(
                root / "run.json",
                {
                    "kind": f"{c.model.name}_native_development",
                    "config_sha256": c.fingerprint(),
                    "parameters": parameter_inventory(model),
                    "device": str(device),
                    "data_sha256": data.sha256,
                },
            )
        clock = CostClock(progress, gpu_count=int(device.type == "cuda"))
        if validation and not resume:
            with algorithm_state.evaluation() if algorithm_state is not None else nullcontext():
                backend.evaluate(c, parts, validation, 0, root)
        p, k = c.sampling.prompts_per_rollout, c.sampling.samples_per_prompt
        groups = torch.arange(p).repeat_interleave(k)
        sigmas = backend._schedule(c, c.sampling.steps)
        selected = tuple(c.sampling.options.get("train_timesteps", ()))
        empty_rollouts = 0
        no_signal = NoSignalGuard(c.runtime.max_consecutive_no_signal_rollouts)
        with open_metrics(c, root) as log:
            while progress.optimizer_steps < c.training.max_updates:
                with clock.training_phase():
                    progress.attempts += 1
                    rows = stream.take(p)
                    predict = backend._predict(c, parts, [row.text for row in rows], k)
                    noise_dtype = (
                        backend._precision(c)
                        if (algorithm_state is not None or c.model.name == "flux")
                        and c.training.precision != "fp32"
                        else torch.float32
                    )
                    shared_noise = (
                        c.algorithm.name == "dancegrpo" and c.sampling.options["same_latent"]
                    )
                    noise = torch.randn(
                        backend._noise_shape(c, p if shared_noise else p * k),
                        generator=generator,
                        device=device,
                        dtype=noise_dtype,
                    )
                    if shared_noise:
                        noise = noise.repeat_interleave(k, dim=0)
                    if grpo is not None and c.algorithm.name == "flow_grpo" and c.model.name == "sd3":
                        # The full SD3 pipeline promotes prepared initial latents;
                        # the Fast pipeline promotes after its first transition.
                        noise = noise.float()
                    prompts = [row.text for row in rows for _ in range(k)]
                    if nft is not None:
                        with nft.old.use():
                            endpoints = nft_sampling.collect_nft_endpoints(
                                predict.rollout if c.model.name == "flux" else predict,
                                noise,
                                sigmas,
                                solver=c.sampling.options["solver"],
                                microbatch=c.sampling.microbatch,
                                quantize_model_time=c.model.name != "flux",
                            )
                    elif grpo is not None:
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
                        cache = backend.collect_rollout(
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
                        prompts,
                        metadata=[row.metadata for row in rows for _ in range(k)],
                    )
                    algorithm_metrics: dict[str, object] = {}
                    if nft is not None:
                        advantages = backend._policy_advantages(c, result.scores, prompts)
                        objective = backend.prepare_nft_objective(
                            c, nft, predict, endpoints, sigmas, advantages, generator, device
                        )
                        windows = nft_windows(c, objective)
                    elif grpo is not None:
                        objective, windows, algorithm_metrics = prepare_grpo_update(
                            c,
                            cache,
                            predict,
                            result.scores.weighted,
                            prompts,
                            generator,
                            device,
                            advantages=backend._policy_advantages(c, result.scores, prompts),
                        )
                        if not windows:
                            empty_rollouts += 1
                            record = {
                                **clock.metrics(),
                                **algorithm_metrics,
                                "system/skipped_zero_advantage": 1,
                                **reward_metrics(result.scores, "train"),
                            }
                            log.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                            log.flush()
                            publish_cost(c, root, clock)
                            if empty_rollouts >= c.algorithm.options["max_empty_rollouts"]:
                                raise RuntimeError(
                                    "configured consecutive zero-advantage rollout limit reached; no optimizer/EMA updates applied"
                                )
                            continue
                        empty_rollouts = 0
                    else:
                        guidance_scores, algorithm_metrics = backend._art_guidance_scores(
                            c, result, prompts
                        )
                        objective, windows = backend._art_update(
                            c,
                            cache,
                            predict,
                            result,
                            groups,
                            p,
                            k,
                            selected,
                            generator,
                            device,
                            guidance_scores=guidance_scores,
                        )
                        if not objective.has_guidance:
                            record = {
                                **clock.metrics(),
                                **algorithm_metrics,
                                "system/skipped_zero_guidance": 1,
                                **reward_metrics(result.scores, "train"),
                            }
                            log.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                            log.flush()
                            publish_cost(c, root, clock)
                            no_signal.skipped()
                            continue
                    for items in windows:
                        if grpo is not None:
                            grpo.before_update(progress.optimizer_steps)
                        metrics = backend.accumulated_step(
                            model,
                            optimizer,
                            items,
                            objective,
                            microbatch=c.training.microbatch,
                            denominator=len(items),
                            max_grad_norm=c.training.grad_clip,
                            scaler=scaler,
                        )
                        progress.optimizer_steps += 1
                        no_signal.updated()
                        if nft is not None:
                            metrics.update(
                                nft.after_update(
                                    progress.optimizer_steps,
                                    refresh_old=progress.optimizer_steps % updates_per_rollout == 0,
                                )
                            )
                        elif grpo is not None:
                            grpo.after_update(progress.optimizer_steps)
                        metrics.update(algorithm_metrics)
                        if progress.optimizer_steps % updates_per_rollout == 0:
                            progress.completed_rollouts += 1
                        metrics.update(clock.metrics())
                        metrics.update(reward_metrics(result.scores, "train"))
                        log.write(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n")
                        log.flush()
                step = progress.optimizer_steps
                try:
                    if validation and c.evaluation.due(step, c.training.max_updates):
                        with (
                            algorithm_state.evaluation()
                            if algorithm_state is not None
                            else nullcontext()
                        ):
                            backend.evaluate(c, parts, validation, step, root)
                    if c.runtime.checkpoint_due(step, c.training.max_updates):
                        clock.tick()
                        backend.save_checkpoint(
                            root / "checkpoints",
                            model=model,
                            optimizer=optimizer,
                            progress=progress,
                            config_sha256=c.fingerprint(),
                            keep_last=c.runtime.checkpoint_keep,
                            stateful=stateful,
                            generators={"sampling": generator},
                        )
                finally:
                    publish_cost(c, root, clock)
        publish_cost(c, root, clock)
        clock.tick()
        atomic_json(
            root / "status.json",
            {
                "status": "completed",
                "kind": f"{c.model.name}_native_development",
                "config_sha256": c.fingerprint(),
                **progress.state_dict(),
            },
        )
    return None
