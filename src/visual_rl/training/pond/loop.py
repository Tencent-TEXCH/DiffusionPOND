"""Model-independent POND step engine for few-step generators."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from visual_rl.algorithms.pond import (
    batch_std,
    bon_fm_samples,
    fake_fm_samples,
    flow_pair,
    optimality_weights,
    ranked,
    subset_scores,
)
from visual_rl.data import Prompt
from visual_rl.models.replay import ReplayTrace
from visual_rl.models.wan_conditioning import scoped_seed
from visual_rl.rewards.scalar import ScoreResult
from visual_rl.training.pond.family import (
    ChunkObserver as ChunkObserver,
    Components as Components,
    Family as Family,
    MetricEntry,
    Policy as Policy,
    ScorerResources as ScorerResources,
    Scoring as Scoring,
    Shadow as Shadow,
    SyncScoring as SyncScoring,
    _EvaluationWeights as _EvaluationWeights,
)
from visual_rl.training.pond.options import (
    OPTIONAL as OPTIONAL,
    REQUIRED as REQUIRED,
    Options as Options,
    fail_if as fail_if,
    is_int as is_int,
    is_number as is_number,
    options as options,
    validate_algorithm as validate_algorithm,
)
from visual_rl.training.pond.rollout import RolloutHistory, clip_grad_norm
from visual_rl.training.pond.state import (
    CachedReplay as CachedReplay,
    Context as Context,
    OnlineBatch as OnlineBatch,
    RewardReference as RewardReference,
    Rollout as Rollout,
    _fresh_generator_sample as _fresh_generator_sample,
    _online_metrics,
    _Pending as _Pending,
    _select_replay as _select_replay,
    _timed,
)
from visual_rl.training.pond.updates import fm_update, generator_targets
from visual_rl.training.runtime import gather_scores, inference_policy, reward_metrics

StepReport = tuple[int, dict[str, float], list[dict[str, object]]]


def _reduce_means(entries: Sequence[MetricEntry], device: torch.device) -> dict[str, float]:
    """Global means of rank-local (key, value, count) entries, in fixed key order."""
    sums: dict[str, tuple[float | torch.Tensor, int]] = {}
    for key, value, count in entries:
        total, n = sums.get(key, (0.0, 0))
        scalar = value.detach().double() if isinstance(value, torch.Tensor) else float(value)
        sums[key] = (total + scalar * count, n + count)
    keys = sorted(sums)
    packed = torch.tensor([float(v) for key in keys for v in sums[key]], dtype=torch.float64, device=device)
    dist.all_reduce(packed)
    return {key: total / count for key, (total, count) in zip(keys, packed.view(-1, 2).tolist()) if count}


def _max(values: dict[str, float], device: torch.device) -> dict[str, float]:
    keys = sorted(values)
    packed = torch.tensor([float(values[key]) for key in keys], dtype=torch.float64, device=device)
    dist.all_reduce(packed, op=dist.ReduceOp.MAX)
    return dict(zip(keys, packed.tolist()))


def _step(ctx: Context, step: int, previous: _Pending | None) -> tuple[StepReport | None, _Pending]:
    """One POND optimizer step returning the previous step's report and new pending scoring."""
    c, a, parts = ctx.c, ctx.a, ctx.parts
    steps, timer, early = c.sampling.steps, {}, a.rollout_early_exit
    rollout_steps = (step - 1) % steps + 1 if early else steps
    online_depths = [
        ((step - 1) * a.online_samples_per_prompt + i) % steps + 1 if early else steps
        for i in range(a.online_samples_per_prompt)
    ]
    rank, p = ctx.session.identity.rank, ctx.local_prompts
    rows = ctx.stream.take(c.sampling.prompts_per_rollout)[rank * p : (rank + 1) * p]
    # The checkpoint's optimizer step reproduces this per-rank replay stream.
    replay_rng = torch.Generator(device=ctx.session.device).manual_seed(scoped_seed(c.seed, rank, step, "replay"))
    with _timed(timer, "rollout"):
        parts.scores.use_generator()
        rollout, online_buffer = _rollout(ctx, rows, online_depths, replay_rng)
    entries: list[MetricEntry] = []
    records: list[dict[str, object]] = []
    fake_depths: list[int] = []
    with _timed(timer, "score_update"):
        for inner in range(a.fake_steps):
            batch = online_buffer[inner % len(online_buffer)]
            fake_depths.append(batch.depth)
            score_entries, score_records = _score_update(ctx, rollout, batch.latents, batch.depth, inner)
            entries += score_entries
            records += score_records
    with _timed(timer, "generator_update"):
        replay = _select_replay(online_buffer, a.generator_replay_samples, p, replay_rng)
        del batch, online_buffer
        lr, generated, generator_entries = _generator_update(ctx, rollout, replay, rollout_steps, step, replay_rng)
        del replay
        entries += generator_entries
        # EMA=1 keeps the initial candidate/evaluation policy fixed.
        if a.ema_decay < 1:
            ctx.shadow.update(a.ema_decay)
    # Previous online rewards are logging-only: never gate this step's updates.
    report = None if previous is None else _finish_online(ctx, previous)
    metrics = _reduce_means(entries, ctx.session.device)
    metrics.update(_max({f"time/{key}_seconds": value for key, value in timer.items()}, ctx.session.device))
    metrics.update({
        "train/generator_lr": lr, "train/fake_lr": a.fake_lr, "pond/ema_decay": a.ema_decay,
        "pond/rollout_steps": rollout_steps, "pond/score_updates": parts.scores.updates,
        "pond/fake_rollout_steps_mean": sum(fake_depths) / len(fake_depths),
        "pond/bon_n": a.bon_n, "pond/buffer_size": c.sampling.samples_per_prompt,
        "pond/online_buffer_size": len(online_depths), "pond/cfg_scale": a.cfg_scale,
    })
    with ExitStack() as resources:
        scoring = resources.enter_context(ctx.family.scoring(c, parts, ctx.session.device))
        scoring.submit(generated, rollout.prompts, rollout.metadata)
        reference = RewardReference(rollout.prompts, rollout.raw, rollout.components, rollout.weighted, rollout.std)
        return report, _Pending(step, metrics, records, reference, rollout_steps, scoring, resources.pop_all())


def _finish_online(ctx: Context, pending: _Pending) -> StepReport:
    """The pending step's report: (step, metrics with online rewards, records)."""
    with pending.resources:
        started = time.monotonic()
        scores = pending.scoring.result()
        waited = time.monotonic() - started
    entries, records = _online_metrics(ctx, pending.reference, scores, pending.rollout_steps)
    device = ctx.session.device
    metrics = {
        **pending.metrics, **_reduce_means(entries, device),
        **_max({"time/online_score_seconds": waited}, device),
        **reward_metrics(gather_scores(ctx.session, scores), "train"),
    }
    return pending.step, metrics, [*pending.records, *records]


def _sample_rollouts(
    ctx: Context, policy: Policy, noise: torch.Tensor, rows: torch.Tensor, depth: int, *,
    keep_history: bool = False, replay_noise: str | None = None, indices: torch.Tensor | None = None,
) -> Iterator[tuple[int, torch.Tensor, RolloutHistory]]:
    """Shared EMA/online batching; yield each chunk immediately for async scoring."""
    micro = ctx.c.sampling.microbatch
    for start in range(0, len(rows), micro):
        history: RolloutHistory = [] if keep_history else None
        if replay_noise is not None:
            history = ReplayTrace(None if indices is None else indices[start : start + micro],
                                  fresh_noise=replay_noise == "random")
        chunk = ctx.family.rollout(policy, noise[start : start + micro], ctx.sigmas,
                                   rows[start : start + micro], steps=depth, generator=ctx.generator,
                                   history=history)
        yield start, chunk, history


def _online_rollout(
    ctx: Context, conditioning: object, p: int, depths: Sequence[int], replay_rng: torch.Generator
) -> list[OnlineBatch]:
    """Fill this step's online buffer, batching across samples as well as prompts."""
    family, parts, device = ctx.family, ctx.parts, ctx.sigmas.device
    replay = family.clean_replay and ctx.a.generator_replay_samples > 0 and not ctx.a.rollout_early_exit
    groups: dict[int, list[int]] = {}
    for index, depth in enumerate(depths):
        groups.setdefault(depth, []).append(index)
    buffer: list[OnlineBatch | None] = [None] * len(depths)
    parts.scores.use_generator()
    with inference_policy(parts.adapter, ctx.wrapped):
        policy = family.policy(parts.adapter, conditioning)
        for depth, indices in groups.items():
            rows = torch.arange(p, device=device).repeat(len(indices))
            noise = family.noise(ctx.c, len(rows), ctx.generator, device)
            chunks: list[torch.Tensor] = []
            cleans: list[torch.Tensor] = []
            replay_noise = ctx.a.generator_replay_noise_strategy if replay else None
            if replay_noise == "random" and ctx.a.generator_replay_clean_step is not None:
                replay_noise = None  # Historical runs indexed a fixed clean from the full history.
            nodes = None
            if replay and ctx.a.generator_renoise_time_strategy == "random" and depth > 1:
                nodes = torch.randint(depth, (len(rows),), device=device, generator=replay_rng)
            for _, chunk, history in _sample_rollouts(ctx, policy, noise, rows, depth,
                                                      keep_history=replay, replay_noise=replay_noise,
                                                      indices=nodes):
                chunks.append(chunk)
                if replay:
                    cleans.append(family.replay_clean(chunk, history, ctx.a.generator_replay_clean_step))
            online = torch.cat(chunks).split(p)
            clean: Sequence[torch.Tensor | None] = torch.cat(cleans).split(p) if replay else [None] * len(indices)
            node_batches: Sequence[torch.Tensor | None] = nodes.split(p) if nodes is not None else [None] * len(indices)
            for index, latents, replay_clean, nodes_for_batch in zip(indices, online, clean, node_batches):
                buffer[index] = OnlineBatch(depth, latents, replay_clean, nodes_for_batch)
    return [entry for entry in buffer if entry is not None]


def _rollout(
    ctx: Context, rows: Sequence[Prompt], depths: Sequence[int], replay_rng: torch.Generator
) -> tuple[Rollout, list[OnlineBatch]]:
    """Collect all EMA candidates and online score batches before any training."""
    session, c, a, parts, family = ctx.session, ctx.c, ctx.a, ctx.parts, ctx.family
    device, p, k, steps = session.device, len(rows), c.sampling.samples_per_prompt, c.sampling.steps
    prompts, metadata = [row.text for row in rows], [row.metadata for row in rows]
    conditioning = family.encode(c, parts, prompts)
    noise = family.noise(c, p * k, ctx.generator, device)
    candidate_rows = torch.arange(p, device=device).repeat_interleave(k)
    expanded_prompts = [x for x in prompts for _ in range(k)]
    expanded_metadata = [x for x in metadata for _ in range(k)]
    chunks: list[torch.Tensor] = []
    histories: list[torch.Tensor] = []
    with family.candidate_scoring(c, parts, device) as scoring:
        with inference_policy(parts.adapter, ctx.wrapped), ctx.shadow.use():
            policy = family.policy(parts.adapter, conditioning, on_chunk=scoring.on_chunk)
            for i, chunk, history in _sample_rollouts(
                ctx, policy, noise, candidate_rows, steps, keep_history=a.rollout_early_exit
            ):
                if isinstance(history, list):
                    histories.append(torch.stack(history, 1))
                chunks.append(chunk)
                scoring.submit(chunk, expanded_prompts[i : i + len(chunk)], expanded_metadata[i : i + len(chunk)])
        online_buffer = _online_rollout(ctx, conditioning, p, depths, replay_rng)
        scored: ScoreResult = scoring.result()
    candidates = torch.cat(chunks)
    trajectory = torch.cat(histories).view(p, k, steps, *noise.shape[1:]) if a.rollout_early_exit else None
    std = (
        batch_std(family.ranking_components(gather_scores(session, scored)), c.reward.weights)
        if a.reward_group_normalization else None
    )
    rollout = Rollout(
        prompts, metadata, conditioning, candidates.view(p, k, *noise.shape[1:]), trajectory,
        {name: value.view(p, k) for name, value in scored.raw.items()},
        {name: value.view(p, k) for name, value in family.ranking_components(scored).items()},
        scored.weighted.view(p, k), std,
    )
    return rollout, online_buffer


def _score_update(
    ctx: Context, rollout: Rollout, online: torch.Tensor, depth: int, inner: int
) -> tuple[list[MetricEntry], list[dict[str, object]]]:
    """Rank a random N-of-K subset per prompt; one FM step on each score LoRA."""
    c, a, parts, generator = ctx.c, ctx.a, ctx.parts, ctx.generator
    p, k = rollout.weighted.shape
    pool = rollout.candidates if rollout.trajectory is None else rollout.trajectory[:, :, depth - 1]
    fake_sets: list[list[tuple[torch.Tensor, float]]] = []
    bon_sets: list[list[tuple[torch.Tensor, float]]] = []
    entries: list[MetricEntry] = []
    records: list[dict[str, object]] = []
    for row in range(p):
        subset = torch.randperm(k, generator=generator, device=ctx.sigmas.device).cpu()[: a.bon_n]
        values = (
            subset_scores({n: v[row, subset] for n, v in rollout.components.items()}, c.reward.weights, rollout.std)
            if rollout.std is not None else rollout.weighted[row, subset]
        )
        top_pos, bottom_pos = ranked(values, a.bon_top_k, a.worst_bottom_k)
        top, bottom = subset[top_pos].tolist(), subset[bottom_pos].tolist()
        tops, bottoms = [pool[row, i] for i in top], [pool[row, i] for i in bottom]
        positive: list[float] | None = None
        negative: list[float] | None = None
        if a.optimality_reward_weighting:
            positive, negative = optimality_weights(values, top_pos, bottom_pos)
        fake_sets.append(fake_fm_samples(online[row], bottoms, a.fake_worst_mix_ratio, negative))
        bon_sets.append(bon_fm_samples(tops, positive))
        entries += [
            ("pond/bon_gain", values[top_pos].mean() - values.mean(), 1),
            ("pond/subset_all_tied_fraction", values.max() == values.min(), 1),
            ("pond/top_tied_fraction", (values == values.max()).sum() > 1, 1),
        ]
        for name, value in rollout.raw.items():
            entries += [
                (f"pond/selected/raw/{name}", value[row, top].mean(), 1),
                (f"pond/worst/raw/{name}", value[row, bottom].mean(), 1),
            ]
        record: dict[str, object] = {
            "kind": "bon", "inner": inner, "depth": depth, "prompt": rollout.prompts[row],
            "subset": subset.tolist(), "top": top, "bottom": bottom, "subset_scores": values.tolist(),
        }
        if a.optimality_reward_weighting:
            record.update(top_weights=positive, bottom_weights=negative)
        records.append(record)
    score_policy = ctx.family.policy(parts.scores.adapter, rollout.conditioning)
    for name, sets in (("fake", fake_sets), ("bon_fake", bon_sets)):
        parts.scores.activate(f"{name}_score")
        parts.scores.expect(f"{name}_score")
        loss, norm = fm_update(parts.scores, f"{name}_score", score_policy, sets,
                               shift=a.score_time_shift, generator=generator,
                               microbatch=a.fake_score_microbatch)
        entries += [(f"train/{name}_fm_loss", loss, 1), (f"train/{name}_grad_norm", norm, 1)]
    parts.scores.use_generator()
    parts.scores.updates += 1
    return entries, records


def _generator_update(
    ctx: Context, rollout: Rollout, replay: CachedReplay | None, rollout_steps: int,
    step: int, replay_rng: torch.Generator,
) -> tuple[float, torch.Tensor, list[MetricEntry]]:
    """One DMD step towards the BoN score, plus the optional guided-teacher DMD term."""
    c, a, parts, family, generator, sigmas = ctx.c, ctx.a, ctx.parts, ctx.family, ctx.generator, ctx.sigmas
    optimizer, p, warmup = ctx.optimizer, len(rollout.prompts), a.generator_warmup_steps
    lr = c.training.learning_rate * (min(step / warmup, 1.0) if warmup else 1.0)
    for group in optimizer.param_groups:
        group["lr"] = lr
    policy = family.policy(parts.adapter, rollout.conditioning)
    score_policy = family.policy(parts.scores.adapter, rollout.conditioning)
    teacher = None if parts.teacher is None else family.policy(parts.teacher, rollout.conditioning)
    replays = len(replay.inputs) // p if replay is not None else 0
    total, renoise_sigma = p * max(1, replays), sigmas[rollout_steps - 1]
    random_time = a.generator_renoise_time_strategy == "random"
    exact = a.generator_replay_noise_strategy == "exact"
    indices = None
    if random_time and rollout_steps > 1:
        indices = (replay.indices if replay is not None
                   else torch.randint(rollout_steps, (p,), generator=replay_rng, device=sigmas.device))
        renoise_sigma = sigmas[indices]
    generated: list[torch.Tensor] = []
    entries: list[MetricEntry] = []
    micro = c.training.microbatch
    for start in range(0, total, micro):
        rows = torch.arange(start, min(start + micro, total), device=sigmas.device) % p
        sync_ctx = (ctx.wrapped.no_sync() if isinstance(ctx.wrapped, DistributedDataParallel)
                    and start + micro < total else nullcontext())
        with sync_ctx:
            parts.scores.use_generator()
            parts.scores.expect_generator()
            sigma = renoise_sigma[start : start + len(rows)] if renoise_sigma.ndim else renoise_sigma
            nodes = None if indices is None else indices[start : start + len(rows)]
            if replay is not None:
                sample = family.replay_cached(
                    policy, replay.inputs[start : start + len(rows)], sigma, rows, exact=exact,
                    generator=replay_rng, sigmas=sigmas[: rollout_steps + 1], indices=nodes,
                    clean_step=a.generator_replay_clean_step,
                )
            else:
                sample = _fresh_generator_sample(ctx, policy, rows, rollout_steps, nodes)
            with torch.no_grad():
                noisy, time_tensor, _ = flow_pair(sample, shift=a.score_time_shift, generator=generator)
                parts.scores.activate("fake_score")
                parts.scores.expect("fake_score")
                fake = score_policy(noisy, time_tensor, rows)
                parts.scores.activate("bon_fake_score")
                parts.scores.expect("bon_fake_score")
                real = score_policy(noisy, time_tensor, rows)
                parts.scores.use_generator()
                teacher_velocity = None if teacher is None else teacher(noisy, time_tensor, rows)
                target, teacher_target, gap = generator_targets(
                    sample, noisy, time_tensor, fake, real, teacher_velocity
                )
            dmd = 0.5 * F.mse_loss(sample.float(), target)
            teacher_dmd = None if teacher_target is None else 0.5 * F.mse_loss(sample.float(), teacher_target)
            loss = dmd if teacher_dmd is None else dmd + a.teacher_loss_weight * teacher_dmd
            # Backward replays checkpointed blocks; routing must still be the generator here.
            parts.scores.expect_generator()
            (loss * len(rows) / total).backward()
        entries += [("train/generator_loss", loss.detach(), len(rows)),
                    ("train/dmd_loss", dmd.detach(), len(rows)),
                    ("train/dmd_score_gap_rms", gap, len(rows))]
        if teacher_dmd is not None:
            entries += [("train/teacher_dmd_loss", teacher_dmd.detach(), len(rows)),
                        ("train/weighted_teacher_dmd_loss", a.teacher_loss_weight * teacher_dmd.detach(), len(rows))]
        if replay is None:
            generated.append(sample.detach())
    norm = clip_grad_norm([q for group in optimizer.param_groups for q in group["params"]],
                          c.training.grad_clip, sharded=c.runtime.distributed == "fsdp")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    entries.append(("train/generator_grad_norm", norm, 1))
    entries.append(("pond/generator_replay_samples", replays, 1))
    if replay is not None:
        entries.extend(family.replay_metrics(a.generator_replay_clean_step, renoise_sigma, exact=exact))
    entries.append(("pond/generator_input_sigma", renoise_sigma.detach().mean(), renoise_sigma.numel()))
    return lr, (replay.endpoints if replay is not None else torch.cat(generated)), entries
