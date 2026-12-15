"""BoNDMD math and candidate-buffer preparation (no model or reward dependencies)."""

import torch


def check_replay_version(version, cfg, depth):
    if version is None:
        if depth > 1 and (cfg.generator_renoise_time_strategy == "random" or
                          cfg.generator_replay_noise_strategy == "exact"):
            raise ValueError("Historical checkpoint used a fixed predecessor. Resume using its frozen code.")
    elif version != "2":
        raise ValueError(f"Unsupported BoNDMD replay checkpoint version: {version}")


def cache_replay_nodes(cfg, depth):
    """One-step fresh-noise training historically uses one fresh gradient forward."""
    return cfg.clean_trajectory_replay and not cfg.rollout_early_exit and (
        depth > 1 or cfg.generator_replay_noise_strategy == "exact"
    )


def replay_nodes(strategy, depth, shape, seed):
    if depth < 1 or strategy not in {"last", "random"}:
        raise ValueError("Expected a positive rollout depth and a last/random time policy")
    if strategy == "last" or depth == 1:
        return torch.full(shape, depth - 1, dtype=torch.long)
    rng = torch.Generator(device="cpu")
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    return torch.randint(depth, shape, generator=rng, device="cpu")


def shifted_sigma(u, shift):
    return shift * u / (1 + (shift - 1) * u)


def sigma_grid(steps, shift, device="cpu", *, base_schedule):
    """Shift explicit model RF boundaries in float64, then return float32."""
    if steps < 1 or shift is None or not 0 < shift < float("inf"):
        raise ValueError("steps and shift must be finite and positive")
    if base_schedule is None:
        raise ValueError("An explicit model base_schedule is required")
    positions = torch.as_tensor(base_schedule, dtype=torch.float64, device=device)
    if (
        positions.ndim != 1
        or len(positions) != steps + 1
        or not torch.isfinite(positions).all()
        or positions[0] != 1
        or positions[-1] != 0
        or not (positions[:-1] > positions[1:]).all()
    ):
        raise ValueError("base_schedule must have steps+1 finite, strictly decreasing positions from 1 to 0")
    return shifted_sigma(positions, shift).to(torch.float32)


def normalize_components(components, weights, std=None):
    """Center per prompt, scale by the global candidate population, then combine.

    Input is [prompts, candidates, components]. Computing std before actor/DP
    splitting keeps the reward definition independent of microbatch geometry.
    """
    values = components.double()
    weights = torch.as_tensor(weights, dtype=torch.float64, device=values.device)
    if not torch.isfinite(values).all() or not torch.isfinite(weights).all():
        raise ValueError("Nonfinite reward components or weights")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Normalized ranking requires nonnegative weights with positive sum")
    if std is None:
        std = values.flatten(0, 1).std(dim=0, unbiased=False) + 1e-4
    centered = values - values.mean(dim=1, keepdim=True)
    return ((centered / std * weights).sum(-1) / weights.sum()).float(), std


def select_candidates(rewards, n, generator=None, bottom_k=1, top_k=1):
    """Random N-of-buffer followed by stable Top-k/Bottom-k, independently per prompt."""
    if rewards.ndim != 2 or not 1 <= n <= rewards.shape[1]:
        raise ValueError("Expected [prompts, buffer_size] rewards and N <= buffer_size")
    if not 1 <= bottom_k <= n or not 1 <= top_k <= n:
        raise ValueError("top_k and bottom_k must lie in [1, N]")
    if not torch.isfinite(rewards).all():
        raise ValueError("Nonfinite BoNDMD candidate rewards")
    subset = torch.rand(rewards.shape, device=rewards.device, generator=generator).argsort(dim=1)[:, :n]
    scores = rewards.gather(1, subset)
    top_pos = scores.argsort(dim=1, descending=True, stable=True)[:, :top_k]
    bottom_pos = scores.argsort(dim=1, stable=True)[:, :bottom_k]
    return subset.gather(1, top_pos), subset.gather(1, bottom_pos), scores, subset


def selected_weights(scores, subset, selected, *, positive, optimality=False):
    """Per-prompt selected-set weights; total mass is one, including all-tied sets."""
    if not optimality:
        return torch.full(selected.shape, 1 / selected.shape[1], device=scores.device)
    # Subset centering is equivalent to centering each component before summing.
    centered = scores.double() - scores.double().mean(1, keepdim=True)
    q = 0.5 + 0.5 * centered.clamp(-1, 1)
    mass = q if positive else 1 - q
    positions = (selected[:, :, None] == subset[:, None, :]).long().argmax(-1)
    mass = mass.gather(1, positions)
    return (mass / mass.sum(1, keepdim=True)).float()


def flow_pair(clean, video_dim, video_shift=12.0, audio_shift=2.0):
    """Noise packed [video, audio] latents using one uniform draw per sample.

    Return per-coordinate RF times so FM interpolation and DMD use the same
    video/audio shifts. H3's network time is 1 - t for each stream.
    """
    if clean.ndim != 2 or not 0 < video_dim < clean.shape[1]:
        raise ValueError("Expected packed [batch, video_dim + audio_dim] latents")
    if min(video_shift, audio_shift) <= 0:
        raise ValueError("Video and audio time shifts must be positive")
    clean = clean.detach().float()
    noise = torch.randn_like(clean)
    u = torch.rand(clean.shape[0], 1, device=clean.device)
    video_t = shifted_sigma(u, video_shift)
    audio_t = shifted_sigma(u, audio_shift)
    t = torch.cat((video_t.expand(-1, video_dim), audio_t.expand(-1, clean.shape[1] - video_dim)), dim=1)
    return (1 - t) * clean + t * noise, t, noise - clean


def dmd_loss(generated, noisy, t, fake_velocity, bon_velocity, epsilon=1e-6, *, projected=True):
    """PDMD for one modality [batch, ...]; only generated gets gradients.

    Remove the student/fake endpoint residual component before the original
    normalization. ``direction`` is a target displacement (minus the gradient).
    Set projected=False for the original BoNDMD objective.
    """
    with torch.no_grad():
        bon_x0 = noisy.float() - t * bon_velocity.float()
        weight = (generated.detach().float() - bon_x0).abs().flatten(1).mean(1)
        weight = weight.view(-1, *([1] * (generated.ndim - 1))) + epsilon
        direction = t * (fake_velocity.float() - bon_velocity.float())
        if projected:
            # PDMD Eq. 4: https://github.com/ZeamoxWang/pdmd/blob/main/src/pdmd/objectives.py
            residual = generated.detach().float() - (noisy.float() - t * fake_velocity.float())
            dims = tuple(range(1, generated.ndim))
            coefficient = (direction * residual).sum(dims, keepdim=True) / (
                residual.square().sum(dims, keepdim=True) + 1e-8
            )
            direction = direction - coefficient * residual
        direction = direction / weight
        # FP64 surrogate subtraction preserves small DMD directions (vforge).
        target = generated.detach().double() + direction.double()
    return 0.5 * (generated.double() - target).square().mean(), direction.square().mean().sqrt()


def prepare_buffer(batch, rewards, config):
    cfg = config.actor_rollout_ref.model.bondmd
    size = cfg.buffer_size
    if config.actor_rollout_ref.rollout.n != size or len(batch) % size:
        raise ValueError("BoNDMD rollout.n must equal buffer_size, with complete prompt groups")
    uids = batch.non_tensor_batch["uid"].reshape(-1, size)
    if not (uids == uids[:, :1]).all():
        raise ValueError("BoNDMD candidates are not grouped by prompt uid")
    if not torch.isfinite(rewards).all():
        raise ValueError("Cannot train BoNDMD with nonfinite rewards")
    for key, values in batch.non_tensor_batch.items():
        if key.startswith("reward/") and key.endswith("/errors") and any(values):
            raise RuntimeError(f"Reward failures in {key}; refusing candidate selection")
    latents = batch.batch["latents_clean"]
    pool = latents.reshape(-1, size, *latents.shape[1:])
    rewards = rewards.reshape(-1, size)
    result = batch[torch.arange(0, len(batch), size)]
    result.batch["bondmd_prompt_index"] = torch.arange(len(result))
    result.batch["candidate_latents"] = pool
    if cfg.rollout_early_exit:
        if "bondmd_trajectory" not in batch.batch:
            raise ValueError("Early-exit BoNDMD requires candidate clean trajectories from rollout")
        trajectory = batch.batch["bondmd_trajectory"]
        result.batch["candidate_trajectory"] = trajectory.reshape(-1, size, *trajectory.shape[1:])
        result.batch.pop("bondmd_trajectory", None)
    result.batch["candidate_rewards"] = rewards
    result.batch["sample_level_scores"] = rewards.mean(1, keepdim=True)
    component_names, component_weights = [], []
    functions = config.reward.reward_functions
    for name, spec in functions.items():
        weight = float(spec.get("weight", 1.0))
        if weight < 0 and cfg.reward_group_normalization:
            raise ValueError("Normalized BoNDMD requires nonnegative reward weights")
        if weight <= 0:
            continue
        key = "reward/" + name
        if key not in batch.non_tensor_batch:
            if cfg.reward_group_normalization:
                raise ValueError(f"Missing reward component {key} for normalized BoNDMD ranking")
            continue
        values = torch.as_tensor(batch.non_tensor_batch[key].astype(float)).reshape(-1, size).float()
        result.batch["candidate_reward_" + name] = values
        component_names.append(name)
        component_weights.append(weight)
    if cfg.reward_group_normalization:
        if not component_names:
            raise ValueError("Normalized BoNDMD requires configured reward components")
        components = torch.stack([result.batch["candidate_reward_" + n] for n in component_names], -1)
        ranking, std = normalize_components(components, component_weights)
        result.batch["candidate_ranking_rewards"] = ranking
        # Retain the exact population scale for paired online diagnostics.
        for i, name in enumerate(component_names):
            result.batch["candidate_reward_std_" + name] = std[i].float().expand(len(result)).clone()
    return result


def online_reward_metrics(candidates, extra, config):
    """Report raw paired rewards and reuse the exact candidate population scale."""
    metrics, normalized, total_weight = {}, None, 0.0
    for name, spec in config.reward.reward_functions.items():
        weight = float(spec.get("weight", 1.0))
        if weight <= 0:
            continue
        key = "reward/" + name
        values = torch.as_tensor(extra[key], dtype=torch.float64)
        if not torch.isfinite(values).all() or any(extra.get(key + "/errors", [])):
            raise RuntimeError(f"Online reward failed: {key}")
        reference = candidates.batch["candidate_reward_" + name].double()
        delta = values - reference.mean(1)
        metrics["bondmd/online/raw/" + name] = values.mean().item()
        metrics["bondmd/online_minus_candidate/raw/" + name] = delta.mean().item()
        if config.actor_rollout_ref.model.bondmd.reward_group_normalization:
            term = weight * delta / candidates.batch["candidate_reward_std_" + name]
            normalized = term if normalized is None else normalized + term
            total_weight += weight
    if normalized is not None:
        metrics["bondmd/online_normalized"] = (normalized / total_weight).mean().item()
    return metrics


def attach_online_targets(candidates, online, config, step):
    """Keep K fresh online samples separate from the EMA selection buffer."""
    cfg = config.actor_rollout_ref.model.bondmd
    count = cfg.online_samples_per_prompt
    if len(online) != len(candidates) * count:
        raise ValueError("Incomplete online rollout targets")
    uids = online.non_tensor_batch["uid"].reshape(-1, count)
    if not (uids == candidates.non_tensor_batch["uid"][:, None]).all():
        raise ValueError("Online rollout prompt alignment mismatch")
    if online.meta_info.get("bondmd_policy") != "default" or online.meta_info.get("bondmd_step") != step:
        raise ValueError("Online targets have the wrong policy or stale version")
    versions = online.non_tensor_batch.get("global_steps")
    if versions is None or not (versions == step).all():
        raise ValueError("Rollout server did not confirm the requested online weight version")
    for key in (
        "latent_meta", "train_timesteps", "condition_video_rows", "condition_audio_rows", "keyframe_frame_indices"
    ):
        if key in candidates.batch:
            actual = online.batch[key].reshape(len(candidates), count, *online.batch[key].shape[1:])
            expected = candidates.batch[key][:, None].expand_as(actual)
            if not torch.equal(actual, expected):
                raise ValueError(f"Online rollout conditioning mismatch: {key}")
    targets = online.batch["latents_clean"].reshape(len(candidates), count, -1)
    if targets.shape[2:] != candidates.batch["candidate_latents"].shape[2:] or not torch.isfinite(targets).all():
        raise ValueError("Invalid online latent geometry or nonfinite values")
    candidates.batch["score_online_latents"] = targets
    candidates.batch["score_online_policy"] = torch.zeros(len(candidates), dtype=torch.long)
    candidates.batch["score_online_step"] = torch.full((len(candidates),), step, dtype=torch.long)
    if cfg.rollout_early_exit:
        trajectory = online.batch["bondmd_trajectory"]
        candidates.batch["score_online_trajectory"] = trajectory.reshape(len(candidates), count, *trajectory.shape[1:])
    if cache_replay_nodes(cfg, config.actor_rollout_ref.model.pipeline.num_inference_steps):
        replay = online.batch["bondmd_online_replay"].reshape(len(candidates), count, -1)
        if replay.shape != targets.shape or not torch.isfinite(replay).all():
            raise ValueError("Invalid cached replay source")
        if "bondmd_replay_node" not in online.batch and (
            cfg.generator_replay_noise_strategy == "exact" or cfg.generator_renoise_time_strategy == "random"
        ):
            raise ValueError("The sampler did not return the requested replay nodes")
        candidates.batch["score_online_replay"] = replay
        if "bondmd_replay_node" in online.batch:
            nodes = online.batch["bondmd_replay_node"].reshape(len(candidates), count)
            depth = config.actor_rollout_ref.model.pipeline.num_inference_steps
            if nodes.dtype != torch.long or torch.any((nodes < 0) | (nodes >= depth)):
                raise ValueError("Online generator replay node outside training grid")
            candidates.batch["score_online_nodes"] = nodes
