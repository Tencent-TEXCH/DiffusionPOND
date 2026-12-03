"""Configuration validation for Wan2.1 T2V POND and shared video settings."""

from __future__ import annotations

from math import atan, isfinite

from visual_rl.config import ConfigError, Experiment
from visual_rl.models.finetune import FineTuneConfig
from visual_rl.models.wan_anyflow import flowmap_schedule
from visual_rl.schema.wan import activation_checkpoint_policy, attention_backend
from visual_rl.training.pond.options import fail_if, options, validate_algorithm

POND_MODEL_KEYS = {
    "base_checkpoint",
    "base_revision",
    "native_root",
    "finetune",
    "ffmpeg",
    "ffprobe",
    "allow_tf32",
}
POND_OPTIONAL_MODEL_KEYS = {
    "rollout_mode",
    "gradient_checkpointing",
    "teacher_checkpoint",
    "teacher_revision",
    "compile",
    "cudnn_attention",
    "vae_cuda_graph",
    "async_reward",
    "fsdp_reshard_after_forward",
    "attention_backend",
    "activation_checkpoint_policy",
}


def validate_compile(c: Experiment) -> None:
    if type(c.model.options.get("fsdp_reshard_after_forward", True)) is not bool:
        raise ConfigError("fsdp_reshard_after_forward must be boolean")
    policy = activation_checkpoint_policy(c.model.options)
    backend = attention_backend(c.model.options)
    if policy in ("attention", "mm") and c.runtime.distributed != "fsdp":
        raise ConfigError("selective checkpoint policies require FSDP")
    if type(c.model.options.get("vae_cuda_graph", False)) is not bool:
        raise ConfigError("model.options.vae_cuda_graph must be boolean")
    if "compile" in c.model.options and (
        type(c.model.options["compile"]) is not bool
        or (c.model.options["compile"] and c.runtime.distributed == "fsdp" and backend != "fa3")
    ):
        raise ConfigError(
            "model.options.compile must be boolean; FSDP compile currently requires attention_backend=fa3"
        )


def validate_video_settings(c: Experiment) -> None:
    """Shared Wan video/precision/reward contract for bidirectional and streaming RL."""
    m, s = c.model.options, c.sampling
    validate_compile(c)
    fail_if(c.runtime.distributed != "fsdp", "Wan POND requires FSDP")
    fail_if(type(m.get("async_reward", False)) is not bool, "async_reward must be boolean")
    fail_if(type(m["allow_tf32"]) is not bool, "allow_tf32 must be boolean")
    fail_if(
        c.reward.name != "video_reward"
        or set(c.reward.options) - {"mq_grayscale", "source_fps"} != {"backbone"}
        or set(c.reward.weights) != {"VQ", "MQ", "TA"},
        "VideoReward requires backbone and VQ/MQ/TA weights",
    )
    fail_if(
        type(c.reward.options.get("mq_grayscale", False)) is not bool,
        "mq_grayscale must be boolean",
    )
    source_fps = c.reward.options.get("source_fps", c.sampling.fps)
    if type(source_fps) not in (int, float) or not 0 < source_fps < float("inf"):
        raise ConfigError("reward.options.source_fps must be positive and finite")
    try:
        FineTuneConfig(**m["finetune"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"invalid Wan POND model settings: {exc}") from exc
    fail_if(s.frames < 5 or (s.frames - 1) % 4, "Wan frames must have form 4n+1")
    fail_if(
        any(
            v % 16
            for v in (s.height, s.width, c.evaluation.height or s.height, c.evaluation.width or s.width)
        ),
        "Wan dimensions must divide by 16",
    )
    fail_if(c.evaluation.fps != s.fps or not isfinite(s.fps), "train and eval video FPS must be identical")


def validate_pond(c: Experiment) -> None:
    m, s, a = c.model.options, c.sampling, options(c)
    fail_if(c.task != "t2v" or c.model.name != "wan_t2v", "Wan POND integrates wan_t2v T2V")
    validate_algorithm(
        c,
        "fsdp",
        separate_eval_schedule=m.get("rollout_mode") == "anyflow",
        supports_generator_renoise=True,
    )
    fail_if(
        c.training.allow_tf32 is not None,
        "native video uses model.options.allow_tf32, not training.allow_tf32",
    )
    optional_keys = POND_OPTIONAL_MODEL_KEYS
    if m.get("rollout_mode") == "anyflow":
        optional_keys = optional_keys | {"anyflow_sampler"}
    fail_if(
        set(m) - optional_keys != POND_MODEL_KEYS,
        f"model.options requires {sorted(POND_MODEL_KEYS)} (optional {sorted(optional_keys)})",
    )
    validate_video_settings(c)
    if a.cfg_scale:
        fail_if(
            any(
                not isinstance(m.get(key), str) or not m[key].strip()
                for key in ("teacher_checkpoint", "teacher_revision")
            ),
            "CFG teacher requires explicit teacher_checkpoint and teacher_revision",
        )
        fail_if(not a.negative_prompt.strip(), "CFG teacher requires a nonempty negative_prompt")
    else:
        fail_if(
            any(key in m for key in ("teacher_checkpoint", "teacher_revision")),
            "teacher assets require cfg_scale > 0",
        )
    use_cache = a.generator_replay_samples > 0 and not a.rollout_early_exit
    use_clean = (
        use_cache
        and a.generator_replay_noise_strategy == "random"
        and a.generator_replay_clean_step is not None
    )
    fail_if(
        use_clean and not -s.steps <= a.generator_replay_clean_step <= s.steps,
        "generator_replay_clean_step is outside the configured rollout",
    )
    mode = m.get("rollout_mode", "rcm")
    fail_if(mode not in ("rcm", "anyflow"), "POND rollout_mode must be rcm or anyflow")
    if mode == "anyflow":
        fail_if(
            set(s.options) not in ({"shift"}, {"sigmas"}),
            "AnyFlow requires sampling.options.shift or explicit sampling.options.sigmas",
        )
        try:
            flowmap_schedule(s.steps, **s.options)
        except ValueError as error:
            raise ConfigError(str(error)) from error
        sampler = m.get("anyflow_sampler", "renoise")
        fail_if(sampler not in ("flowmap", "renoise"), "anyflow_sampler must be flowmap or renoise")
        fail_if(
            use_clean and sampler == "flowmap" and a.generator_replay_clean_step != -1,
            "Flow-map rollout only caches the final clean endpoint; use generator_replay_clean_step=-1",
        )
        fail_if(a.rollout_early_exit, "AnyFlow uses complete trajectories")
        fail_if(
            c.evaluation.sampling_steps not in (None, s.steps)
            and "sigmas" in s.options
            and c.evaluation.shift is None,
            "AnyFlow requires evaluation.shift to change step count from an explicit training grid",
        )
        return
    fail_if(
        set(s.options) != {"sigma_max", "rollout_mid_angles"},
        "Wan POND requires sigma_max and rollout_mid_angles",
    )
    maximum, angles = s.options["sigma_max"], s.options["rollout_mid_angles"]
    fail_if(
        type(maximum) not in (int, float) or not isfinite(maximum) or maximum <= 0,
        "sigma_max must be positive and finite",
    )
    fail_if(
        type(s.steps) is not int
        or s.steps < 1
        or not isinstance(angles, list)
        or len(angles) != s.steps - 1
        or any(type(t) not in (int, float) or not isfinite(t) for t in angles)
        or any(x <= y for x, y in zip([atan(maximum), *angles], [*angles, 0.0])),
        "rollout_mid_angles must contain sampling.steps - 1 decreasing positive angles",
    )
    fail_if(
        c.evaluation.sampling_steps not in (None, s.steps)
        or c.evaluation.shift is not None
        or s.guidance_scale != 1,
        "rCM POND requires a shared train/eval angle schedule and no sampling CFG",
    )
