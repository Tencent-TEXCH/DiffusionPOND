"""Configuration for online best-of-N distribution matching."""

from dataclasses import dataclass

from verl.base_config import BaseConfig


POLICY_STATE_ADAPTERS = ("default", "old", "fake_score", "bon_fake_score")


@dataclass
class BoNDMDConfig(BaseConfig):
    # Opt in to an independent pretrained-LoRA-merged generator with fresh residual LoRA.
    merge_pretrained_lora: bool = False
    generator_target_modules: list[str] | None = None
    generator_lora_rank: int | None = None
    generator_lora_alpha: float | None = None
    bon_n: int = 4
    buffer_size: int = 8
    top_k: int = 1
    bottom_k: int = 1
    reward_group_normalization: bool = True
    optimality_reward_weighting: bool = False
    clean_trajectory_replay: bool = True
    rollout_early_exit: bool = False
    online_reward: bool = True
    sample_log: bool = True
    cfg_scale: float = 0.0
    base_dmd_weight: float = 0.0
    # Generate independent online targets before score updates.
    score_online_rollout: bool = True
    preserve_attention_blocks: int = 0
    # Current-step online pool, independent of score update and replay counts.
    online_samples_per_prompt: int = 4
    # Average this many distinct available clean caches in one generator update.
    generator_replay_samples: int = 1
    generator_renoise_time_strategy: str = "last"
    generator_replay_noise_strategy: str = "random"
    # Maximum replays per forward; None batches all available selected replays.
    generator_replay_chunk_size: int | None = None
    score_updates: int = 4
    fake_worst_mix_ratio: float = 0.0
    score_lr: float = 1e-4
    # None batches all selected targets in the actor microbatch; cap for VRAM.
    score_micro_batch_size: int | None = None
    # Opt-in H3 DiT packing; requires FA3 varlen, SP=1, and eager execution.
    packed_forward: bool = False
    # Retain full FSDP parameters for one no-grad rollout; increases peak VRAM.
    online_sample_keep_unsharded: bool = True
    score_keep_unsharded: bool = True
    # Per-modality mean losses are summed, independent of latent element counts.
    video_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0
    dmd_epsilon: float = 1e-6
    # Project DMD updates orthogonal to the student/fake endpoint residual.
    dmd_projection: bool = True

    def __post_init__(self):
        if self.generator_renoise_time_strategy not in ("last", "random"):
            raise ValueError("generator_renoise_time_strategy must be last or random")
        if self.generator_replay_noise_strategy not in ("exact", "random"):
            raise ValueError("generator_replay_noise_strategy must be exact or random")
        if self.generator_replay_noise_strategy == "exact" and (
            not self.clean_trajectory_replay or self.rollout_early_exit
        ):
            raise ValueError("Exact replay noise requires clean trajectory replay with a full rollout")
        overrides = (self.generator_target_modules, self.generator_lora_rank, self.generator_lora_alpha)
        if any(x is not None for x in overrides) and not self.merge_pretrained_lora:
            raise ValueError("Generator LoRA overrides require merge_pretrained_lora")
        if self.generator_lora_rank is not None and (type(self.generator_lora_rank) is not int or self.generator_lora_rank < 1):
            raise ValueError("generator_lora_rank must be a positive integer")
        if self.generator_lora_alpha is not None and not 0 < self.generator_lora_alpha < float("inf"):
            raise ValueError("generator_lora_alpha must be finite and positive")
        if self.generator_target_modules is not None:
            if not self.merge_pretrained_lora:
                raise ValueError("generator_target_modules requires merge_pretrained_lora")
            if not self.generator_target_modules or any(not isinstance(x, str) or not x for x in self.generator_target_modules):
                raise ValueError("generator_target_modules must be a nonempty list of module names")
        if self.preserve_attention_blocks < 0:
            raise ValueError("preserve_attention_blocks must be nonnegative")
        weights = (self.video_loss_weight, self.audio_loss_weight)
        if any(not 0 <= w < float("inf") for w in weights) or not any(weights):
            raise ValueError("Video/audio loss weights must be finite, nonnegative, and not both zero.")
        if not 1 <= self.bon_n <= self.buffer_size:
            raise ValueError("BoNDMD requires 1 <= bon_n <= buffer_size.")
        if not 1 <= self.top_k <= self.bon_n:
            raise ValueError("top_k must lie in [1, bon_n].")
        if self.optimality_reward_weighting and not self.reward_group_normalization:
            raise ValueError("Optimality weighting requires reward_group_normalization.")
        if not 0 <= self.base_dmd_weight < float("inf"):
            raise ValueError("base_dmd_weight must be finite and nonnegative.")
        if self.cfg_scale < 0:
            raise ValueError("cfg_scale must be nonnegative.")
        if not 1 <= self.bottom_k <= self.bon_n:
            raise ValueError("BoNDMD requires 1 <= bottom_k <= bon_n.")
        if self.score_micro_batch_size is not None and self.score_micro_batch_size < 1:
            raise ValueError("score_micro_batch_size must be positive or None.")
        if self.generator_replay_chunk_size is not None and (
            type(self.generator_replay_chunk_size) is not int or self.generator_replay_chunk_size < 1
        ):
            raise ValueError("generator_replay_chunk_size must be a positive integer or None")
        for name in ("online_samples_per_prompt", "generator_replay_samples", "score_updates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not 0 <= self.fake_worst_mix_ratio <= 1:
            raise ValueError("fake_worst_mix_ratio must lie in [0, 1].")
        if any(v is not None and not 0 < v < float("inf") for v in
               (self.score_lr, self.dmd_epsilon)):
            raise ValueError("score_lr and dmd_epsilon must be positive.")
