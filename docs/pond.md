# DiffusionPOND (Positive-Negative Distribution Matching)

POND fine-tunes a **few-step** generator by distribution matching towards the
Best-of-N subset of its own EMA samples. The training loop and update
helpers are model-independent; integrations include SD3.5-M + TensorArt's
4-step turbo LoRA and Wan2.1 T2V (rCM 1.3B, see
[wan-runner.md](wan-runner.md#wan21-t2v-rcm-13b)).

## Algorithm (one optimizer step)

1. **Rollout.** The EMA source samples K = `sampling.samples_per_prompt`
   candidates per prompt on the family's few-step grid. After restoring online
   weights, fill a separate online buffer with
   `algorithm.options.online_samples_per_prompt` samples per prompt (default 4),
   while candidate rewards are in flight. Both use the same
   `sampling.microbatch` loop, batching across candidates and prompts. Finish
   candidate scoring before training; retain detached online endpoints and,
   for full-depth Wan, penultimate clean predictions in this step's cache.
2. **Score updates** (`fake_steps` times). Per prompt, draw N = `bon_n` of the K
   candidates, rank them, and take one FM step on each score LoRA:
   - `fake_score`: online samples, mixed with the bottom-k at ratio
     `fake_worst_mix_ratio` (rho);
   - `bon_fake_score`: equally weighted top-k samples.
   Each score update takes one online sample per prompt in buffer order, wrapping
   around when exhausted. `fake_steps` controls only the number of score updates;
   it does not change the number of online samples. No rollout occurs here.
3. **Generator update.** One DMD step on an online sample:
   `target = x + t (v_fake - v_bon) / mean|x - x0_bon|`, loss `0.5 ||x - target||^2`.
   With `cfg_scale > 0` a second DMD term matches `fake_score` to the frozen
   original SD3.5-M with CFG `v_c + cfg_scale (v_c - v_u)` (i.e. standard
   guidance weight `w = cfg_scale + 1`).
4. **EMA.** The generator LoRA's EMA (`ema_decay`) is the next step's source.

Rewards are **group normalized** (`reward_group_normalization`, default on):
each component is centered within the sampled N and divided by its std over
all candidates of the step; components are combined by `reward.weights`.
`rollout_early_exit` cycles the generator over 1..steps Euler steps and trains
both scores using the selected online sample's depth and the matching EMA prefix.
Online buffer depths cycle over 1..steps by generated sample index, independently
of score update count. Equal-depth samples are batched together.

The two buffers live for one RL step and use their respective fixed weights.
Increasing `online_samples_per_prompt` increases rollout work and cache memory;
increasing `sampling.microbatch` changes batching, not either buffer's size.
For example, four online samples per prompt and six score updates use online
indices `0, 1, 2, 3, 0, 1`. With only two score updates, the remaining online
samples are still available for generator replay. `pond/online_buffer_size`
records the produced count per prompt.

## Optional optimality reward weighting

Set `algorithm.options.optimality_reward_weighting: true` to weight the selected
samples instead of using equal weights (the default is `false`). Selection,
rollouts and optimizer update counts are unchanged.

This option requires `reward_group_normalization: true`. Reuse the same
normalized composite score s used for ranking: center each component within the
prompt's N candidates, divide by its global candidate population std + 1e-4,
then combine with normalized reward weights. VideoReward's fixed calibration
remains internal to the reward. Do not normalize the composite score again.

- q = 0.5 + 0.5 * clip(s, -1, 1).
- Top-k weights are q / sum(q within top-k).
- Bottom-k weights are (1-q) / sum(1-q within bottom-k).

Equal candidate scores give q=0.5. The BoN score uses the top weights; the fake
score keeps online weight 1-rho and uses rho times the bottom weights. Per-prompt
weights still sum to one. A singleton selected set always has weight one.
Sample records include `top_weights` and `bottom_weights` alongside the existing
`subset_scores` when enabled.

## Video online trajectory reuse

For full-depth video training (`rollout_early_exit: false`), the rollout phase
caches each online batch's detached clean prediction immediately before the last
re-noising step (the third clean prediction for four-step sampling). All online
trajectories are collected before waiting for the EMA candidate rewards.
Generator parameters stay unchanged throughout score updates.

`algorithm.options.generator_replay_samples` controls the number of cached online
trajectories replayed per prompt. It is a positive integer, defaulting to 1
(unchanged behavior). The effective count is `min(requested, available caches)`
from this rollout, independent of `fake_steps`; requests above availability use
every cache. Smaller counts select distinct caches uniformly without replacement
per prompt. This option only controls reuse: it does not change rollout generation,
score updates, microbatch size, learning rate, or update frequency. Paths without
clean replay caches keep their existing generator update and report zero replays.

For each selected cache, the generator draws fresh FP32 Gaussian noise and forms
`state = (1 - sigma_last) * cached_clean + sigma_last * fresh_noise`.
It then runs the final generator call with gradients using the same last-step
sigma and prompt conditioning. For four-step sampling, each replay skips the
first three generator forwards.
The later DMD score-query noise and timestep are sampled independently as before.
Replays are packed in rollout-major order, retaining the original prompt indices,
and split by `training.microbatch`, including across replay boundaries. Each
microbatch loss is weighted by its sample count / (local prompts * replay count).
Gradients accumulate across all replays; clipping, the optimizer step, and EMA
update happen once. FSDP retains its existing per-microbatch gradient reductions.
Only the first replay per prompt is reward-scored for logging, so reward cost stays
unchanged. `pond/generator_replay_samples` records the effective replay count.

For example, `generator_replay_samples: 8` with four actual online caches replays
all four per prompt in one generator optimizer update. Normalization and the
logged replay count use four, not the requested eight.
Cache lifetime is one optimizer iteration; only the needed clean prediction is
retained, without graphs. Image and early-exit training retain their existing paths.

Moving all online sampling before score training changes RNG consumption order
relative to the former interleaved loop, but not the sample distributions, loss
weights or update counts. Sync and async scoring use the same RNG order; the
existing checkpointed sampling generator still determines restart state.
Delayed online reward metrics are collected after the following step's training,
not between rollout and FM updates. Their pending record holds only candidate
reward data, not the previous candidate latents, trajectory or conditioning.

## Networks

| Network | Weights | Trainable |
| --- | --- | --- |
| online generator | SD3.5-M + fused turbo LoRA (bf16) + generator LoRA | generator LoRA |
| EMA source | `PolicyShadow` of the generator LoRA (fp32) | EMA only |
| score models | separate copy of the fused base + `fake_score` / `bon_fake_score` LoRAs | both LoRAs |
| teacher (optional) | original SD3.5-M (bf16) | no |

## Code

| File | Contents |
| --- | --- |
| `algorithms/pond.py` | DMD target, FM pair, subset normalization, ranking, FM sample weights |
| `training/pond/updates.py` | Euler/re-noising rollouts, `ScoreModels`, FM/DMD update helpers |
| `training/pond/loop.py` | shared loop, stage ordering, checkpoint/EMA lifecycle and the `Family` contract |
| `backends/sd3.py` | SD3 model hooks: turbo-fused base, T5/CLIP conditioning, image scoring and evaluation |
| `backends/wan_t2v.py` | Wan model hooks: weights, UMT5, schedule, video scoring, FSDP and evaluation |

Everything else is shared infrastructure: SD3 adapter/text encoder, image
rewards, DDP session and checkpoint, prompt stream, evaluation manifests, cost
clock and `metrics.jsonl`/W&B export.

## Environments

| Interpreter | Role |
| --- | --- |
| main (`uv sync --locked --extra diffusers --extra image-rewards --extra ocr`) | trainer for PickScore, GenEval and multi-reward |
| GenEval worker (`GENEVAL_PYTHON`) | torch 2.1.2/cu121, mmcv-full 1.7.2, mmdet 2.28.2, open-clip 2.31.0, clip-benchmark 1.6.1, numpy 1.26.0, Pillow 12.2.0, opencv-python-headless |
| OCR trainer | the main lock plus `numpy<2`, `paddleocr==2.9.1`, `paddlepaddle==2.6.2`; its own interpreter runs the Paddle worker |

Headless hosts need `opencv-python-headless` (no libGL). Build each reward
bundle and manifest as in [geneval.md](geneval.md) and [sd3-ocr.md](sd3-ocr.md),
and the prompt manifests with `python -m visual_rl.prepare_data`.

## Run

```bash
visual-rl --config configs/pond/image/base/sd35m_turbo_pickscore.yaml --nproc-per-node 8
```

`configs/pond/` also has GenEval, OCR and four-reward variants; they need the
reward worker bundles in [geneval.md](geneval.md) and [sd3-ocr.md](sd3-ocr.md).
Training is DDP (`torchrun`, any world size, including one GPU).

## Logs

`metrics.jsonl` (one record per optimizer step) adds, beyond the shared
`train/reward*`, cost and timing fields:

- losses/norms: `train/{generator,dmd,teacher_dmd}_loss`, `train/{fake,bon_fake}_fm_loss`,
  `train/{generator,fake,bon_fake}_grad_norm`, `train/dmd_score_gap_rms`, `train/generator_lr`;
- selection: `pond/{candidate,selected,worst,online}/raw/<reward>`,
  `pond/online_minus_candidate/raw/<reward>`, `pond/bon_gain`,
  `pond/online_normalized`;
- signal health: `pond/subset_all_tied_fraction`, `pond/top_tied_fraction`,
  `pond/candidate_unique_fraction` (discrete rewards such as GenEval tie often);
- schedule: `pond/rollout_steps`, `pond/fake_rollout_steps_mean`, `pond/score_updates`;
- phase time: `time/{rollout,score_update,generator_update,online_score}_seconds`.
  `rollout` covers EMA candidates, all online score samples and candidate reward
  collection; `score_update` covers only FM training. The former
  `time/candidates_seconds` field is replaced by `time/rollout_seconds`.

`pond/samples-rank-*.jsonl` records every subset (indices, scores, top/bottom)
and every prompt's candidate and online raw rewards.
`train/reward*` is the online generator's reward, comparable to other algorithms.

## Optional Wan CFG teacher

`configs/pond/video/cfg_teacher_ablation/mqta13_gray_bon8_rho05_teacher05_32gpu.yaml`
inherits the 32-GPU rCM generator baseline and adds a frozen Wan2.1-1.3B base
teacher. Generator, score adapters, EMA, candidates and evaluation remain unchanged.

- `model.options.teacher_checkpoint` and `teacher_revision` identify the separate
  teacher transformer. The VAE and text encoder are reused, with no teacher LoRA.
- `algorithm.options.cfg_scale` retains the existing **standard CFG minus one**
  convention. This configuration sets it to 4, i.e. standard CFG 5, matching
  rCM `rcm/configs/experiments/rcm/wan2pt1_t2v.py` (`teacher_guidance=5.0`).
  Its negative prompt follows the ART native Wan evaluation recipe.
- `teacher_loss_weight: 0.5` gives `L = L_bon_dmd + 0.5 * L_teacher_dmd`.
  The shared default is 1, preserving existing image configurations.
- Both DMD terms use the same noisy sample and timestep. The teacher is frozen,
  eval-only, and called under no_grad. Each rank holds an FP32 teacher replica
  (about 5.3 GiB of weights), with BF16 autocast and the shared FA3/compile setup.
- `train/teacher_dmd_loss` logs the unweighted loss;
  `train/weighted_teacher_dmd_loss` logs its contribution to generator loss.

CFG is confined to the teacher: the generator still samples without CFG.

Validation (2026-11-02): 60 CPU regression/oracle tests passed. An eight-H200
FSDP2/FA3/compile smoke completed one real update with N=8 and four score
updates at 17 frames, 256x448. Teacher loss 0.81432246 contributed 0.40716123;
generator loss was 0.48589052 and its gradient norm was finite/nonzero.
Artifacts: `outputs/validation/wan_pond_teacher_20261102`. This validates the
integration, not full-resolution 32-GPU memory or steady-state throughput.
