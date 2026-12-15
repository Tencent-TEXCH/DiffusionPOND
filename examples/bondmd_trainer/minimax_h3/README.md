# Pika-H3-Flex BoNDMD

This recipe uses the existing H3 task data, async rollout/reward loop, vLLM-Omni
encoders/VAEs and tensor parallelism, FSDP2 actor, adapter weight sync, checkpoint
manager, and console/TensorBoard logging. It supports **T2VA and FL2VA**.

## Pika-H3-Flex: canonical configuration

`run_minimax_h3.py` reads one Hydra configuration. Model paths, data paths,
output location, reward endpoint and sampling settings belong in YAML; no shell
environment variables or separate manifest/step flags are used.

For example, save `pika_replay4.yaml` in your experiment configuration directory:

```yaml
defaults:
  - bondmd_h3
  - _self_
model_root: /path/to/MiniMax-H3
pika_root: /path/to/Pika-H3-Flex/fl2va
dataset_root: /path/to/prepared/parquet
output_root: /path/to/new/run
reward_endpoint: http://reward-host:8123
sampling:
  num_inference_steps: 2
  base_schedule: [1, 0.75, 0]
actor_rollout_ref:
  model:
    bondmd:
      generator_replay_samples: 4
```

Run it with the standard Hydra configuration options:

```bash
bash examples/bondmd_trainer/minimax_h3/va_judger/train_pika_h3_flex_480p.sh \
  --config-dir /path/to/experiment-configs --config-name pika_replay4
```

`pika_root` supplies both `adapter.safetensors` and `manifest.json`.
`pika_manifest` and `actor_rollout_ref.model.lora_adapter_path` can be set explicitly
if they are stored separately. The manifest supplies LoRA rank, alpha and target modules, along with the native
step count, grid and modality shifts. The four adapter roles are defined by BoNDMD. Setting `sampling.num_inference_steps=2` or `3` selects an
equal-stride ablation; set `sampling.base_schedule` for a custom grid as above.
All actor, rollout and validation schedules reference the same `sampling.*` fields.
Add `--cfg job --resolve` to inspect the fully resolved settings without training.

The default recipe uses 4 × 8 training GPUs, rollout TP2, 32 prompts, Bo4/buffer4,
ρ=0.5, 500 steps and checkpoint/media every 50 steps. Start the separate updated
VA-Judger service first; this launcher does not allocate reward GPUs or restart
services. This VA-Judger recipe disables singleton online reward diagnostics;
the generic BoNDMD default remains enabled for single-sample reward models.

Standard Hydra command-line overrides remain available, such as
`trainer.nnodes=2`, `data.train_batch_size=16`, or
`actor_rollout_ref.model.bondmd.score_updates=2`. They override the YAML directly;
there is no intervening shell-variable layer.

The three independent counts are `online_samples_per_prompt` (current-step online
pool), `score_updates` (optimizer updates), and `generator_replay_samples` (clean
replays averaged into one generator optimizer update). `generator_replay_chunk_size`
optionally limits replays in a forward; null batches all selected replays. This
changes memory use, not the number or weight of replay samples.

## Few-step initialization and sampling

Use the released Pika-H3-Flex `fl2va/adapter.safetensors` and its adjacent
`manifest.json`, on the official MiniMax-H3 backbone (`FL2VA/` rollout and
`transformer/` actor directories). The release uses rank 128, alpha 128 and PEFT
`.lora_A/B.default.weight` keys. The loader removes the source adapter name;
PEFT loads these tensors into the generator (`default`) and EMA (`old`) adapters.
The `fake_score` and `bon_fake_score` adapters use fresh PEFT LoRA initialization
(random A, zero B), so both initially reproduce the frozen H3 base without Pika.
All four adapters share that base. Resuming a checkpoint restores its saved adapters
instead of resetting the score adapters.

The native base schedule is `[1,.75,.5,.25,.1,.04,0]`, with video/audio shifts
12/3 from the manifest. The model grid must be explicit; there is no uniform-grid
fallback. Re-noise updates use `x0 = xt - sigma * flow_velocity`, then
`x_next = (1 - sigma_next) * x0 + sigma_next * fresh_noise`. Grid shifting uses
float64 followed by a float32 cast; latents, LoRA masters and EMA remain float32.
The network retains its declared BF16/FP32 module dtypes. No CFG is used.

Noise uses one CPU generator, drawing unpatchified video noise before audio,
then fresh video/audio noise for each re-noise step. H3 frame counts are
`5 + 17*k`; 124 frames at 24 fps give a roughly five-second clip. FL2VA pins the
reference rows at each step; select it with
`actor_rollout_ref.rollout.pipeline.task=fl2va` and specify
`actor_rollout_ref.rollout.pipeline.frame_indices` to match the reference data.

## Rewards

The canonical recipe uses the updated VA-Judger service: batch-invariant inference,
12 directed pairs per Bo4 group, and independent backend consumers taking complete
ready groups. See [VA-Judger](va_judger/README.md) for deployment and score semantics.
This group scorer defaults to `actor_rollout_ref.model.bondmd.online_reward=false`:
singleton online diagnostics do not form a comparison group. The launcher rejects
that incompatible override before contacting services or allocating workers.

## Algorithm

One frozen transformer holds four independent adapters:
`default` (online student), `old` (EMA), `fake_score`, and `bon_fake_score`.
No reference/teacher transformer is added.

For each prompt, asynchronously generate and score `buffer_size` EMA candidates.
Each score update draws `bon_n` members without replacement, then trains on **all**
`top_k` positives and `bottom_k` negatives. Both default to one. The positive FM
weights sum to one; fake FM uses exact online mass `1-rho` and bottom mass `rho`.
There is no Bernoulli replacement. Selected targets are flattened into an FM set,
with `score_micro_batch_size` optionally capping the chunk size. Noise and times
are drawn before chunking, so chunk size does not change the target distribution.
With `packed_forward=true`, the H3 adapter uses a varlen DiT forward for independent
requests, including no-gradient score queries. The native fallback keeps per-sample
calls; packing requires the installed FA3 backend and SP=1.

`reward_group_normalization=true` normalizes each enabled component separately:
center within the prompt, divide by the population standard deviation over the
whole candidate batch across ranks plus `1e-4`, then take the configured weighted
mean. The scale is computed before DP or microbatch splitting. Subset centering
is applied for optimality weights and audit scores. Raw component rewards remain
available in logs. Setting this option false restores raw weighted-reward ranking.
`optimality_reward_weighting=false` gives equal mass within each selected set.
When enabled, normalized subset scores map to `q=.5+.5*clip(score,-1,1)`;
Top-k weights are proportional to `q`, Bottom-k to `1-q`, each normalized within
its own selected set. This requires component normalization.

Each FM or generator-DMD call draws one `u ~ Uniform(0, 1)` per sample, shared
between video and audio, then uses `t = s*u / (1 + (s-1)*u)` with video `s=12`
and audio `s=3`. Both shifts come directly from the model pipeline. Change
`sampling.video_flow_shift` / `sampling.audio_flow_shift` to change them consistently
for training, rollout and validation.
FM interpolation, each stream's network time (`1-t`), and the DMD direction
all use these corresponding times. The existing per-sample DMD normalization
use the configured model grid.
For example, rho=0.5 and bottom_k=2 give weights 0.5, 0.25, 0.25 for the online
sample and the two bottom samples; all three contribute to the same update.

`online_sample_keep_unsharded` and `score_keep_unsharded` reuse FSDP parameter
materialization within an online rollout and within each FM set / DMD score-query
group respectively. They restore
the original sharding policies on exit, including exceptions. They trade peak
VRAM for fewer all-gathers; disable them on memory-limited hardware and reduce
`score_micro_batch_size` if activation memory is the bottleneck. H3's unsharded
base alone is about 66 GB. Real H3 throughput must be measured separately from
the tiny FSDP regression tests.

Online sampling, score updates, and generator replay have independent counts:

- `online_samples_per_prompt: 4` controls the current-step online pool, generated
  with the `default` adapter separately from the EMA candidates. With
  `score_online_rollout=true`, rollout workers generate this pool in advance;
  the actor fallback also samples it before any score update.
- `score_updates: 4` controls FM optimizer steps. Each update consumes one online
  entry per prompt in round-robin order, cycling when the pool is smaller.
- `generator_replay_samples: 1` controls how many distinct available clean caches
  each prompt replays. It is capped by the actual cache count, not score updates.
  Multiple replays average their losses and accumulate gradients before exactly
  one generator optimizer step. `generator_replay_chunk_size` optionally limits
  replays per forward; null batches all selected replays, with unchanged averaging.

`clean_trajectory_replay=true` caches the detached clean prediction immediately
before final re-noising. Replay draws fresh video/audio noise at the final dual
sigma and differentiates only the last step. Caches live for the current update;
generator weights remain fixed while they are populated. At rho=1 with
`clean_trajectory_replay=false`, online FM sampling is skipped. Disabling clean replay, early exit,
or a one-step schedule uses one fresh generator sample instead. Online reward
and sample logging retain one generated diagnostic sample per prompt even when
multiple samples contribute to the generator update.

`rollout_early_exit=false` can enable cyclic exit depths 1..N for score and
generator updates. Candidate rollout still runs the full configured schedule and retains each clean
prediction; the score target uses the matching exit depth. Candidate ranking uses
the full-depth reward, as in DiffusionART. Early exit disables clean replay.

`online_reward=true` scores the actual online samples used for the DMD update.
The actor returns detached latents with prompt indices; the existing rollout
VAEs decode them without another text-encoder or DiT pass. Existing reward workers
produce raw online scores and paired online-minus-candidate gaps. Normalized
online scores reuse the candidate population scale. These samples precede the
current optimizer update; they are not a fixed-prompt evaluation of its checkpoint.
`sample_log=true` writes per-prompt subset indices, Top/Bottom indices and weights,
candidate scores and online scores to `bondmd_samples.jsonl`.

`base_dmd_weight=0.0` optionally adds frozen H3-base DMD regularization:
`loss = bon_dmd_loss + base_dmd_weight * base_dmd_loss`. The base term uses
`fake_score` against the original H3 velocity, with its own DMD normalization,
on the same noisy sample and dual timestep. The existing backbone is queried
with all LoRA adapters temporarily disabled, without gradients or an extra model.
A positive weight adds one base forward per generator sample; zero adds none.
The generator adapter is restored before checkpointed backward. Its component
loss and DMD gap are logged separately.

H3 is CFG-distilled and has no unconditional teacher branch. Nonzero `cfg_scale`
is rejected rather than silently substituting an invalid negative conditioning.

After the FM updates, obtain the online sample via replay or a fresh rollout,
with gradients through the last denoising step only. Apply the BoNDMD DMD
pseudo-target using the two detached score predictions, then update EMA. The
generator updates from global step 1. EMA tracks the student LoRA parameters,
not merged full weights.

`actor_rollout_ref.model.bondmd.dmd_projection=true` enables the
[PDMD endpoint projection](https://github.com/ZeamoxWang/pdmd/blob/6b6e10635495a2d9b989fee393235d406d3840c4/src/pdmd/objectives.py)
by default. For each sample and modality separately, let
`r = x_student - x_fake`, `d = x_target - x_fake`; replace the target displacement
with `d - sum(d*r)/(sum(r*r)+1e-8)*r`. The target is BoN-score (or the frozen base
for the optional base-DMD term). The projection uses FP32 reductions, the
original target-based normalization, and the existing FP64 surrogate subtraction.
Stereo channels remain part of one sample. No extra model forward or reward call
is needed; FM losses and their mixture weights are unchanged. Set this field to
`false` to reproduce the original unprojected objective. This applies to new
processes using the updated source, not jobs running an older source snapshot.

One AdamW contains three independent parameter groups. FSDP2 keeps a stable
trainability mask for all three training adapters; selecting a PEFT forward path
does not freeze the other training adapters. EMA stays frozen. Each stage clears
inactive gradients to `None`; only the active group(s) can step. This preserves score optimizer
state in the existing checkpoint and offload path. Checkpoints retain all four
adapters, the three optimizer states, scheduler, RNG and dataloader state.
Resuming does not replace the restored EMA with the online adapter.

## Code organization

- `trainer/diffusion/bondmd_diagnostics.py`: stateless diagnostic request and log-record preparation.
- `trainer/diffusion/bondmd.py`: candidate selection, mixture weights, FM noise
  pairs, DMD targets and prompt-aligned buffer preparation.
- `pipelines/minimax_h3_bondmd/common.py`: shared sampling primitives; video
  patchification uses Diffusers' H3 implementation.
- `pipelines/minimax_h3_bondmd/lora.py`: Pika checkpoint key conversion and
  validation only. PEFT owns adapter layers, loading and forward execution.
- `workers/engine/fsdp/bondmd_impl.py`: `train_batch` schedules score and generator
  stages. Both scores share `_backward_fm_set`; `_checked_step` isolates optimizer
  groups. The existing trainer owns EMA, asynchronous rewards and checkpoints.

Paths are relative to `verl_omni/`. FSDP-specific adapter trainability handling
stays in the engine because PEFT's default adapter switching changes
`requires_grad`, whereas FSDP2 needs a stable mask.

## Logs and interpretation

`${output_root}/checkpoints/metrics.jsonl` contains every logged scalar and step;
console and TensorBoard receive the same metrics. `bondmd/` actor metrics include
candidate/selected/worst reward and CLAP/ImageBind components, tied-group rate,
explicit mixture weights and online/bottom FM terms, video/audio FM losses, DMD gap, generator loss and
score/generator gradient norms. Candidate rewards are from **EMA rollouts**;
they are not fixed-prompt online-student evaluation scores. Reward failures or
nonfinite gradients stop the run instead of silently training on bad rankings.
With optimality weighting, `per_bottom_weight` is the mean weight across the
selected bottom set; individual weights are retained in `bondmd_samples.jsonl`.

The final checkpoint is saved even between checkpoint intervals when
`trainer.save_freq > 0`. Set it positive for production and smoke runs.

```bash
python -m pytest -q tests/pipelines/test_h3_bondmd.py
```

### Fresh generator LoRA on a Pika-merged backbone

The default `actor_rollout_ref.model.bondmd.merge_pretrained_lora: false`
keeps training the released Pika LoRA. Opt in for a fresh residual adapter:

```yaml
actor_rollout_ref:
  model:
    bondmd:
      merge_pretrained_lora: true
      generator_target_modules: [to_q, to_k, to_v, to_out.0]
      generator_lora_rank: 64
      generator_lora_alpha: 64
```

Null overrides inherit `model.target_modules`, `model.lora_rank` and
`model.lora_alpha`. These model-level fields continue to describe the Pika and
score adapters. Generator targets may select from `to_q`, `to_k`, `to_v`,
`to_out.0`, `ff.net.0.proj`, and `ff.net.2`, the modules supported by H3 rollout
weight synchronization. Pika fusion always uses all targets in its released
checkpoint, independently of the residual target selection.

The opt-in path uses two independent frozen backbones: generator/EMA use the
physically fused H3 + Pika weights with fresh default/old adapters; both fake
scores and the optional base-DMD teacher use the original H3 base. Only residual
LoRA parameters are optimized. This costs an additional frozen backbone, sharded
by FSDP2; it does not allocate an independent backbone for each score adapter.

Initial rollout synchronization sends the fused generator base; subsequent
synchronizations send its residual default/old adapter and its own rank/alpha.
Do not apply Pika again on top of that synchronized base. A standalone full
model export merges the residual into this already Pika-merged generator.
LoRA-only training checkpoints contain residual adapters, not standalone Pika
plus residual adapters: reconstruction requires the same original H3/Pika
weights and configuration. The opt-in checkpoint has independent generator/
scores namespaces and must not be resumed using the legacy mode (or vice versa).
Existing submitted runs and frozen job bundles are not changed by this option.

Adapter-only sync in the merged mode requires the existing colocated `naive`
checkpoint backend so the initial merged base is transported before adapters.
Disaggregated adapter-only transports are rejected rather than silently running
with the original H3 base.
