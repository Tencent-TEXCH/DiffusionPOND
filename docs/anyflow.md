# AnyFlow Wan T2V

AnyFlow 1.3B uses the existing Wan blocks, attention backends, LoRA, FSDP2,
VideoReward, POND score updates, logging and checkpoint machinery. The only
model addition is the pretrained target-time embedder. POND uses the existing
rCM-style re-noising sampler with explicit target-zero predictions.

## Model and sampling contract

- Load the complete AnyFlow transformer, including `condition_embedder.delta_embedder`.
  Missing or unexpected checkpoint keys are an error.
- Match the checkpoint's `gate_value` and `deltatime_type`. For the released 1.3B
  checkpoint these are `0.25` and `r`: the embedding is
  `0.75 * time_embedder(t) + 0.25 * delta_embedder(r)`.
- Keep the default four-step shifted grid (`shift=5`):
  `[1, 0.9375, 0.8333333333333334, 0.625, 0]`.
  Each forward explicitly uses target time zero:
  `clean = x_t - t * u(x_t,t,0)`. Before the next step, draw fresh noise and form
  `x_r = (1-r) * clean + r * noise` using the shared `renoise_rollout`.
  These are the official time nodes but NOT official deterministic flow-map sampling.
  A DM-only objective does not explicitly preserve arbitrary-interval flow-map consistency.
- Score flow matching and DMD query the instantaneous field `u(x,t,t)`.
- By default, generator training re-noises a detached cached clean prediction, then
  differentiates one target-zero forward. The pretrained
  target-time weights follow the normal frozen base-model policy; the configured
  attention LoRA parameters are trained, as for the existing Wan baseline.
- With re-noising rollouts, fresh replay noise is applied to the detached clean
  immediately preceding the chosen node. The first input is fresh initial noise.
  A deterministic flow map only produces a clean endpoint at its final interval;
  its random-noise replay uses that endpoint at the chosen time.
- Exact replay noise caches the original source state on the training grid.
  The generator DMD query targets zero, including when a flow-map rollout
  reached this state using nonzero interval targets. An intermediate replay
  predicts a clean sample from that state. The metric `pond/replay_exact_input`
  records source reuse. At a middle node the original interval ends at nonzero r,
  while replay ends at zero. Only at the final node do both input and interval
  match the rollout for the same weights.
- `algorithm.options.generator_renoise_time_strategy` defaults to `last`.
  Cached trajectories use the final input time for their target-zero gradient
  forward. With `random`, each trajectory independently draws an input node
  uniformly with replacement from its active training grid, after shift.
- `generator_replay_samples: 0` requests one fresh rollout per prompt. With
  `last` it follows the native sampler through its final differentiable call.
  With `random` and depth D > 1, D−1 prefix calls supply the clean source.
  Re-noising uses the predecessor of the drawn node; a flow map closes its last
  prefix interval at zero to obtain a clean endpoint. The Dth call targets zero. A one-step
  rollout uses its original single forward. Score queries use `r=t`.
- `pond/generator_input_sigma` records the mean input time of the gradient
  forward. Cached runs also log `pond/replay_input_sigma` (exact input) or
  `pond/replay_noise_sigma` (fresh noise).

## Configurable schedule

The default YAML keeps four steps and `sampling.options: {shift: 5.0}`.
For a custom grid, replace `shift` with explicit normalized, already-shifted
`sigmas`; they must decrease from 1 to 0 and contain `steps + 1` entries:

```yaml
sampling:
  steps: 2
  options:
    sigmas: [1.0, 0.625, 0.0]
evaluation:
  sampling_steps: 2
algorithm:
  options:
    generator_renoise_time_strategy: last
    generator_replay_noise_strategy: random
```

With the default `last` strategy, the replay noise level here is `0.625`.
The separate two-step recipe is
`configs/pond/video/anyflow/mqta13_gray_bon8_rho05_rollout2_8gpu.yaml`.
Training and online/offline evaluation use the same re-noising family.

## Run

From the repository root with your Wan2.1 environment activated:

```bash
# Source your Wan2.1 asset environment variables (see docs/video-installation.md)
export PYTHONPATH=$PWD/src
python -m visual_rl.train \
  --config configs/pond/video/anyflow/mqta13_gray_bon8_rho05_8gpu.yaml \
  --nproc-per-node 8
```

The configuration uses 4-step train/eval, 8 global prompts, N=8, rho=0.5,
EMA=0.98, and the existing MQ-gray/TA 1:3 reward recipe. Training is LoRA,
rank=64/alpha=64, with FA3, compile and attention activation checkpointing.

## Original flow-map reference validation

The optional reference script requires the official NVlabs/AnyFlow checkout
(commit `bf9195a`) on `PYTHONPATH`; training does not depend on that checkout.

```bash
PYTHONPATH=src:/path/to/AnyFlow-official \
  python scripts/check_anyflow_sampling.py \
  --config configs/pond/video/anyflow/mqta13_gray_bon8_rho05_8gpu.yaml \
  --output outputs/validation/anyflow_samples_new
```

This reference-only script uses the official deterministic flow-map sampler,
not the current POND re-noising sampler. It saves three 81-frame 480x832 prompt samples, an official-forward comparison,
a 2-step sample and `report.json`. Both implementations use FP32 weights/latents
with BF16 autocast, without compile, to compare equivalent precision paths.
This is not a bitwise comparison to the official pipeline's default BF16 storage.
The sampled videos/contact sheets must also be inspected; numeric agreement alone
is not a quality assessment.

### Initial flow-map integration validation (before re-noising adaptation)

- Full-resolution sampling artifacts:
  `outputs/validation/anyflow13b_20261107_samples` (three prompts, 81 frames,
  480x832). The four matched-input BF16 forward comparisons had cosine
  0.999966–0.999980 and relative L2 0.00638–0.00824. The independently propagated
  final latents differed by relative L2 0.02339; they are not bitwise identical.
  Contact sheets showed the requested subjects/actions and no obvious corruption.
- 8-H200 training artifacts:
  `outputs/validation/anyflow13b_20261107_train8`. Two generator updates and eight
  paired score-update rounds completed, with nonzero finite generator/score
  gradient norms, finite metrics, and a complete distributed checkpoint at step 2.
  This smoke test used 17 frames at 256x448, N=8, the real VideoReward, FA3,
  compile, attention checkpointing and FSDP2. It did not evaluate long-run quality.
- First-step training time was 836 s including cold compilation; the second was
  about 9.25 s. These timings are for the reduced smoke-test dimensions, not the
  full-resolution experiment. GPU memory observed during the test was about
  34 GiB per card; peak memory was not instrumented.
- Related regression suites passed (197 + 51 tests); the optional official
  tiny-model oracle also passed. New files passed Ruff checks and formatting.

## 32-GPU two-step / replay-4 recipe

`configs/pond/video/anyflow/mqta13_gray_bon8_rho05_rollout2_replay4_mb2_32gpu.yaml`
inherits the AnyFlow two-step recipe and sets 32 global prompts (one per GPU),
`generator_replay_samples: 4`, and `training.microbatch: 2`. All four replay samples are independently
re-noised at 0.625 and use a differentiable `0.625 -> 0` forward, averaged into
one generator optimizer update. The normal default recipe remains four steps.

The resolved configuration was compared against
`rollout_steps_ablation/mqta13_gray_bon8_rho05_ema2_online2_replay4_mb2_32gpu.yaml`.
Only model weights/revision, AnyFlow target-time adaptation, explicit RF nodes,
and run identity/provenance differ. Reward, data, LoRA,
optimizers, EMA/rho, score updates, frame geometry, precision, FSDP, evaluation
and checkpoint settings match. This includes 81 frames at 480x832, N=8,
EMA=0.98, rho=0.5, 1000 optimizer updates, and online evaluation/checkpoint every
100 updates.
