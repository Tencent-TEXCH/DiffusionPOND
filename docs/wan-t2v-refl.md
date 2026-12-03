# Wan T2V ReFL

`configs/examples/wan_t2v_refl.yaml` is a LoRA integration example for the
rCM Wan2.1-1.3B transformer. It uses the existing Wan/Hunyuan lifecycle:
rollout, MP4 reporting, final-step ReFL, optimizer updates, evaluation and
checkpoint/resume. No separate trainer or new sampler is introduced.

## Objective and sampling

- One sample per prompt (`K=1`), with gradients through the last denoising
  forward only. Earlier rollout states are detached.
- The integration example inherits the distilled Wan four-step, shift-five Euler
  sampler. The aligned baseline below uses `rollout_mode: rcm`: the same existing
  POND sampler, sigma_max=1600 and intermediate angles [1.3, 1.0, 0.6]. Both
  training and online evaluation use four steps. Training caches the exact final
  noisy input for the VJP; it does not draw fresh noise during gradient replay.
- Multistep mode is also supported: set `rollout_mode: multistep` and select
  only `[sampling.steps - 1]` in `train_timestep_pool`, with count 1.
- ReFL minimizes `-reward_loss_scale * sum(weight * fixed_normalized_reward)
  / sum(weight)`. Weights must be nonnegative with a positive sum. Reporting keeps
  the configured weights: the aligned baseline logs MQ + 3 TA and optimizes
  -(0.25 MQ + 0.75 TA), with `reward_loss_scale: 1`. Existing unit-sum recipes
  retain their loss and reporting scale.
- The shared staged VJP computes reward-to-pixels, pixels-to-latent, then
  latent-to-policy gradients. The existing Wan causal-cache decoder preserves
  temporal gradients, checkpoints activations and runs with frozen FP32 VAE
  weights. Policy/reward forward uses BF16 autocast; LoRA masters remain FP32.

## Reward protocol

`source_fps` controls frame selection independently of the encoded video FPS.
The example saves at 16 FPS and samples VideoReward frames as source FPS 8,
with target FPS 2. Both continuous scoring and MP4 reporting honor this.

With `mq_grayscale: true`, MQ uses luminance coefficients 0.299/0.587/0.114
before resize; VQ and TA continue to use color. Continuous RGB retains floating
point pixels and their gradients. MP4 reporting retains the existing codec,
uint8 grayscale and resize behavior. Their scores are **not numerically
identical**; ReFL optimizes the continuous objective, without a straight-through
codec/rounding estimator. `train/refl/normalized_*` logs this differentiable
objective, while ordinary `train/reward/*` and eval metrics report MP4 scores.

## Running

```bash
# Source your Wan2.1 asset environment variables (see docs/video-installation.md)
PYTHONPATH=src python -m visual_rl.train \
  --config configs/examples/wan_t2v_refl.yaml --validate
PYTHONPATH=src python -m visual_rl.train \
  --config configs/examples/wan_t2v_refl.yaml --nproc-per-node 8
```

Single-device (`distributed: none`) and FSDP2 use the existing runners. DDP is
not supported for ReFL. Keep `vae_cuda_graph: false` (the default): staged VJP
moves the frozen VAE and reward between CPU/GPU. FA3/compile and policy activation
checkpoint settings retain their existing validation rules. ReFL does not use
the detached asynchronous reward worker for its differentiable objective.

The default example is 81 frames at 480×832 with four optimizer updates and
periodic online evaluation. Smaller native smoke tests establish correctness,
not full-resolution memory capacity or 32-GPU performance.


## POND-aligned baseline

- `configs/baselines/video/wan_t2v/refl/mqta13_gray_rcm4.yaml`: 8 GPUs,
  8 global prompts, one per GPU.
- `configs/baselines/video/wan_t2v/refl/mqta13_gray_rcm4_32gpu.yaml`: 32 GPUs,
  32 global prompts, one per GPU; inherits the same base.

Both use the POND rCM checkpoint, seed 240925, LoRA rank/alpha 64/64,
81 frames at 480×832, MQ gray, source/target reward FPS 8/2, LR 1e-4,
betas (0.9, 0.99), weight decay 0, clip 1, 1000 optimizer updates,
online eval16/checkpoint every 100 updates, FSDP2 full-shard, FA3, compile,
attention checkpointing and reshard_after_forward=false. VAE CUDA graphs and
asynchronous detached reward workers are disabled for differentiable ReFL.

Use the shared environment above; for FA3/compile also export:

```bash
export CUDA_HOME=/path/to/cuda-toolkit
export CC=gcc CXX=g++
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2
PYTHONPATH=src python -m visual_rl.train \
  --config configs/baselines/video/wan_t2v/refl/mqta13_gray_rcm4.yaml \
  --nproc-per-node 8
```

For short validation, add `--max-updates 3 --output-dir outputs/validation/<unique-name>`.
The final update still evaluates all 16 prompts and saves a checkpoint.
The 32-GPU recipe uses the project's existing multi-node launcher.
