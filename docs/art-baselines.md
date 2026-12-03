# Native ART baselines aligned with POND

These experiments initialize SD3.5-M / Wan2.1-T2V-1.3B base models. They do not
load TensorArt or rCM distilled generator weights. They retain ART's ODE rollout,
frozen covariance guidance, corrective mask and two disjoint optimizer updates
per rollout. They are aligned comparisons, not original paper reproductions.

Alignment is limited to experiment conditions and declared training budgets.
Algorithm-specific normalization, state selection, restoration, masks, two-window
updates and policy semantics remain ART-native. Equal optimizer-update limits do
not imply equal rollouts, generated candidates, selected training states or GPU
time; report those counts and measured GPU-hours alongside update-index curves.

## Image: SD3.5-M, 8 GPUs

Entrypoints: `configs/baselines/image/sd35m/art/{pickscore,ocr,geneval,multireward}_8gpu.yaml`.
`common.yaml` is an override fragment, not a runnable experiment.

- 48 global prompts, 24 candidates per prompt; LoRA rank32/alpha64 and the same
  attention targets, reward model identities, preprocessing and prompt manifests
  as the corresponding formal POND experiment.
- Native ART 10-step Euler ODE, shift3, all ten training positions, training CFG
  disabled. Online evaluation uses 40 Euler steps at 1024x1024, training 512x512.
- LR3e-4, AdamW betas(0.9,0.999), weight decay1e-4, FP16 with FP32 parameters,
  TF32 enabled; sampling/training microbatch9, decode/reward batch8. These match
  the NFT GenEval rerun and ART paper optimizer settings.
- 1000 optimizer updates, evaluation every50 and checkpoint every100 updates.
  At two updates per rollout this is 500 successful rollouts, versus 1000 in
  the NFT GenEval rerun. Image POND retains its separately configured budget.
- Scalar zero-signal restoration remains off. Multi-reward retains the ART paper
  preset's `multi_reward_advantage` transformation on fixed-normalized components;
  it is not replaced with the POND loss or normalization path.
- No evaluation EMA is introduced: ART evaluates online weights. The formal
  image POND recipe evaluates EMA0.99; report that distinction in comparisons.

```bash
# Source your image asset environment variables (see docs/quickstart.md)
export PYTHONPATH=$PWD/src
# Use an installed image-compatible Python environment; --validate is read-only.
python -m visual_rl.train --config configs/baselines/image/sd35m/art/geneval_8gpu.yaml --validate
python -m visual_rl.train --config configs/baselines/image/sd35m/art/geneval_8gpu.yaml --nproc-per-node 8
```

## Video: Wan1.3B, 32 GPUs

Entrypoint: `configs/baselines/video/wan_t2v/multistep/art_32gpu.yaml`.
The corresponding `art.yaml` keeps the common recipe's 8 global prompts for
8-GPU development. Both inherit `native_multistep/common.yaml`, as NFT/Fast do.

- Base model; 16-step Euler ODE, shift5, CFG off in training. Nine positions are
  selected from 0..14 following Hunyuan ART; this differs intentionally from
  NFT's forward-noised training and Fast's single selected SDE position.
- 32 global prompts, K8, 81 frames at 480x832, LoRA rank64/alpha64, LR1e-4,
  betas(0.9,0.99), weight decay0. Physical sampling/training microbatch1.
- VideoReward TA:MQ:VQ=3:1:0, grayscale MQ, source FPS8/reward FPS2; saved FPS16.
- Online evaluation: 30 steps, shift5, CFG6; eval16 every100 optimizer updates.
  1000 optimizer updates (500 rollouts), checkpoint every100.
- ART keeps zero-signal restoration on, covariance gain1, sigma-weighted velocity
  MSE and corrective mask with reference noise0.8 / threshold1e-5. It has no
  fake-score network, POND rho, replay count or slow-EMA rollout policy.
- FSDP2, FA3, compile, attention checkpointing and VAE CUDA graph follow the
  shared Wan native baseline. POND-only async-reward controls are not copied.

```bash
# Source your Wan2.1 asset environment variables (see docs/video-installation.md)
export PYTHONPATH=$PWD/src
python -m visual_rl.train --config configs/baselines/video/wan_t2v/multistep/art.yaml --nproc-per-node 8
# For the 32-GPU entrypoint use the existing four-node launcher with 8 ranks/node.
```

The T2V integration reuses the existing Hunyuan rollout/objective and Wan model
hooks. CPU tiny-model lifecycle tests cover media, evaluation and exact resume
for both multistep and distilled ODE routes. These tests and config validation
are not a pretrained 8/32-GPU acceptance test; no full training was launched here.
