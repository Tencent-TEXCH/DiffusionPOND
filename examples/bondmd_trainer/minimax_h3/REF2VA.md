# Pika H3 BoNDMD Ref2VA

Use the **Ref2VA** release adapter and backbone together:

- rollout: `/path/to/MiniMax-H3/Ref2VA`
- actor: `/path/to/MiniMax-H3/transformer_ref`
- LoRA + sampling manifest: `/path/to/Pika-H3-Flex/ref2va`

The existing raw-reference H3 agent still accepts images, videos and audio.
The SMD dataset instead contains cached multimodal text embeddings/tags and
reference AV latents; no original playable media is needed. Its cache bypasses
text/vision/reference-VAE encoding, while using the existing H3 packing, layout,
denoising, output decoding, weight sync and actor loss paths.

## Prepare cached data

The downloaded archives are under `/path/to/SMD-H3-Ref2VA-20K/archives`.
Extract selected complete parts into a separate data directory, then prepare one
target geometry per training dataset. For example, from the repository root:

```bash
python examples/bondmd_trainer/minimax_h3/prepare_ref2va_cache_data.py \
  --part /path/to/extracted/parts/00000 \
  --output /path/to/prepared-ref2va \
  --height 1152 --width 640 --num-frames 124
```

The converter checks prompt and tensor SHA-256 hashes and writes parquet rows
plus small descriptors pointing to the existing tensors. Keep those tensors in
place. `test.parquet` is only a smoke-test subset of training data, **not** a held-out
evaluation split. Production evaluation should split by source video/reference.

```bash
python examples/bondmd_trainer/minimax_h3/run_minimax_h3.py \
  --config-name bondmd_h3_ref2va \
  model_root=/path/to/MiniMax-H3 \
  pika_root=/path/to/Pika-H3-Flex/ref2va \
  dataset_root=/path/to/prepared-ref2va output_root=/path/to/new-run \
  reward_endpoint=http://REWARD_HOST:8123 \
  actor_rollout_ref.rollout.pipeline.height=1152 \
  actor_rollout_ref.rollout.pipeline.width=640 \
  actor_rollout_ref.rollout.pipeline.num_frames=124
```

The manifest supplies the native six-step schedule and video/audio shifts.
For the existing two-step ablation, additionally pass
`sampling.num_inference_steps=2 'sampling.base_schedule=[1,0.75,0]'`.
Resource settings, reward service and BoNDMD hyperparameters inherit `bondmd_h3`;
adjust node count and batch size to the actual allocation. This command does not
allocate GPUs or launch a reward service.

## Reference invariants

- Keep the upstream visual reference augmentation (conditioning time `0.999`)
  and audio reference time `1.0`.
- Within each prompt, reference augmentation uses a deterministic seed derived
  from the configured rollout seed, RL step and full prompt. It varies across
  steps while remaining shared within a candidate/online group. Generation
  still uses independent sampling seeds. This matches the single immutable
  condition stored in the BoNDMD prompt buffer.
- Reference rows stay fixed during every target denoising/re-noise step. The
  native update masks and target extraction exclude them from clean trajectories.
- FM and DMD consume only target video/audio tensors. The inherited actor adds
  references before the forward and removes their predictions before loss.
- Replay re-noises only the target clean trajectory and reuses the same reference
  rows, tags, positions and modality-specific times.

The SMD cache is for generation conditions only. VA-Judger continues to score the
generated AV outputs; no reference-adherence reward is added by this integration.
