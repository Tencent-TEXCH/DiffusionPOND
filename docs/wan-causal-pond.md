# Causal Wan POND

`wan_causal` uses a local Diffusers-format Wan transformer with chunk-causal
attention. Training and inference do not import rCM or `imaginaire` and do not
require either repository on `PYTHONPATH`.

## Model and checkpoint

- Config: `configs/pond/causal/rcm_scm_sfdmd_c3_step4_mqta13.yaml`.
- Source: `worstcoder/rcm-Wan`, revision `142d77a331f1516fea772607c1bf25a2785a2505`,
  `Causal_rCM_Wan2.1_T2V_1.3B_480p_TF-sCM-init_SF-DMD_c3-3_step4.pt`.
- Source SHA256: `870950258ef79b1d06dc78a3a0bd37a53b0d62fc2a5906526db87d2b94e42f23`.
- Converted transformer: `${WAN_CAUSAL_C3_CHECKPOINT}`.

Use the existing offline converter (no native model import):

```bash
python -m visual_rl.models.convert_rcm_wan \
  --source /path/to/Causal_rCM_Wan2.1_T2V_1.3B_480p_TF-sCM-init_SF-DMD_c3-3_step4.pt \
  --output-dir /path/to/causal_wan_diffusers \
  --expected-source-sha256 870950258ef79b1d06dc78a3a0bd37a53b0d62fc2a5906526db87d2b94e42f23
```

The converter reuses Diffusers' Wan key mapping, preserves all parameter values
and dtypes, and reshapes the linear patch kernel into Conv3d storage. Its receipt
records hashes and tensor coverage. Use `wan_causal` to load these weights:
loading them as an ordinary bidirectional Wan does not retain causal semantics.

`CausalWanTransformer3DModel` reuses Diffusers' parameter modules and naming,
with native Wan residual rounding, FP32 time embedding/head and FP32 RoPE.
The policy retains the source sampler's BF16 model inputs/timesteps. Train
state and random noise are FP32; evaluation state is FP64 with FP32 noise.

## Causal inference and gradients

`first_chunk_t` and `chunk_t` count latent frames. The default c3-3 weights use
`3, 3`: 81 decoded frames are 21 latent frames, split into seven chunks. Chunk
geometry is configurable but must match the checkpoint's training geometry.

Each chunk reads only committed prior clean chunks plus its current K/V, using
unmasked attention over this bounded prefix instead of a dense full-video
causal mask. Cache storage is preallocated, stores post-RoPE keys and detached
values, and is written only by no-grad clean-context forwards. Each read carries
an immutable prefix length, so later appends cannot change activation-checkpoint
recomputation. Current K/V remain differentiable. This supports detached-history
POND training, not gradient propagation through past chunks or packed TF/DF.

The explicit four-step RF schedule is
`[1600/1601, 15/16, 5/6, 5/8, 0]`, with no additional shift. Sampling draws full
video noise before splitting chunks. Each chunk's final denoising call carries
gradients; clean context writes are detached. Noisy-context checkpoints and
heterogeneous per-chunk step counts are not covered by this configuration.

## Reused training infrastructure

The shared `visual_rl` framework owns LoRA, FSDP2, activation checkpointing, optimizers, EMA,
VideoReward, GPU-hours, checkpoints, evaluation and logs. The generator and
both independent bidirectional score LoRAs use rank/alpha 64/64. The default
recipe uses N=8, rho=0.5, EMA=0.98 and MQ:TA=1:3 with MQ grayscale; VQ is monitored.
FA3, full-video CUDA-graph VAE decode and asynchronous reward scoring are reused.
Compile remains disabled in this initial full-resolution recipe until profiled.

```bash
# Source your Wan2.1 asset environment variables (see docs/video-installation.md)
export PYTHONPATH="$PWD/src"
python -m visual_rl.train \
  --config configs/pond/causal/rcm_scm_sfdmd_c3_step4_mqta13.yaml \
  --nproc-per-node 8
```

For 32 GPUs, set `sampling.prompts_per_rollout: 32` and use the existing four-node
launcher. The remaining algorithm/batch settings can stay at the eight-GPU recipe.

## Verification

`tests/test_wan_causal.py` checks chunk/noise order, cache write safety, nonzero
Q/K/V gradients and activation-recompute parity while rejecting imports from
`rcm` and `imaginaire`. The upstream model implementation is never a training runtime dependency.

## Rollout-local text cache

`POND_OPTIMIZE=1` also enables text caching for the causal generator. At entry
to `causal_rollout`, a private policy copy owns a fresh `RolloutTextCache`. Its
first no-grad call selects the conditioning rows, computes the text embedding,
and stores each block's cross-attention K (after native normalization/reshape)
and V. Later no-grad denoising and clean self-KV commit calls reuse these values.
The original policy, model and attention processors retain no text cache.

Rows, conditioning, model weights, active adapters and precision are fixed during
one synchronous rollout; callbacks must not mutate these inputs. Each subsequent
rollout starts empty, including after an optimizer update, adapter switch, or
EMA/online transition. There are no pointer-based keys, tensor comparisons or
host synchronizations for cache validation. Plain cache objects preserve ownership
through FSDP argument traversal. Direct policy calls outside `causal_rollout` do
not enable caching. Training dropout in cached text/K/V projections disables the
cache for that rollout, preserving the original RNG consumption.

Every grad-enabled call recomputes conditioning selection, text embedding and
cross-attention projections. Transformer checkpoint arguments contain no text
cache for these calls; backward recomputation therefore also recomputes K/V.
Self-KV clean writes, immutable prefix lengths, full-video random draws, and
native FP32/BF16 intermediate casts retain their existing behavior. The memory
cost is one selected conditioning tensor, one embedded context, and one K/V pair
per block, released with the rollout's private policy.

`tests/test_wan_causal_text_cache.py` checks exact CPU equivalence, projection
counts, all LoRA gradients, RNG states, successive rollouts with changed rows,
conditioning, adapters and weights, and native/non-reentrant/SAC checkpoint
recomputation. Enable with `POND_OPTIMIZE=1` for causal rollout text caching.

## Generator compilation prototype

With model.options.compile=true, the causal policy uses the existing streaming block
compiler: inference bypasses the checkpoint wrapper, while gradient-enabled
calls compile the non-reentrant checkpoint with its original selective policy.
The same existing configuration field controls score compilation through the
parent Wan family. POND_OPTIMIZE does not enable or disable compilation;
it only controls the optional optimization bundle.
Score compilation remains independent.

Compiled checkpoint graphs lift cache tensors into saved inputs. Later cache
appends change tensor version counters even beyond a fixed prefix, so grad
forwards snapshot only the committed K/V prefix before entering compiled blocks.
Inference retains the original append-only cache. This adds prefix-copy memory
and bandwidth; measure that cost rather than claiming a memory improvement.

CPU fullgraph-capture tests now pass output, gradient, RNG and cache comparisons,
including nonzero LoRA and the rollout text cache. These verify output, gradient, RNG, and KV-cache equivalence under fullgraph capture.

## Optimization bundle

Prefix training commands with `POND_OPTIMIZE=1` (or run `bash scripts/train_optimized_causal_pond.sh <output_dir>`) to enable the causal rollout text cache, batched sampling optimizations, and implicit-padding VAE decoding. `model.options.compile` remains independently controlled by the experiment YAML.
