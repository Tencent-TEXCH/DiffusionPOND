# Wan I2V Integration

## Automatic Evaluation References

Use the full-budget recipe below for HF prompt downloads and on-demand FLUX
evaluation references, without supplying historical images:

```bash
python -m visual_rl.train --config configs/examples/wan_art_online_eval.yaml \
  --nproc-per-node 8
```

Use `wan_nft_online_eval.yaml`, `wan_fast_online_eval.yaml`,
`wan_dance_online_eval.yaml` or `wan_refl_online_eval.yaml` to change algorithm.
These inherit the 400-update training recipes and change only evaluation inputs
and output location. Install the native video environment and configure HF/W&B
credentials as usual; GenEval is not required for this video setup.

FLUX generates each evaluation image once. Its seed depends on the evaluation
seed and sample ID, never the optimizer step, rank or sample order. The decoded
reference is cached losslessly as PNG under `evaluation/wan_references` in the
run output, with its settings and image hash. Later evaluations and resumed
runs reuse those pixels; a corrupt entry raises an error instead of silently
changing the evaluation input. First-use generation time belongs to evaluation.

For comparisons across algorithms, set `model.options.evaluation_reference_cache`
to the same writable directory in all configs. Model identity, geometry,
generation settings and runtime versions must match for shared reuse.
This opt-in protocol does not reproduce the archived fixed JPEGs. Compare all
methods with the same references rather than combining these new eval scores
with historical scores. The existing paper profiles retain fixed-image evaluation.

The `wan_i2v_distilled` backend connects DiffusionART, DiffusionNFT, Flow-GRPO-Fast
DanceGRPO and final-step ReFL to the same single-device/FSDP lifecycle used by Hunyuan: MP4
scoring, fixed-reference evaluation, retained local videos, optimizer-step/cost
metrics, and full-state checkpoint/resume.

Full-budget paper profiles inherit
[automatic paper assets](video-installation.md#automatic-paper-assets): pinned
base/FLUX/reward/backbone, the nonquantized LightX2V source and CPU conversion,
and exact public ConsistID training texts. The archived fixed eval JPEGs have
no verified public download. Supply one ready `WAN_EVAL_MANIFEST` path or one
`WAN_EVAL_RAW_MANIFEST` JSONL path with existing images and image hashes;
preparation infers the manifest SHA and copies fixed image bytes unchanged.
Missing raw eval input fails before model downloads. Online FLUX **training**
references remain online; no fabricated fixed eval bundle is substituted.

## Native Assets

The policy is the full, nonquantized LightX2V CFG/step-distilled Wan2.1 I2V 14B
transformer, converted to Diffusers format. The runner does not interpret the
original single-file checkpoint as an already converted model directory.
Required config environment variables:

| Variable | Asset |
| --- | --- |
| `WAN_DISTILLED_TRANSFORMER`, `WAN_DISTILLED_REVISION` | Converted transformer-only directory and source identity |
| `WAN_BASE_MODEL`, `WAN_BASE_REVISION` | Wan2.1 I2V Diffusers snapshot, including VAE, text/CLIP encoders and processors |
| `FLUX_REFERENCE_MODEL`, `FLUX_REFERENCE_REVISION` | FLUX.1-dev snapshot for online training reference images |
| `DANCEGRPO_ROOT` | Clean native source checkout at `15cc71d53cc2e6e18a68ee607d5fb6ba9a99e344` |
| `VIDEO_REWARD_MODEL`, `VIDEO_REWARD_REVISION` | VideoReward checkpoint directory and revision |
| `VIDEO_REWARD_BACKBONE` | Local Qwen2-VL-2B-Instruct snapshot |

Native model loading deliberately requires Diffusers **0.33.1**, matching the
converted weights and accepted runtime. Historical environment evidence also
uses Torch 2.6.0, Transformers 4.46.1 and Hugging Face Hub 0.30.2. A clean,
public Linux/CUDA environment recipe and checkpoint conversion command are in
[native video setup](video-installation.md). The generic image-development `uv` environment is not
a substitute for this native environment. Pretrained 14B I2V GPU acceptance
remains separate from the 1.3B T2V validation below.

The model loader preserves FP32 master policy, FP32 VAE/CLIP weights and BF16
text/FLUX weights. Frozen models are staged separately from the sharded policy.
The legacy FSDP time-embedding dtype fix applies only to this loaded instance,
not to the upstream class or other algorithms.

## Data and Reference Images

Set `WAN_TRAIN_MANIFEST`/`WAN_TRAIN_SHA256` to a hashed **text-only** JSONL
manifest. Each training prompt generates a new reference image with FLUX,
30 steps, guidance 3.5 and 512 maximum text tokens, followed by the native JPEG
save/reopen conversion. This work is inside training GPU-hours. It is not
silently replaced by cached references.

Set `WAN_EVAL_MANIFEST`/`WAN_EVAL_SHA256` to a hashed I2V JSONL manifest. Each
row has `sample_id`, `prompt`, `image` and `image_sha256`; image paths resolve
relative to the manifest. The default fixed-image evaluation uses these exact
images. Online-eval recipes instead bind the same variable to text-only prompts
and explicitly enable the mode described above. See [prompt data](prompt-data.md).

### Precomputed References

`model.options.reference_mode: fixed_images` uses hashed I2V JSONL training
images instead of online FLUX. It applies to all five algorithms; group samples
share the selected prompt's reference. No FLUX is loaded or called by training
in this mode. Missing mode retains the original online recipe.

The new dataset plan keeps all 27,815 ConsisID training rows and extends the
VidProM test set to 1,000, preserving the original100 prompt/image prefix.
Exact normalized and token-set Jaccard>=0.8 train/test overlap is excluded.
Precomputation changes the reference-image distribution and cost, not the
algorithm's objective, K, sampler or update settings. It is a separate dataset
recipe, not a claim that historical online runs used fixed training images.
One-time FLUX generation cost is separate from training GPU-hours.

See [dataset preparation](video-installation.md#precomputed-i2v-train-and-test)
for image generation, publication and a recipe bound to the actual HF commit.

Native `prepare_latents` encodes the reference image followed by zero **pixel**
frames, takes the VAE mode, normalizes all latent frames and prepends the
first-frame mask. Padding an encoded first frame is not equivalent.

## Configs and Execution

The five short integration examples all use the same CLI:

```bash
# In the native environment, after preparing the assets/manifests above:
python -m visual_rl.train --config configs/examples/wan_art.yaml --validate
torchrun --standalone --nproc-per-node=8 -m visual_rl.train \
  --config configs/examples/wan_art.yaml --output-dir outputs/wan-art-check
```

Use `wan_nft.yaml`, `wan_fast.yaml`, `wan_dance.yaml` or `wan_refl.yaml` to change algorithm.
These are four-update integration examples, not frozen paper configs. For
multiple nodes use the standard torchrun rendezvous arguments; global prompt
count must divide world size. `runtime.distributed=none` selects a single
device, subject to full-model memory requirements.

All examples use P32, four sampling steps, shift five, no CFG, 53 frames at
400x640/8 FPS, RM 4 FPS and VQ:MQ=1:1. The nodes are
`[1, 0.9375, 0.8333333333, 0.625, 0]`. Physical rollout/update microbatches are
8/4 for group-based methods (K8) and 1/1 for ReFL (K1), and can be reduced
without changing K or the original loss denominator.

| Algorithm | Sampling and update contract |
| --- | --- |
| DiffusionART | ODE, all first three positions, two disjoint row windows, original covariance/MSE/mask |
| DiffusionNFT | Old-policy ODE endpoints, fresh noising at all four positions, one mirror update, slow-EMA shadow |
| Flow-GRPO-Fast | One position uniformly selected from the first three, shared across all ranks/K; SDE there, ODE elsewhere |
| DanceGRPO | Shared initial noise per prompt, independent SDE innovations at the first three positions, clean terminal ODE |
| ReFL | Current-policy ODE, K1, one final-step update through continuous VideoReward; no guidance normalization |

Wan Dance scalarizes rewards **before** group sample-standard-deviation
normalization and PPO clipping, matching its accepted runtime. Hunyuan Dance's
componentwise objective remains separate. All Wan model-output arithmetic is
FP32 after BF16 forward computation; neither its initial noise nor Euler
recurrence is rounded to BF16. Hunyuan evaluation uses its own BF16 recurrence.

ReFL applies the Wan latent affine exactly once, then decodes in FP32 with
non-reentrant GPU checkpointing per latent frame. Temporal caches remain
differentiable across frames. The frozen reward model uses BF16 and its own
checkpointed blocks. Frozen VAE/reward weights are staged separately; retained
activations are not automatically offloaded to CPU. Ordinary MP4 reporting and
evaluation keep their native decode path. Continuous optimization scores are
logged separately under `train/refl/*`; comparison curves use MP4 scores.
Full-model memory must still be measured. There is no automatic tiling or
OOM fallback that silently changes the differentiable objective.

The shared full-state checkpoint includes optimizer, prompt cursor, RNG and
NFT old-policy shadow. FSDP resume requires the original topology and supported
Torch version/layout. Model-only research checkpoints are not silently treated
as exact training-resume checkpoints. JSONL metrics currently expose
`train/optimizer_step`, raw/fixed-normalized component scores, and both elapsed
and training GPU-hours. Optional [W&B export](logging.md) uses those same records.

## Evidence and Remaining Work

CPU tests cover all five algorithms through the actual CLI, FFmpeg, evaluation
manifest/gallery, four updates and interrupted/full-state resume. Two-GPU
tests exercise the same lifecycle with real FSDP2. Native RNG and Dance
transition/log-likelihood/gradient arithmetic are
compared against the accepted research source. Small native Wan decoder and
pipeline conditioning tests cover full zero-pixel-video construction.

These checks do not prove 14B CUDA memory/performance or paper reproduction.
Remaining acceptance includes the native environment/assets, frozen prompt
ordering and paper configuration provenance, and pretrained
distributed runs. Generic prompt ordering is explicitly distinct from the
historical DistributedSampler order.

## Wan2.1 T2V (rCM 1.3B)

The `wan_t2v` backend trains text-to-video Wan2.1 policies with DiffusionNFT,
Flow-GRPO-Fast and POND. It reuses the distilled-Wan four-step contract above (shift five,
CFG off, FP32 model-output arithmetic) and the Hunyuan T2V lifecycle (MP4
VideoReward scoring, evaluation, single-device/FSDP, full-state resume).
Conditioning is the native WanPipeline UMT5 encoding only; there is no FLUX
reference or CLIP image branch.

The rCM 1.3B four-step student is a native Wan checkpoint under `net.`.
Convert it once on CPU (Diffusers 0.33.1 naming; values and dtypes unchanged):

```bash
python -m visual_rl.models.convert_rcm_wan \
  --source rCM_Wan2.1_T2V_1.3B_480p.pt --output-dir rCM_Wan2.1_T2V_1.3B_480p-diffusers
```

| Variable | Asset |
| --- | --- |
| `WAN_T2V_TRANSFORMER`, `WAN_T2V_REVISION` | Converted transformer directory and source SHA256 |
| `WAN_T2V_BASE_MODEL` | Wan2.1-T2V-1.3B Diffusers snapshot (tokenizer, UMT5, VAE) |
| `WAN_T2V_TRAIN_MANIFEST`, `WAN_T2V_EVAL_MANIFEST` (+`_SHA256`) | Text-only JSONL prompts |

Use the Wan video environment, then `configs/examples/wan_t2v_nft.yaml` or
`wan_t2v_fast.yaml` (four-update integration examples: 81 frames, 480x832,
16 FPS, VQ:MQ=1:1). On four held-out prompts the four-step shift-five Euler
sampler scored at least as well as rCM's native re-noising sampler with the
same policy (mean VQ/MQ/TA 6.98/4.72/4.27 vs 5.81/4.01/4.00); this is a small
sanity check, not a sampler study.

`runtime.distributed: fsdp` uses FSDP2 for all video algorithms. For LoRA,
use `wan_t2v_nft_lora.yaml`, `wan_t2v_fast_lora.yaml`, or
`wan_t2v_pond_lora.yaml`: rank 32, alpha 64 on self/cross-attention q/k/v/o.
The frozen base stays frozen; optimizer and old-policy/EMA shadows include only
trainable parameters. The full examples retain full parameter training.
POND also shards its shared score transformer and both score adapters;
adapter selection does not change FSDP2's trainability contract. Checkpoints
include both score optimizers through PyTorch DCP. Image DDP is unchanged.



POND (`configs/examples/wan_t2v_pond.yaml`, FSDP2) runs the shared POND loop
of [pond.md](pond.md) with a Wan T2V family: full-weight or LoRA generator with an
EMA candidate source, and two r64 score LoRAs on q/k/v/o of self/cross attention
of a separately loaded frozen four-step base (rCM `score_base_model: fewstep`).
FM/DMD time is UniformShift(5) as in rCM Wan; rollouts use the same four-step
shift-five Euler grid as NFT/Fast; there is no frozen CFG teacher. Defaults
follow rCM's 1.3B recipe (BoN4 of 8, rho 0.5, EMA 0.98, four score updates,
generator LR 1e-5 with 100-step warmup, MQ reward) at a four-update budget.



`model.options.attention_backend: cudnn` (the default) runs each Wan transformer block
under cuDNN SDPA, which torch 2.6 does not select on its own: at 32760 tokens
attention forward+backward is 42 ms versus 72 ms for FlashAttention-2, and the
block is 3.07 s versus 4.25 s. End to end that is 81 -> 69 s per step. The
selection is exclusive and per block on purpose; naming any fallback backend
makes torch pick FlashAttention-2 instead, a process-wide
`enable_flash_sdp(False)` selects the slower memory-efficient kernel, and a
step-wide context aborts because the Wan VAE decoder, UMT5 and the reward model
have shapes with no cuDNN kernel. Use `native` to keep the original attention
processor and PyTorch SDPA dispatch, or `fa3` for the Hopper FA3 processor.
The legacy `cudnn_attention: false/true` still maps to `native/cudnn` when no
backend is specified; new configs need only `attention_backend`.

`model.options.compile` applies regional Inductor compilation. With FSDP2 it
requires `attention_backend: fa3`; compilation of cuDNN-selected SDPA does not
reliably preserve the selected backend on the pinned Torch 2.6 runtime.
`activation_checkpoint_policy` accepts `none` (disabled), `block` (full recompute,
the default), `attention` (save attention outputs), or `mm` (also save matrix
products). Selective modes require FSDP2. New configs do not need a separate
`gradient_checkpointing` boolean. Legacy false/true still maps to `none/block`;
legacy true with a selective policy keeps that policy. Contradictory settings
are rejected. Equivalent old/new Wan configs can resume the same checkpoint
without changing its stored run identity.

For compiled FSDP2, checkpoint wrappers are installed first, their forward
methods compiled second, and FSDP hooks installed last, matching rCM's Wan
implementation. This includes selective checkpoint dispatch in the compiled
graph. FP32 master weights, BF16 autocast, FP64 RoPE, rollout budgets and
optimizer schedules are unchanged. Inductor emulates eager precision casts;
on Torch 2.6 its pattern matcher is disabled to avoid misclassifying PEFT's
scalar LoRA scaling as weight-only quantization.

FA3 uses the official Hopper extension through a Wan attention processor;
it does not replace the FA2 installation used by the reward model. It changes
kernel rounding and is not bitwise equivalent to cuDNN: video rewards and BoN
selections can differ. Use the same attention backend across compared methods.
First-use compilation is additional cost for each batch shape, grad mode and
score adapter; exclude it only from explicitly labelled steady-state timings,
not from total experiment GPU-hours.


### Wan POND asynchronous reporting reward

`configs/examples/wan_t2v_pond_lora_async.yaml` enables `model.options.async_reward`
and `model.options.vae_cuda_graph`. It inherits the LoRA recipe and uses sampling
microbatch one for incremental candidate submission. Generator and score
activation checkpointing stay enabled; score microbatch remains two. The original
presets remain available for serial execution.

Each rank owns one persistent, single-GPU VideoReward worker. Candidate decoding
runs in the training process; pinned uint8 transfer and the existing MP4 encoder
feed that worker while subsequent candidates are sampled. All independent online
score rollouts run in the same rollout phase, before waiting for candidate rewards;
score training then consumes their detached caches. Sync and async scoring share
the same RNG order, candidate ordering, reward normalization and best/worst selection.
Compared with the old interleaved loop, moving online samples before FM draws
changes the seed trajectory. Workers are closed through the existing runner resource stack and
isolate their GPU visibility and distributed environment from torchrun.

VAE decoding and model master weights remain FP32. CUDA graph capture retains the
native VAE computation and adds a fixed-shape memory pool; the first decode warms
and captures it. Training temporary videos remain under the run directory. MP4
codec, full-decode validation, FPS and VideoReward preprocessing are unchanged.
The GPU quantizer uses the same operation order as the float reporting entrypoint.

For timing comparisons use `cost/training_seconds` per optimizer update. With
asynchronous reward, `time/rollout_seconds` includes all online score rollouts and
candidate reward collection; `time/score_update_seconds` no longer includes sampling. This uses the
same eight GPUs, not an additional set of reward GPUs.

For Wan POND, `model.options.fsdp_reshard_after_forward: false` keeps generator
weights gathered between sampling forwards and until backward. It uses the native
FSDP2 setting, trades a little VRAM for fewer all-gathers, and leaves score sharding
and activation checkpointing unchanged. EMA swaps and checkpoint entry explicitly
reshard through the existing public FSDP2 API. The async LoRA example enables this;
the default remains `true` for other configurations. No precision or rollout budget
changes are implied. An 8-H200 two-update smoke measured 126.55 s/update originally,
118.28 s with asynchronous reward/graph decode, and 116.00 s with retained generator
weights. These are short-run measurements, not steady-state guarantees.

The current `wan_t2v_{pond,nft,fast}_lora.yaml` examples enable the
[validated Hopper optimizations](wan-fa3.md) by default. That guide documents
the optional FA3 installer, configuration switches, measured speed and cold
compilation costs. `wan_t2v_pond_lora_async.yaml` remains a compatibility alias.

### MQ grayscale input

`reward.options.mq_grayscale` defaults to `false`, explicitly in all three Wan
LoRA recipes (POND, DiffusionNFT, Flow-GRPO-Fast). Set it to `true` to match
rCM's MQ preprocessing: decoded uint8 RGB → grayscale with weights
`[0.299, 0.587, 0.114]` → uint8 truncation → three identical channels → uint8
bicubic resize → native processor. An additional scorer forward replaces only
MQ; VQ/TA retain their color scores. This applies to training and evaluation,
including the async reward worker; normalization follows the replacement.
It adds scoring cost and changes the reward definition. Differentiable ReFL
does not support this discrete MP4 preprocessing option.

`reward.options.source_fps` optionally overrides the source FPS used for reward
frame selection, without changing the MP4 playback FPS. It defaults to
`sampling.fps`. With a saved 16 FPS video, `source_fps: 8.0` and
`evaluation.reward_fps: 2.0` match rCM's 8→2 sampling (20 of 81 frames), for both
color and grayscale scoring. The native color reader receives an equivalent
4 FPS target because it reads the file's actual 16 FPS metadata.

The standalone `configs/pond/video/mqta13_gray_bon8_rho05.yaml`
recipe uses this protocol, MQ:TA=1:3, grayscale MQ, BoN8/buffer8, rho=0.5,
LoRA64/64, 1000 updates and no generator warmup. It retains the current ART
performance settings and uses the existing eval16 manifest every 100 updates;
this evaluation is distinct from the source RCM config's preview-video schedule.

The corresponding standalone baselines are
`configs/baselines/video/wan_t2v/multistep/nft.yaml` and
`configs/baselines/video/wan_t2v/multistep/fast.yaml`.
Both use generator LoRA rank/alpha 64/64, LR 1e-4, AdamW betas (0.9, 0.99),
weight decay 0, no warmup, and 1000 generator optimizer updates. They share
the POND base's data, VideoReward settings, eval16 every 100 updates and
checkpoint interval 100. NFT retains slow-EMA old policy and selects nine of sixteen training
timesteps. Fast retains noise level 0.8, two of the first six timesteps,
and two disjoint optimizer updates per rollout (about 500 rollouts for 1000
updates). Both retain their existing scalar advantage computation.

VideoReward's checkpoint-fixed calibration is part of the reward definition.
POND now uses these calibrated components for candidate ranking and online
normalized diagnostics before group centering/global standard deviation scaling,
matching rCM. Raw diagnostic fields still contain original model logits.
Image POND component handling is unchanged. This corrects previous video
POND group normalization, which used uncalibrated logits; past results are
not strictly numerically equivalent because of the normalization epsilon.

These baselines now start from native Wan1.3B with 16-step training (CFG off),
30-step evaluation (CFG6), and shift5 in both. See their directory README.
POND uses rCM clean-prediction/re-noising sampling, with sigma_max1600 and
mid-angles[1.3,1.0,0.6], in training and evaluation. This replaces the former
shift5 Euler sampler and changes the generated trajectories. Existing results
from that former sampler are not equivalent to the corrected rCM protocol.

## Offline VBench

Published Wan T2V FSDP2 checkpoints can be evaluated with replicated multi-GPU
inference and an isolated official VBench scoring environment. See
[vbench.md](vbench.md) for checkpoint selection, online/EMA weights, resumable
per-experiment artifacts and the rCM augmented-prompt protocol.


### Wan T2V noise precision

Wan T2V NFT/Fast generate training and periodic-evaluation initial noise
directly in FP32, independently of BF16 autocast (both ordinary and FSDP runners).
This matches POND's noise storage precision; Hunyuan and Wan I2V retain their
existing behavior. NFT re-noising and Fast SDE innovations are also FP32.
Generator/score parameters, LoRA weights, FSDP gradient reduction and VAE decode
remain FP32; UMT5 embeddings and eligible transformer operations use BF16.
POND and NFT/Fast pass FP32 states/timesteps into the autocast forward;
POND intentionally omits the original rCM input/timestep BF16 rounding.
Changing the random draw dtype changes seeded trajectories, so new runs are
not numerically continuous with earlier BF16-noise runs. Already-running
processes keep their imported implementation until restarted.
