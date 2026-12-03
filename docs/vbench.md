# Offline VBench (Wan2.1 T2V)

Causal Wan (`wan_causal`) is also supported: the shared loader selects the native
causal transformer and its chunk geometry, and offline sampling dispatches to
the same causal evaluation family/schedule as training. Checkpoint loading,
replicated inference, VAE decoding, media receipts and VBench scoring are shared.

`--vae-decode-batch-size 1` decodes candidates individually when the compiled VAE
cannot preserve its native layout at batch 5. Sampling remains five seeds per
prompt; the default decode batch size is 5. The request records this setting.


Evaluate published FSDP2 checkpoints from POND, DiffusionNFT and Flow-GRPO-Fast.
Each GPU holds a complete generator and processes a distinct prompt shard. Eight
replicas are the default for 1.3B; no FSDP/DDP gradient collectives, optimizer,
reward model, fake score or NFT old policy are needed for inference. PyTorch DCP
loads only the generator into CPU tensors before GPU placement, independently of
the training world size. The training process and its logs are not resumed.

## Environments and inputs

Use the existing Wan training environment for planning/generation. Scoring runs in
a separate VBench environment, supplied with `--score-python`; do not install its
conflicting dependencies into the trainer. It needs official VBench, its optional
dimension dependencies (including Detectron2), and populated local model assets.
Before `score`/`all`, the launcher imports OpenCV with `--score-python`. If it
fails because GL/GLib shared libraries are missing, it automatically runs
`apt-get update` and installs `libgl1 libglib2.0-0` in root Ubuntu/Debian job
containers, then verifies the import again. A node-local file lock prevents
concurrent installers. Working environments are left alone, and Python packages
are not modified. `plan`/`sample` do not install anything. Non-root/other OS
containers need those system libraries preinstalled or headless OpenCV in the
isolated scoring environment. Unrelated import failures are reported verbatim.
`--vbench-root` must be an official VBench Git checkout with `vbench/` and
`scripts/cal_final_score.py`. `--cache-dir` contains its local weights. Each score
worker uses official `init_submodules(local=True)` and `compute_<dimension>`.
Human action is an official filename-based exception: the adapter supplies
prompt-named symlinks for UMT scoring and maps each result back to its original
numeric video path. It validates action labels against the official category
list; existing videos are never renamed or re-encoded.

Prompt text must be distinct in the supplied suite. The prompt JSON accepts rCM `prompt/dimensions/augmented_prompt/auxiliary_info`
or VBench `prompt_en/dimension/auxiliary_info`. Generation uses augmented text
when present; scoring always retains the original prompt and semantic metadata.
The rCM reference recipe has 944 prompts, five videos per prompt (4,720 videos),
seed `0 + sample_index`, 81 frames at 16 FPS. Supply that exact prompt JSON to
reproduce its coverage; do not substitute the 16-prompt training validation set.
The installed VBench revision may contain a different prompt suite.

## Run

From the DiffusionPOND root after activating the Wan environment:

```bash
python -m visual_rl.evaluation.vbench \
  --experiment outputs/video/wan_t2v/pond/mqta13_gray_bon8_rho05 \
  --steps 0 500 \
  --name rcm_augmented \
  --prompts /path/to/rcm/evaluation/vbench_text2video/prompts.json \
  --vbench-root /path/to/VBench \
  --cache-dir /path/to/VBench-models \
  --score-python /path/to/vbench-env/bin/python \
  --gpus 0,1,2,3,4,5,6,7 \
  --phase plan
```

`plan` prints exact checkpoint selection/settings without loading models or
creating output directories. Replace with `all` to generate and score, or run
`sample` then `score` on separate machines/environments. Keep the same arguments
between phases; use fixed numeric steps when training is still producing new checkpoints. Multiple experiment paths can follow `--experiment`; experiments
and checkpoints run sequentially and scoring dimensions are queued over the GPU
list, one process per GPU. `--steps latest` selects the atomic latest pointer;
`all` selects every currently published checkpoint; `0` means the initial model.
Unpublished folders are ignored; duplicate published steps are rejected.

`--weights auto` follows POND's `evaluation_weights`, and selects online weights
for NFT/Fast. Explicit `ema` means POND generator EMA, never NFT old policy.
EMA loading supports the repository's 1D `Shard(0)` checkpoint layout and checks
every rank's receipt. Step 0 uses base weights. Non-FSDP2 checkpoints and other
model families currently fail explicitly.

Generation reuses each experiment's **saved** `resolved-config.json`, evaluation
geometry, steps, CFG, shift, attention backend and video encoding. POND uses
its rCM stochastic four-step sampler; native NFT/Fast use Euler ODE with their
configured evaluation steps, shift and CFG (currently 30 steps, shift 5, CFG 6).
`--no-compile` disables inference compilation; default is compiled block inference.

For native NFT/Fast, `--sampling-steps 50 --shift 5 --guidance-scale 5` overrides
only the offline evaluation snapshot. Training configs and checkpoint identity
stay unchanged. Offline multistep evaluation uses independent CUDA FP32 noise,
FP64 Euler integration and CFG combination, and a shifted `[1, 0]` time grid.
The model forward remains BF16; final latents return to FP32 on the GPU for
asynchronous VAE decoding. Effective settings and config hash are saved in
`run.json`. Use a new evaluation `--name` when changing the sampling protocol.

Offline sampling uses five videos per GPU for both sampling and VAE decoding,
matching the default five seeds per prompt. Each video retains its independent
RNG; partial/resumed batches are padded to five and padding videos are not saved.
Batch sizes are recorded in `run.json`; use a new `--name` rather than mixing
existing batch-one media. VAE decoding runs on a dedicated CUDA stream while the
next batch samples.
Only the decoder waits for its raw latents; two decode batches bound GPU memory,
and up to eight encodes overlap GPU work. CUDA graph warmup happens before
concurrent execution. Only uncompressed RGB transport uses
node-local temporary storage; compressed MP4 publication, checksums and receipts
remain in the experiment directory. Codec flags, frame/FPS validation, seeds and
sampling arithmetic are unchanged. Training encoding keeps its existing default.
Complete resumed samples are verified once before scoring instead of twice.

For a quick smoke test use `--name smoke --dimensions imaging_quality
--limit-prompts 8 --samples-per-prompt 1 --no-compile`. This is labeled partial
and never publishes a benchmark aggregate.

## Artifacts and resuming

```text
<experiment>/vbench/<name>/
  protocol.json                     # immutable settings shared by all checkpoints
  index.json                        # evaluated checkpoints and result locations
  results.csv                       # cross-checkpoint dimension/aggregate table
  step-000000500-online/
    run.json                        # immutable protocol/checkpoint/source hashes
    config.json                     # snapshot of resolved training config
    prompts.json                    # exact selected generation prompts/metadata
    videos/000000-0.mp4
    samples/000000-0.json            # video SHA256, prompt index and seed
    vbench_eval_info.json            # explicit paths, original prompts, metadata
    scores/<dimension>_full_info.json
    scores/<dimension>_eval_results.json
    scores/<dimension>_timing.json
    summary.json                    # raw/normalized dimensions, coverage, aggregate
    logs/sampling.log
    logs/<dimension>.log
```

Rerunning identical arguments validates existing sample hashes, skips completed
samples/dimensions and continues missing work. Driver-only fixes preserve existing
media and the original source hash; sampling/loading/scoring code remains pinned.
Changed settings require a new
`--name`. Incomplete videos without receipts and modified media fail explicitly;
remove that individual incomplete MP4 before retrying. Evaluation locks prevent
two processes from writing the same output. Do not delete checkpoints while an
evaluation is loading them; checkpoint retention belongs to the training run.

On NFS/EFS, an atomic JSON rename can commit successfully but report `ENOENT`
after a lost acknowledgement. The shared JSON publisher confirms the target
bytes exactly match the intended payload before accepting that case. Missing
or different content and unrelated storage errors still fail explicitly.

All requested dimensions must finish and cover their selected videos before
`summary.json` is written. Color retains VBench's detected-target denominator and
reports its coverage. Subsets never produce a full benchmark aggregate. Full
944×5/16-dimension runs use the official aggregation script and constants for
Quality, Semantic and Total ×100; raw and normalized per-dimension results are
also retained. Official min/max normalization is **not clipped** (some older rCM
summary scripts clipped to [0,1]). This 944-prompt recipe does not implement the
separate 25-candidate static-filter protocol for temporal flickering, VBench-I2V,
VBench-Long or VBench 2.0. Record the profile name when comparing results.
