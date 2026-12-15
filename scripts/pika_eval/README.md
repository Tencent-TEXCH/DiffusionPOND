# Pika-H3-Flex BoNDMD evaluation

Cluster entry point: `scripts/pika_eval/eval.py`.
Evaluates **initial Pika versus the online default adapter** (not EMA/fake score),
using identical prompts/seeds and a configurable sampling schedule. It exports
FSDP2 shards, samples audio/video, scores both position orders with VA-Judger,
and generates `index.html` with embedded, individually playable videos.

## Configure

Copy `example.json` to a new experiment directory and edit:

- `checkpoint`: complete `global_step_N/actor` directory; its ancestor `train.yaml`
  identifies original-base/direct-adapter versus physically merged-base/new-adapter.
- `output`: a **new absolute EFS directory** for different evaluation settings.
- `prompts`: JSON array of strings or objects with `id`, `prompt` (or `prompt_av`),
  optional `seed`; JSONL also supported. IDs must be unique ASCII letters/digits/`_`/`-`.
- `sampling.steps`: 6 uses the official `[1,.75,.5,.25,.1,.04,0]` schedule;
  2 uses `[1,.75,0]`; 3 uses `[1,.5,.1,0]`. The latter two are short-step ablations.
  For other counts, supply `sampling.schedule` explicitly (steps+1 endpoints).
- `sampling.width`, `height`: multiples of 32; default 832×480.
- `sampling.seconds` **or** `frames`: 5–15 seconds supported; default 5 seconds, native 24fps.
  H3 rounds up to frames congruent to 5 modulo 17: 5 seconds → 124 frames.
  Requested and actual frame counts are recorded. Arbitrary playback FPS is not supported.
- `sampling.seed`: default42, overridable per prompt.
- `execution.gpus`: idle local GPU indices, default `[0]`, maximum four workers.
  Each worker loads once, samples its baseline subset, then loads the trained adapter.
  Use 1–2 workers initially: full pipeline replicas consume substantial CPU memory.
- `reward.endpoints`: direct backend `/predict` servers, **not** the four-candidate proxy.

The release revision is pinned. Model-specific video/audio shifts remain 12/3 and
are verified against actual scheduler sigmas after sampling. Network BF16, LoRA
FP32; physical Pika merge uses BF16 as in training. This tool is for this Pika/H3
release, not an arbitrary diffusion model launcher.

## Run on an idle sampling development machine

```bash
EVAL=scripts/pika_eval/eval.py
CONFIG=/path/to/my-eval/config.json
python3 "$EVAL" validate --config "$CONFIG"
/tmp/bondmd-perf-venv/bin/python "$EVAL" export --config "$CONFIG"
python3 "$EVAL" sample --config "$CONFIG"
```

`export` needs the training-compatible PyTorch environment for DTensor loading;
`sample` launches workers using `execution.sample_python` (the configured Pika
inference environment). The temporary training interpreter path may differ on a
new machine: replace it with a compatible installed environment. GPU occupancy
is checked before launching; the tool never stops other processes.

## Score on the reward backend host

Run where `/proc/<backend-pid>/environ` is readable and the EFS videos are mounted:

```bash
python3 scripts/pika_eval/eval.py score \
  --config /path/to/my-eval/config.json
```

For a Koala reward pod, execute this same command with `koala-cli pod exec`.
Configure localhost backend ports in `reward.endpoints`. The script checks
`VLLM_BATCH_INVARIANT=1` and `va_judger_bi033_avfix_v1`; it does not start/reconfigure
reward services. Each prompt submits `[baseline, trained]` and `[trained, baseline]`
together. Returned IDs, dimensions, finite values and 0–10 ranges are validated.
Results average the two orientations. Audio=C/10, video=D/10,
overall=(A+B+E)/30, combined=mean(audio,video,overall).
These are paired-comparison scores; do not mix with scores from different comparison groups.

`all` runs export→sample→score→gallery on one host, using configured interpreters;
use separate stages when reward and sampling run on different hosts.

## Preview, download and resume

```bash
python3 "$EVAL" gallery --config "$CONFIG"
```

`index.html` supports partial previews. Copy `index.html`, `baseline/`, `trained/`
and optionally JSON reports together to the local machine, preserving relative paths.
Videos stay embedded with their audio tracks; no hosting/tunnel is required.

Repeat the same stage command to resume. Completed videos are reused only when
settings, prompt, seed and file hashes match. Changed settings require a fresh
output directory. An existing export must match checkpoint shard inventory and
training config. A failed stage retains completed artifacts and logs. Never edit
checkpoint files in place or copy unverified old videos into an output directory.

Outputs: `run.json`, `online.safetensors`, `export.json`, `worker*.log/json`,
`baseline/*.mp4/json`, `trained/*.mp4/json`, `scores/*.json`,
`reward_runtime.json`, `reward_summary.json`, `index.html`.

CPU regression tests: `python3 -m unittest discover -s scripts/pika_eval -p 'test_*.py'`.

For a local SSH download (also supports partial previews):

```bash
python3 /path/to/pika_eval/download.py --host dev1 \
  --remote /path/to/my-eval --local /path/to/local/my-eval
```

This downloads videos, metadata and rewards, rebuilds the local HTML, and excludes
large checkpoint/adapter weights. Re-run after more videos or scores complete.

`sampling.trim_to_requested=true` delivers only the first requested frames and matching audio samples (e.g. 120 frames / 5 seconds), without resizing or retiming. Default false preserves native aligned output.

Reward scoring requires `bi033_noprefix_v2`: batch invariance enabled and KV prefix caching disabled. The scoring revision is included in result fingerprints, so pre-fix scores cannot be silently reused. Archive old score files before rescoring; do not overwrite historical evidence.
