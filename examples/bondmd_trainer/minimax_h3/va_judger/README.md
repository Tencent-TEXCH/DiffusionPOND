# VA-Judger for H3 BoNDMD

This recipe uses the official VA-Judger model through ms-swift and vLLM. It needs
four generated audio/video candidates per prompt. It is not a single-video reward.

## Score definition

All six unordered pairs are evaluated in both orders (12 directed requests) using
the upstream `dimension_scores` prompt. Both orders of a pair are submitted together
to the same backend. For each candidate, average the following scores over both
positions and its three opponents (six observations per candidate):

- overall: `(A + B + E) / 30`
- audio: `C / 10`
- video: `D / 10`

The final scalar is the equally weighted mean of those three components. Missing
or invalid dimension scores, missing candidates, and service errors fail the required
reward instead of introducing a synthetic tie. A legitimate final tie with all
five valid dimension scores is accepted; the binary winner is not used in this
dimension-score objective. Numeric bounds match the upstream parser (0–10). Singleton `online_reward` logging
is disabled because this scorer requires a comparison group.

## Execution

`setup_reward_env.sh /path/to/new/reward-venv` creates an independent environment
with vLLM 0.33.0, Torch 2.14.0, Transformers 5.19.0 and Swift 4.6.0. It does not
replace training packages or the old `/tmp/va-judger-venv` service. Run setup once
on each new reward host; never point it at a running service or training environment.
Copy `backend.yaml` into the experiment directory and set `source_root` (the upstream
`VA-Judger/videorl` directory), `backend.model` and `backend.dump_path`.
Ports, TP, concurrency and memory limits are ordinary YAML fields using the upstream
argument names. The default is localhost:8122, TP2 and 24 concurrent sequences.
The log run ID derives from the dump directory. Select GPUs with `CUDA_VISIBLE_DEVICES`
and supply FFmpeg on `PATH`; service settings go directly from YAML to upstream arguments, without `REWARD_*` wrappers.

```bash
CUDA_VISIBLE_DEVICES=0,1 /path/to/reward-venv/bin/python -u \
  examples/bondmd_trainer/minimax_h3/va_judger/run_backend.py --config /path/to/backend.yaml
```

Alternatively activate that environment and call `start_reward.sh --config ...`.
The launcher verifies the same pinned runtime and AV cache patches before loading weights.
Start the separate CPU grouping service with `/path/to/reward-venv/bin/python serve_proxy.py --backend-url http://127.0.0.1:8122
--port 8123` (as one command). It uses the same `GroupedReward` aggregation and
allows group logic to be tested and restarted without reloading model weights.
Use `train_pika_h3_flex_480p.sh` with explicit Hydra GPU and rollout options.
The recipe already sets `online_reward=false` for group scoring. The combined
`serve_grouped.py` entry point remains available for standalone experiments;
production uses the separate grouping service and upstream `/predict` interface.

The client exports each candidate once in local `/tmp`, asynchronously sends its
prompt UID and candidate index, and deletes the media after the request finishes.
The service waits for a complete group without holding the inference lock, drains
ready groups without a batching timer, and runs the official model on a worker
thread. KV prefix caching and encoder-result caching remain enabled. Joint
audio/video inputs bypass the multimodal preprocessing cache because independently
cached streams can lose their pairing or reuse prompt updates for a different
audio length. Other preprocessing modes retain their cache. Scores are not cached
across training steps.

`FORCE_QWENVL_VIDEO_READER=decord` avoids the host's incomplete TorchCodec/FFmpeg
shared-library setup. FFmpeg on `PATH` is required for audio decoding; librosa is fixed to
0.11.0 because 1.0 removes the MP4 fallback used by this Swift path.
The model sees both video and generated audio, with the upstream frame sampling,
pixel limits, scoring prompt and BF16 inference retained.

`run_backend.py` enforces batch-invariant inference (`VLLM_BATCH_INVARIANT=1`),
normal CUDA Graph (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`), and deterministic custom
all-reduce (`disable_custom_all_reduce=False`). `run_backend.py` adds this Swift
constructor option in memory without editing the shared upstream VA-Judger source.
The original prompt, AV preprocessing, scoring formula and M-RoPE are unchanged.

`patch_reward_vllm033.py` verifies pinned upstream source hashes and applies only
the overlapping AV KV-key and joint-AV preprocessing-cache fixes in the independent
reward environment. vLLM 0.33 already preserves deepstack modality metadata, so
that old patch is not reapplied. Setup and start both verify patches; reapplication
is idempotent and unknown versions or source changes fail closed. The old
`patch_reward_vllm.py` remains for legacy 0.28 environments only.

The backend health endpoint advertises `va_judger_bi033_avfix_v1`; the proxy
and training launcher require it, and the launcher also checks 12-pair scoring.
A legacy service causes new training to fail before allocating training workers.

Existing services and submitted job snapshots do not hot-reload these changes.
Future deployments must use these updated scripts (backend and proxy); restarting
an old frozen bundle will still use its old scoring path. Do not restart a running
training's service to switch reward definitions mid-run.

The controlled 0.33 benchmark measured 6.84 s per warm 12-pair batch with these
flags versus 7.90 s with custom all-reduce disabled. This is not end-to-end training
throughput: bidirectional scoring doubles the number of requests versus six
one-way pairs. Repeatability was tested over three cold starts; it is not a
promise of bitwise equivalence across arbitrary hardware/software versions.

## Validation and timing

Cache-fix regression on 2026-10-31 (dev1, TP2): 8 CPU tests passed, plus
10 sequential requests, a 4-request mixed batch and 18 full-score requests.
Changing only audio invalidated KV reuse before the new audio tokens; identical
requests retained prefix-cache hits. Same-audio/new-video and shorter-audio inputs
completed successfully. All 18 full outputs contained valid A–E scores. The median
for six-pair control-media replay was 3.645 s; this is not fresh-training throughput.
Repeated scoring still varied by up to 3/10 in one dimension across three runs;
cache correctness does not establish reward stability. Prefix-cache invalidation and AV pairing were verified across sequential and mixed-batch replays.

- `test_grouped_reward.py`: score formula, asynchronous group separation and errors.
- `test_client_media.py`: real exporter, audio/video streams, async HTTP and cleanup,
  including streamed H3 `[1,T,H,W,C]` and existing channel-first layouts.
- `benchmark_reward.py`: six-pair API latency and strict score validation.

Repeated-input timings can benefit from multimodal/prefix cache hits. Fresh-input
throughput must be reported separately. `inference_batch_seconds` includes media
preprocessing and vLLM execution; it is not a measurement of GPU kernel time alone.
Historical measurements below predate the AV cache corrections and are not current
cache-correctness or performance validation. Measured on H200, BF16, unchanged
upstream scoring prompt, pixel limits and audio:

| Configuration | Bo4 / six pairs, warm median | 18-pair replay median |
|---|---:|---:|
| TP1, max sequences 8 | 3.91 s | 8.64 s |
| TP1, max sequences 24 | 3.58 s | 6.10 s |
| TP2, max sequences 24 | 3.11 s | 4.87 s |

The 18-pair replay timing improves about 29% by increasing TP1 concurrency from
8 to 24, then another 20% with TP2. These use repeated inputs and benefit from
multimodal/prefix caches. Three fresh prompt groups took 12.34 s (TP1/max8) and
12.30 s (TP1/max24), showing why replay speed must not be presented as fresh-input
throughput. The final TP2 grouping proxy processed three replay groups in 7.26 s;
this includes group assembly, queueing and multiple inference batches.
The six-pair Swift preprocessing-only test measured 0.259 s after warmup.
A full reward-manager → real VA-Judger check using H3-shaped inputs and
decoded/re-encoded existing videos took 3.495 s for one Bo4 group: 3.175 s
model-batch time and 0.223–0.300 s encoding per candidate, with zero errors.
This is a transcoded replay measurement, not fresh training throughput.
The first real H3 rollout exposed a retained singleton batch dimension in reward
video input. The client now removes that dimension as a view before calling the
existing exporter; an audio/video regression test covers the actual input layout.
### Malformed score recovery (2026-11-05)

Normal requests retain the original long scoring prompt and bidirectional pairing.
If dimension parsing fails, recover only from explicit five-addend summaries for
both videos: require complete A–E sections, scores in range, correct sums, and
agreement with every recognizable body score. Unknown video IDs are never
remapped. This recovery requires no inference.

If recovery is impossible, re-evaluate only malformed directions once using
`/predict_scores`. The same upstream AV request builder, model, cache fixes and
batch-invariant settings are used; only the system prompt and request-local
structured-output regex change. Output is fixed A–E JSON with two scores per
dimension. Normal request configuration is not mutated. Successful scores are
preserved. Persistent invalid output fails closed: no zero fill or group skipping.

Restart both backend (`start_reward.sh`) and proxy (`serve_proxy.py`) for new runs.
The proxy checks backend health `structured_recovery=1`, rejecting incompatible
old backends instead of silently falling back to repeated deterministic requests.
Recovery responses are marked `recovery=constrained_scores` in inference JSONL.

### Cross-request scoring reproducibility

The `bi033_noprefix_v2` scorer disables vLLM KV prefix caching. On the validated VA-Judger runtime, replaying historical requests reproduced different scores for identical media despite batch invariance; disabling only prefix caching removed that history dependence. Multimodal preprocessing and encoder caching remain unchanged. New proxies reject older backends. Preserve old score files for audit; do not reuse or pool pre-fix scores with this revision. Running services are unchanged until restarted.
