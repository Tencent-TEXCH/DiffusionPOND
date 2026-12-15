<div align="center">

# DiffusionPOND — MiniMax-H3 Joint Audio–Video RL (`H3` Branch)

**Scalable and Online Reinforcement Learning for Few-step Diffusion Models**

[![arXiv](https://img.shields.io/badge/arXiv-2612.03900-b31b1b.svg)](https://arxiv.org/abs/2612.03900)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://zhenglin-cheng.com/diffusion_pond/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Models-DiffusionPOND-ffc107.svg)](https://huggingface.co/Tencent-TEXCH/DiffusionPOND)
[![GitHub](https://img.shields.io/badge/GitHub-DiffusionPOND-181717.svg?logo=github)](https://github.com/Tencent-TEXCH/DiffusionPOND)

</div>

This `H3` branch releases the **33B MiniMax-H3 joint audio–video** DiffusionPOND (BoNDMD) training, VA-Judger reward serving, and evaluation codebase built on top of [`verl-omni`](https://github.com/verl-project/verl-omni) and [`vLLM-Omni`](https://github.com/vllm-project/vllm-omni).

> **Looking for Image & Video (SD3.5-M / Wan2.1 1.3B & 14B / Causal-rCM)?** See the [`main`](https://github.com/Tencent-TEXCH/DiffusionPOND/tree/main) branch.

---

## Overview

This codebase trains few-step **MiniMax-H3** joint video–audio generators (initialized with **Pika-H3-Flex** LoRA) using **DiffusionPOND (BoNDMD)**:

- **Shared-base 4-adapter design:** One frozen 33B MiniMax-H3 backbone hosts four independent PEFT LoRA adapters — `default` (online student), `old` (EMA candidate generator), `fake_score` (online–negative mixture critic), and `bon_fake_score` (positive critic) — with zero extra teacher/reference transformer copy.
- **High-throughput joint AV RL stack:** Asynchronous `vLLM-Omni` TP2 rollouts, FSDP2 BF16/FP32 actor updates with FlashAttention-3 varlen packed forwards (`packed_forward=true`), and decoupled multi-GPU **VA-Judger** preference reward serving.
- **Supported tasks:** Text-to-Video+Audio (**T2VA**), First/Last-Frame-to-Video+Audio (**FL2VA**), and Reference-to-Video+Audio (**Ref2VA**, see [`examples/bondmd_trainer/minimax_h3/REF2VA.md`](examples/bondmd_trainer/minimax_h3/REF2VA.md)).

---

## 1. Environment Setup (Training)

### Hardware & System Requirements

- **GPUs:** NVIDIA Hopper GPUs (e.g., H200 / H100) are recommended for FlashAttention-3 (`_flash_3_varlen_hub`). The canonical paper recipe uses **32 training GPUs** (`4 nodes × 8 GPUs`, rollout TP2) plus **8 separate reward GPUs** (`1 node × 8 GPUs`, serving 4 × TP2 VA-Judger backends). Smaller allocations (e.g., 1 node × 8 training GPUs + 2 reward GPUs) are supported directly via Hydra overrides.
- **System tools:** Python 3.12, CUDA toolkit matching PyTorch, `ffmpeg` / `ffprobe` on `PATH`, and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

### Install the Training Environment

```bash
git clone -b H3 https://github.com/Tencent-TEXCH/DiffusionPOND.git DiffusionPOND-H3
cd DiffusionPOND-H3

# 1. Create a Python 3.12 virtual environment
uv venv --python 3.12 --seed /path/to/venvs/h3-train
source /path/to/venvs/h3-train/bin/activate

# 2. Install vLLM and verl-omni with GPU + omni extras
#    pyproject.toml pins the exact tested commits of vllm-omni and verl,
#    along with kernels==0.16.0, diffusers>=0.40.0, and transformers>=5.13.0,<=5.14.1.
uv pip install vllm==0.28.0 --torch-backend=auto
uv pip install -e '.[gpu,omni]' --torch-backend=auto
```

### Headless Linux & Optional Reward Notes

- **Headless OpenCV (no `libGL.so.1`):** If `cv2` fails to import on headless servers, replace `opencv-python` with `opencv-python-headless` while keeping `numpy==2.3.5` for `numba` / `mistral-common` compatibility:
  ```bash
  uv pip uninstall opencv-python
  uv pip install opencv-python-headless numpy==2.3.5
  ```
- **Optional single-sample audio/AV rewards (CLAP + ImageBind):** Not needed for the canonical VA-Judger recipe. Only required if you run CLAP/ImageBind reward ablations:
  ```bash
  uv pip install timm ftfy iopath types-regex
  uv pip install --no-deps git+https://github.com/facebookresearch/ImageBind.git
  ```
- **Verify the training environment:**
  ```bash
  python -c 'import torch, vllm, vllm_omni, verl, verl_omni, torchaudio, kernels; print("torch", torch.__version__, "CUDA", torch.version.cuda, "vllm", vllm.__version__, "H3 RL imports OK")'
  ```

---

## 2. Model Weights & Dataset Preparation

### Download Required Checkpoints

1. **MiniMax-H3 base model** ([`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3), pinned revision `42ed227ee7df40d41602854ae760620d6eb651fe`):
   ```bash
   huggingface-cli download MiniMaxAI/MiniMax-H3 \
     --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
     --local-dir /path/to/MiniMax-H3
   ```
   The rollout engine reads `${model_root}/FL2VA` (or `${model_root}/Ref2VA` for Ref2VA) and the actor reads `${model_root}/transformer` (or `${model_root}/transformer_ref`).

2. **Pika-H3-Flex few-step LoRA initialization** ([`Pika-Labs/Pika-H3-Flex`](https://huggingface.co/Pika-Labs/Pika-H3-Flex)):
   ```bash
   huggingface-cli download Pika-Labs/Pika-H3-Flex \
     --local-dir /path/to/Pika-H3-Flex
   ```
   `pika_root` points to `/path/to/Pika-H3-Flex/fl2va` (for T2VA/FL2VA) or `/path/to/Pika-H3-Flex/ref2va` (for Ref2VA). Each directory contains `adapter.safetensors` and `manifest.json`, from which Hydra automatically resolves LoRA `rank=128`, `alpha=128`, `target_modules`, native step schedule `[1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0]`, and video/audio flow shifts `12.0 / 3.0`.

3. **VA-Judger reward model & upstream source** ([`ShareLab-SII/VA-Judger`](https://huggingface.co/ShareLab-SII/VA-Judger) & [`github.com/ShareLab-SII/VA-Judger`](https://github.com/ShareLab-SII/VA-Judger)):
   ```bash
   git clone https://github.com/ShareLab-SII/VA-Judger.git /path/to/VA-Judger
   huggingface-cli download ShareLab-SII/VA-Judger \
     --local-dir /path/to/models/VA-Judger
   ```

### Prepare Training & Validation Parquet Data

`bondmd_h3.yaml` expects `${dataset_root}/train.parquet` and `${dataset_root}/test.parquet` with the standard `verl-omni` multimodal prompt schema:

| Column | Type / Example |
| :--- | :--- |
| `data_source` | `str`, e.g. `"va_judger_vggsound"` |
| `prompt` | `list[dict]`, e.g. `[{"role": "user", "content": "<audio-video prompt>"}]` |
| `ability` | `str`, `"text_to_audio_video"` |
| `reward_model` | `dict`, `{"style": "model", "ground_truth": "<prompt>"}` |
| `extra_info` | `dict`, `{"split": "train", "index": 0}` |

Example script to convert a plain-text prompt list (one prompt per line, e.g., VGGSound captions) into `train.parquet` / `test.parquet`:

```python
import pandas as pd

prompts = [line.strip() for line in open("prompts.txt") if line.strip()]
rows = [
    {
        "data_source": "va_judger_vggsound",
        "prompt": [{"role": "user", "content": text}],
        "ability": "text_to_audio_video",
        "reward_model": {"style": "model", "ground_truth": text},
        "extra_info": {"split": "train", "index": idx},
    }
    for idx, text in enumerate(prompts)
]
pd.DataFrame(rows).to_parquet("/path/to/vggsound-parquet/train.parquet", index=False)
```

For **Ref2VA** cached datasets (e.g., SMD-H3-Ref2VA), use [`examples/bondmd_trainer/minimax_h3/prepare_ref2va_cache_data.py`](examples/bondmd_trainer/minimax_h3/prepare_ref2va_cache_data.py) as documented in [`examples/bondmd_trainer/minimax_h3/REF2VA.md`](examples/bondmd_trainer/minimax_h3/REF2VA.md).

---

## 3. Reward Service Setup (VA-Judger)

The canonical H3 DiffusionPOND recipe uses **VA-Judger** as a **group-wise pairwise comparison scorer** over each prompt's Bo4 candidate group (`buffer_size=4`).

- All $\binom{4}{2} = 6$ unordered pairs are scored in **both orders** (**12 directed requests per group**) using the official `dimension_scores` prompt.
- For each candidate, scores are averaged across both positions and its 3 opponents (6 observations):
  - $\text{overall} = (A + B + E) / 30$
  - $\text{audio} = C / 10$
  - $\text{video} = D / 10$
  - $\text{reward} = \frac{1}{3}(\text{overall} + \text{audio} + \text{video})$
- Because VA-Judger requires a comparison group, singleton online diagnostics are disabled (`actor_rollout_ref.model.bondmd.online_reward=false`, enforced by `run_minimax_h3.py`).
- The service enforces batch-invariant vLLM inference (`VLLM_BATCH_INVARIANT=1`), disables KV prefix caching (`bi033_noprefix_v2`) to prevent cross-request score drift, uses `FORCE_QWENVL_VIDEO_READER=decord`, and includes constrained JSON recovery (`/predict_scores`) for malformed outputs.

### Step 3.1: Install the Independent Reward Environment

> **Important:** Always install VA-Judger in a **separate** virtual environment. Do **not** mix it with the training environment (`vllm==0.28.0`), because VA-Judger requires pinned `vllm==0.33.0`, `torch==2.14.0`, `transformers==5.19.0`, `ms-swift==4.6.0`, `librosa==0.11.0`, and `decord==0.6.0` plus AV modality/cache patches.

```bash
bash examples/bondmd_trainer/minimax_h3/va_judger/setup_reward_env.sh /path/to/venvs/va-judger
```

`setup_reward_env.sh` automatically runs `patch_reward_vllm033.py`, which verifies upstream file hashes and applies the required Qwen3-Omni AV modality and preprocessing-cache fixes.

### Step 3.2: Configure and Launch VA-Judger GPU Backends

Copy [`examples/bondmd_trainer/minimax_h3/va_judger/backend.yaml`](examples/bondmd_trainer/minimax_h3/va_judger/backend.yaml) and fill in your local paths:

```yaml
source_root: /path/to/VA-Judger/videorl
backend:
  model: /path/to/models/VA-Judger
  dump_path: /path/to/reward-logs/backend0/inferences.jsonl
  host: 127.0.0.1
  port: 8122
  prompt_mode: dimension_scores
  temperature: 0
  top_p: 1
  vllm_tensor_parallel_size: 2
  vllm_gpu_memory_utilization: 0.8
  vllm_max_model_len: 24576
  vllm_max_num_seqs: 24
  max_new_tokens: 2048
```

Ensure `ffmpeg` is on `PATH`, then launch one or more TP2 backends (for an 8-GPU reward node, launch 4 TP2 backends on ports `8122`, `8124`, `8126`, `8128` using distinct `dump_path`s and `CUDA_VISIBLE_DEVICES`):

```bash
# Backend 0 (GPUs 0,1 -> port 8122)
CUDA_VISIBLE_DEVICES=0,1 /path/to/venvs/va-judger/bin/python -u \
  examples/bondmd_trainer/minimax_h3/va_judger/run_backend.py \
  --config /path/to/reward-configs/backend0.yaml

# Optional: launch additional TP2 backends on GPUs (2,3), (4,5), (6,7) on ports 8124, 8126, 8128
```

### Step 3.3: Launch the CPU Grouping Proxy & Verify Health

Start the lightweight grouping proxy in front of all running backends (point training's `reward_endpoint` to this proxy):

```bash
/path/to/venvs/va-judger/bin/python -u \
  examples/bondmd_trainer/minimax_h3/va_judger/serve_proxy.py \
  --host 0.0.0.0 --port 8123 \
  --backend-url http://127.0.0.1:8122 \
                http://127.0.0.1:8124 \
                http://127.0.0.1:8126 \
                http://127.0.0.1:8128
```

Verify the proxy before starting training (if the training cluster runs on different hosts, replace `127.0.0.1` with the reward host's reachable IP):

```bash
curl -s http://<REWARD_HOST>:8123/health | python3 -m json.tool
```

Expected fields include `"status": "healthy"`, `"group_size": 4`, `"bidirectional": true`, `"pairs_per_group": 12`, and `"reward_protocol": "va_judger_bi033_avfix_v1"`. Full VA-Judger implementation notes are in [`examples/bondmd_trainer/minimax_h3/va_judger/README.md`](examples/bondmd_trainer/minimax_h3/va_judger/README.md).

---

## 4. Reproduction Configurations & Training

### Provided Experiment Configurations

All H3 DiffusionPOND configs inherit from [`verl_omni/trainer/config/bondmd_h3.yaml`](verl_omni/trainer/config/bondmd_h3.yaml) (or [`bondmd_h3_ref2va.yaml`](verl_omni/trainer/config/bondmd_h3_ref2va.yaml) for Ref2VA). Ready-to-use experiment YAMLs live under [`examples/bondmd_trainer/minimax_h3/experiments/`](examples/bondmd_trainer/minimax_h3/experiments/):

| Config Name | Task | NFE & Schedule | Key BoNDMD Settings | Target Hardware |
| :--- | :---: | :---: | :--- | :--- |
| **`pika_vggsound_4step_tp2_rho05_replay2_random_500.yaml`** *(recommended)* | T2VA (832×480, 124f @ 24fps) | **4 steps** `[1.0, 0.75, 0.5, 0.25, 0.0]` | `bon_n=4`, `buffer_size=4`, `rho=0.5`, `score_updates=4`, `replay=2`, `renoise=random`, `dmd_projection=false`, `lr=1e-4`, `steps=500` | 32 train GPUs (`4×8`, TP2) + 8 reward GPUs |
| **`pika_vggsound_2step_tp2_rho05_replay4_500_random.yaml`** | T2VA (832×480, 124f @ 24fps) | **2 steps** `[1.0, 0.75, 0.0]` | `bon_n=4`, `buffer_size=4`, `rho=0.5`, `score_updates=4`, `replay=4`, `renoise=random`, `lr=1e-4`, `steps=500` | 32 train GPUs (`4×8`, TP2) + 8 reward GPUs |
| **`pika_vggsound_2step_tp2_rho05_replay4_500.yaml`** | T2VA (832×480, 124f @ 24fps) | **2 steps** `[1.0, 0.75, 0.0]` | Same as above with last-step re-noising (`generator_renoise_time_strategy=last`) | 32 train GPUs (`4×8`, TP2) + 8 reward GPUs |
| **`bondmd_h3_ref2va.yaml`** | Ref2VA | Native 6-step manifest (or 2/4-step override) | Inherits `bondmd_h3` with `Ref2VA` rollout + `transformer_ref` actor | Configurable via Hydra |

> **Common defaults in `bondmd_h3.yaml`:** `train_batch_size=32`, `bon_n=4`, `buffer_size=4`, `fake_worst_mix_ratio=0.5`, `score_lr=1e-4`, `actor.optim.lr=1e-4`, `betas=[0.9, 0.99]`, `clip_grad=1.0`, `old_policy_decay_schedule=delayed_linear_to_0_999`, `video_flow_shift=12.0`, `audio_flow_shift=3.0`, `packed_forward=true`, `save_freq=50`, `save_lora_only=true`.

### Step 4.1: Start Ray Across Training Nodes

On the head training node (rank 0):

```bash
source /path/to/venvs/h3-train/bin/activate
ray start --head --port=6379 --num-gpus=8
```

On each worker training node (ranks 1..3 for 32 GPUs):

```bash
source /path/to/venvs/h3-train/bin/activate
ray start --address=<HEAD_NODE_IP>:6379 --num-gpus=8
```

### Step 4.2: Inspect the Resolved Config (Dry Run)

Verify all paths, schedules, and Hydra interpolations before allocating workers:

```bash
bash examples/bondmd_trainer/minimax_h3/va_judger/train_pika_h3_flex_480p.sh \
  --config-dir examples/bondmd_trainer/minimax_h3/experiments \
  --config-name pika_vggsound_4step_tp2_rho05_replay2_random_500 \
  model_root=/path/to/MiniMax-H3 \
  pika_root=/path/to/Pika-H3-Flex/fl2va \
  dataset_root=/path/to/vggsound-parquet \
  output_root=/path/to/outputs/h3_4step_run/train \
  reward_endpoint=http://<REWARD_HOST>:8123 \
  reward.reward_functions.va_judger.media_dir=/path/to/outputs/h3_4step_run/media \
  --cfg job --resolve
```

### Step 4.3: Launch Training

Remove `--cfg job --resolve` to start training on the Ray head node:

```bash
export PYTHONUNBUFFERED=1
export VERL_LOGGING_LEVEL=INFO
export WANDB_MODE=offline

bash examples/bondmd_trainer/minimax_h3/va_judger/train_pika_h3_flex_480p.sh \
  --config-dir examples/bondmd_trainer/minimax_h3/experiments \
  --config-name pika_vggsound_4step_tp2_rho05_replay2_random_500 \
  model_root=/path/to/MiniMax-H3 \
  pika_root=/path/to/Pika-H3-Flex/fl2va \
  dataset_root=/path/to/vggsound-parquet \
  output_root=/path/to/outputs/h3_4step_run/train \
  reward_endpoint=http://<REWARD_HOST>:8123 \
  reward.reward_functions.va_judger.media_dir=/path/to/outputs/h3_4step_run/media
```

To run the **2-step** ablation instead, switch `--config-name` to `pika_vggsound_2step_tp2_rho05_replay4_500_random`.

### Common Hydra Overrides

- **Scale down to 1 node (8 GPUs):**
  `trainer.nnodes=1 trainer.n_gpus_per_node=8 data.train_batch_size=8`
- **Switch task to FL2VA:**
  `actor_rollout_ref.rollout.pipeline.task=fl2va`
- **Enable PDMD endpoint projection or frozen-base DMD regularization:**
  `actor_rollout_ref.model.bondmd.dmd_projection=true` / `actor_rollout_ref.model.bondmd.base_dmd_weight=0.1`
- **Train a fresh residual LoRA on a physically merged H3 + Pika backbone:**
  `actor_rollout_ref.model.bondmd.merge_pretrained_lora=true actor_rollout_ref.model.bondmd.generator_lora_rank=64 actor_rollout_ref.model.bondmd.generator_lora_alpha=64`
- **Training logs & checkpoints:** Scalars are logged to console, TensorBoard, and `${output_root}/checkpoints/metrics.jsonl`; per-prompt candidate/subset records are written to `bondmd_samples.jsonl`. Checkpoints save all four adapters plus optimizer/scheduler/RNG/dataloader state every `trainer.save_freq` steps.

See [`examples/bondmd_trainer/minimax_h3/README.md`](examples/bondmd_trainer/minimax_h3/README.md) for the complete algorithmic and option reference.

---

## 5. Evaluation & Testing

### Paired Baseline vs. Trained Evaluation (`scripts/pika_eval`)

Use [`scripts/pika_eval/eval.py`](scripts/pika_eval/eval.py) to export FSDP2 shards into a standalone online LoRA adapter, sample paired audio–video clips (initial Pika vs. trained online adapter on identical prompts/seeds), score both orders against direct VA-Judger `/predict` endpoints, and build a self-contained HTML video gallery (`index.html`):

```bash
# Copy and edit scripts/pika_eval/example.json -> /path/to/my-eval/config.json
python3 scripts/pika_eval/eval.py validate --config /path/to/my-eval/config.json
python3 scripts/pika_eval/eval.py export   --config /path/to/my-eval/config.json
python3 scripts/pika_eval/eval.py sample   --config /path/to/my-eval/config.json
python3 scripts/pika_eval/eval.py score    --config /path/to/my-eval/config.json
python3 scripts/pika_eval/eval.py gallery  --config /path/to/my-eval/config.json
```

See [`scripts/pika_eval/README.md`](scripts/pika_eval/README.md) for full details.

### CPU Unit Tests

```bash
python -m pytest -q \
  tests/pipelines/test_h3_bondmd.py \
  tests/pipelines/test_bondmd_alignment.py \
  tests/pipelines/test_h3_generator_renoise.py \
  tests/pipelines/test_bondmd_ref2va.py \
  examples/bondmd_trainer/minimax_h3/va_judger/test_grouped_reward.py \
  examples/bondmd_trainer/minimax_h3/va_judger/test_structured_recovery.py
```

---

## 6. Key H3 DiffusionPOND Files

- `verl_omni/trainer/config/bondmd_h3.yaml` & `bondmd_h3_ref2va.yaml` — Canonical Hydra schemas for T2VA/FL2VA and Ref2VA.
- `verl_omni/trainer/diffusion/bondmd.py` & `bondmd_diagnostics.py` — BoN candidate selection, mixture weights, FM noise pairs, DMD targets, and diagnostics.
- `verl_omni/workers/engine/fsdp/bondmd_impl.py` — FSDP2 multi-adapter score & generator update engine.
- `verl_omni/pipelines/minimax_h3_bondmd/` — MiniMax-H3 / Pika-H3-Flex schedules, LoRA key mapping, FA3 varlen packed forward, text/Ref2VA caching, and vLLM-Omni rollout adapter.
- `examples/bondmd_trainer/minimax_h3/` — Launcher (`run_minimax_h3.py`), experiment configs (`experiments/`), and VA-Judger reward service (`va_judger/`).
- `scripts/pika_eval/` — Checkpoint export, paired sampling, VA-Judger scoring, and HTML gallery generator.

---

## Acknowledgements

This branch builds upon [`verl-omni`](https://github.com/verl-project/verl-omni), [`verl`](https://github.com/verl-project/verl), and [`vLLM-Omni`](https://github.com/vllm-project/vllm-omni), and integrates open-source models and rewards from [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex), and [VA-Judger](https://github.com/ShareLab-SII/VA-Judger).

---

## Citation

If you find DiffusionPOND useful in your research, please cite:

```bibtex
@article{cheng2026diffusionpond,
  title   = {DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models},
  author  = {Zhenglin Cheng and Peng Sun and Jun Xie and Jiacheng Liu and Jiaming Liu and Jiaqi Wang and Tao Lin},
  journal = {arXiv preprint arXiv:2612.03900},
  year    = {2026}
}
```
