# DiffusionPOND Experiment Configurations

All experiment configs are declarative YAML files supporting `extends` inheritance and `${ENV_VAR}` path expansion (zero hardcoded machine paths). Validate any config without downloading weights or allocating GPUs:

```bash
visual-rl --config <path/to/config.yaml> --validate
```

## Directory Structure

```text
configs/
├── models/                       # Reusable Wan2.1 1.3B / 14B model presets (Base, rCM, SMD)
├── pond/
│   ├── image/                    # SD3.5-M-Turbo (4-step) POND main recipes & ablations
│   │   ├── base/                 # Per-reward base configs (PickScore, GenEval, OCR, Multi-Reward)
│   │   ├── common.yaml           # Shared 10k-budget / 5000-update hyperparameters
│   │   ├── {pickscore,geneval,ocr,multireward}_rho05.yaml
│   │   ├── {pickscore,geneval,ocr,multireward}_rho0.yaml
│   │   └── ablations/            # N, rho, EMA, top-k, bottom-k, optimality, stability
│   ├── video/                    # Wan2.1-T2V 1.3B & 14B POND recipes & ablations
│   │   ├── mqta13_gray_bon8_rho05.yaml        # 1.3B rCM (8 GPUs)
│   │   ├── mqta13_gray_bon8_rho05_32gpu.yaml  # 1.3B rCM (32 GPUs, paper main)
│   │   ├── 14b/                  # Wan2.1-T2V-14B rCM recipes & renoising ablations
│   │   ├── anyflow/              # Wan2.1-T2V-1.3B AnyFlow recipes
│   │   ├── smd/                  # Wan2.1-T2V-1.3B SMD recipes
│   │   └── ablations/            # N, rho, EMA, top-k, bottom-k, CFG teacher, fake_steps, replay, rollout steps
│   └── causal/                   # Autoregressive Causal-rCM Wan2.1-1.3B (chunk=3 & chunk=1)
└── baselines/                    # Aligned multi-step & ReFL baseline recipes
    ├── image/sd35m/art/          # SD3.5-M DiffusionART baselines
    └── video/wan_t2v/
        ├── multistep/            # Wan2.1-T2V 1.3B & 14B (ART, Flow-GRPO-Fast, DiffusionNFT, ReFL)
        └── refl/                 # 4-step rCM ReFL baseline
```

## Required Environment Variables

### Image (SD3.5-M-Turbo)
- `SD3_MODEL`, `SD3_TURBO`: SD3.5-Medium checkpoint directory and TensorArt 4-step turbo LoRA directory.
- `PAPER_OUTPUT_ROOT`: output root directory.
- Reward-specific: `PICKSCORE_MODEL`, `PICKSCORE_PROCESSOR`, `GENEVAL_MANIFEST`, `GENEVAL_PYTHON`, `OCR_MANIFEST`, `CLIP_MODEL`, `HPS_MODEL`, and corresponding `*_TRAIN_MANIFEST` / `*_EVAL_MANIFEST` (can be prepared automatically via `python -m visual_rl.prepare_assets`).

### Video (Wan2.1-T2V & Causal-rCM)
- `WAN_T2V_TRANSFORMER`, `WAN_T2V_REVISION`, `WAN_T2V_BASE_MODEL`, `DANCEGRPO_ROOT`
- Model presets (`configs/models/` & specialized configs):
  - `WAN_T2V_1_3B_BASE_CHECKPOINT`, `WAN_T2V_1_3B_RCM4_CHECKPOINT`, `WAN_T2V_1_3B_SMD4_CHECKPOINT`, `WAN_T2V_1_3B_ANYFLOW_CHECKPOINT`
  - `WAN_T2V_14B_BASE_CHECKPOINT`, `WAN_T2V_14B_RCM4_CHECKPOINT`
  - `WAN_CAUSAL_C3_CHECKPOINT`, `WAN_CAUSAL_C1_CHECKPOINT`
- Reward & prompts: `VIDEO_REWARD_MODEL`, `VIDEO_REWARD_REVISION`, `VIDEO_REWARD_BACKBONE`, `WAN_T2V_TRAIN_MANIFEST`, `WAN_T2V_EVAL_MANIFEST` (and optional `*_SHA256`).
