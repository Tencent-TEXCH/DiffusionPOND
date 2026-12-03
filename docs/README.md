# Documentation

## DiffusionPOND Guides

| Goal | Guide |
| --- | --- |
| Install and quick start | [README](../README.md#installation) |
| DiffusionPOND algorithm & training loop | [DiffusionPOND guide](pond.md) |
| Experiment configs overview | [POND configs](../configs/pond/README.md) |
| Wan2.1-T2V rollout steps & replay | [Wan POND rollout steps](wan-pond-rollout-steps.md) |
| AnyFlow Wan2.1-T2V integration | [AnyFlow guide](anyflow.md) |
| Autoregressive Causal-rCM Wan POND | [Causal Wan POND](wan-causal-pond.md) |
| Aligned multi-step baselines (ART/NFT/Fast/ReFL) | [Baselines guide](art-baselines.md) |

## Setup & Runners

| Goal | Guide |
| --- | --- |
| Image runner (SD3.5-M) | [SD3 setup and training](sd3-runner.md) |
| Video environment installation | [Pinned video installation](video-installation.md) |
| Wan2.1 runner & FSDP2 | [Wan runner](wan-runner.md) |
| Hopper FlashAttention-3 setup | [Wan FA3](wan-fa3.md) |
| Wan2.1-T2V ReFL baseline | [Wan T2V ReFL](wan-t2v-refl.md) |
| Multi-GPU / multi-node launch | [Distributed execution](distributed-execution.md) |
| Checkpoints, resume & export | [Checkpoint guide](checkpoint-resume.md) · [Model export](model-export.md) |

## Rewards, Data & Evaluation

- [Prompt manifests](prompt-data.md)
- Image rewards: [PickScore](sd3-runner.md), [GenEval](geneval.md), [OCR](sd3-ocr.md), [Aesthetic](sd3-aesthetic.md), [CLIPScore](sd3-clipscore.md), [Composite rewards](composite-rewards.md)
- Video rewards & benchmarks: [VideoReward](video-reward.md), [VBench evaluation](vbench.md)
- [W&B and local metrics](logging.md)

## Additional Framework Backends & Algorithms

The shared `visual_rl` framework also includes multi-step baselines and additional adapters:
- [Algorithm provenance](algorithm-provenance.md)
- [SD3 DiffusionNFT](sd3-nft.md) · [SD3 Flow-GRPO / Fast / DPPO / Dance](sd3-grpo.md)
- [FLUX runner](flux-runner.md) · [HunyuanVideo runner](hunyuan-runner.md)

## Development

- [Development and tests](development.md)
- [Model adapter contract](model-contract.md)
- [Reward adapter contract](reward-contract.md)
- [Third-party notices](../THIRD_PARTY_NOTICES.md)
