# Wan T2V Throughput Optimizations

The Wan2.1-T2V LoRA recipes enable Hopper FlashAttention-3 (FA3), regional
`torch.compile`, attention selective activation checkpointing, and FP32 VAE
CUDA Graph decoding by default. POND additionally overlaps candidate reward
scoring with sampling (`async_reward: true`) and retains gathered generator
weights between forwards (`fsdp_reshard_after_forward: false`).

## Environment

First create the pinned Wan environment using [video installation](video-installation.md).
The optional FA3 installer adds the official Hopper extension without replacing
PyTorch 2.6.0+cu124, Diffusers 0.33.1, or FlashAttention-2 (used by VideoReward):

```sh
# CUDA >=12.3 and a compatible C++ compiler are required; set CUDA_HOME/CC/CXX as needed.
bash scripts/install_wan_fa3.sh "$HOME/envs/pond-wan"
```

This builds FA3 3.0.0 from `Dao-AILab/flash-attention` (`ce088ab9ce0fc0434dcd8afa0a791da9fcc3a820`)
and its pinned CUTLASS submodule with SM90 FP16/BF16 attention enabled.

## Configuration

| `model.options` key | Purpose |
| --- | --- |
| `attention_backend: fa3` | Hopper FA3 for self and cross attention (generator and score). |
| `compile: true` | Compile checkpointed transformer blocks before FSDP hooks are installed. |
| `activation_checkpoint_policy: attention` | Retain attention outputs; recompute other activations in backward. |
| `vae_cuda_graph: true` | Replay the native FP32 VAE decoder CUDA graph. |
| `async_reward: true` | POND only: overlap candidate reward scoring with rollout sampling. |
| `fsdp_reshard_after_forward: false` | POND only: retain gathered generator weights between forwards. |

`block` recomputes whole transformer blocks. Selective policies require FSDP and
gradient checkpointing; compiled FSDP Wan requires FA3. To run an eager cuDNN
baseline, override `compile: false`, `attention_backend: cudnn`, and
`activation_checkpoint_policy: block` together.

## Compilation & Numerical Notes

- Blocks are wrapped in the order **checkpoint → compile → FSDP**, retaining
  FP32 parameter masters/VAE, BF16 autocast, and FP64 complex RoPE.
- The shared compile entrypoint sets `TRITON_DEFAULT_FP_FUSION=0` so inference
  and AOTAutograd graphs round multiply-add consistently during policy replay.
- FA3 and cuDNN attention are numerically close, not bitwise identical; use the
  same backend when comparing runs.
