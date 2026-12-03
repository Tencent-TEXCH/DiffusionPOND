# Native Wan2.1 1.3B multi-step RL

Launch `nft.yaml` or `fast.yaml`; `common.yaml` is the shared configuration,
not an independent experiment. Both require the existing environment:

```sh
# Source your Wan2.1 environment variables (see docs/video-installation.md).
visual-rl --config configs/baselines/video/wan_t2v/multistep/nft.yaml --nproc-per-node 8
visual-rl --config configs/baselines/video/wan_t2v/multistep/fast.yaml --nproc-per-node 8
```

| Setting | NFT | Fast |
| --- | --- | --- |
| Training rollout | 16-step Euler ODE | 16 steps; SDE at 2 selected positions, ODE elsewhere |
| Training positions | 9 per sample from 0–15 | 2 per rollout from 0–5 |
| Updates per rollout | 1 | 2 |
| Training guidance | disabled | disabled |
| Evaluation | 30-step Euler ODE, CFG 6, explicit default Wan negative prompt | same |
| Train/eval shift | 5 | 5 |

Shared: native Wan1.3B transformer (not rCM); LoRA64/64; DanceGRPO50k;
8 global prompts x 8 candidates; 81 frames at 480x832; MQ:TA=1:3 with grayscale
MQ and VideoReward internal calibration; reward source FPS 8, target FPS 2;
1000 optimizer updates; eval16 and checkpoint every100 updates; initial eval0.
LR1e-4, betas(.9,.99), weight decay0, no warmup. FA3, compile, attention
checkpointing and VAE CUDA Graph remain enabled. Full-model 8-GPU execution
has not yet been validated for this new multi-step profile.

The transformer was converted using the existing `convert_wan` utility,
with the compatible 1.3B transformer architecture JSON. The output directory
contains `conversion-receipt.json`, source checksum, file hashes, and a record
that values and dtype were unchanged. The shared base model path supplies
only UMT5/tokenizer/VAE; its transformer and scheduler are unused.

POND remains in `../pond/`, using the rCM distilled checkpoint. Its four
RF times derive from sigma_max1600 and angles[1.3,1.0,0.6]; each intermediate
clean prediction is re-noised with fresh Gaussian noise. It is not Euler ODE.

## 32-GPU configurations

Use `nft_32gpu.yaml` or `fast_32gpu.yaml` with 32 total ranks (for example, four nodes with eight GPUs each). Each extends its 8-GPU experiment and changes only the name, output directory and global prompts per rollout from 8 to 32. Each rank still handles one prompt and eight candidates; sampling and training microbatch remain 1. All model, reward, optimizer, algorithm, evaluation and checkpoint settings are inherited unchanged. GPU topology must be provided by the launcher; the YAML filename does not allocate GPUs.
