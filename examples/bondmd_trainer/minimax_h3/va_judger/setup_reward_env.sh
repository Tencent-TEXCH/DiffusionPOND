#!/usr/bin/env bash
# Independent reward runtime: never overlay or upgrade the training/service venv.
set -euo pipefail
reward_env=${1:?Usage: setup_reward_env.sh /path/to/new/reward-venv}
python3.12 -m venv "$reward_env"
"$reward_env/bin/python" -m pip install \
  vllm==0.33.0 torch==2.14.0 transformers==5.19.0 ms-swift==4.6.0 \
  qwen-omni-utils==0.0.9 audioread==3.1.0 decord==0.6.0 librosa==0.11.0
"$reward_env/bin/python" -m pip check
PYTHONDONTWRITEBYTECODE=1 "$reward_env/bin/python" "$(dirname "$0")/patch_reward_vllm033.py"
