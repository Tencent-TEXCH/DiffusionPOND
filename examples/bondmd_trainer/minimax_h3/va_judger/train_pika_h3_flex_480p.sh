#!/usr/bin/env bash
# All model, data, service and experiment settings come from Hydra configuration.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec python3 "$repo_root/examples/bondmd_trainer/minimax_h3/run_minimax_h3.py" "$@"
