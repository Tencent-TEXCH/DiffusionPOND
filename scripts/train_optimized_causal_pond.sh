#!/usr/bin/env bash
# Causal-rCM Wan2.1-T2V POND with the POND_OPTIMIZE=1 optimization bundle.
# Eight GPUs per node; pass --nnodes/--node-rank for multi-node training.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 OUTPUT_DIR [visual_rl.train options]" >&2
  exit 2
fi
output_dir=$1
shift
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n "${POND_RUNTIME_ENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "$POND_RUNTIME_ENV"
fi
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export POND_OPTIMIZE=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
cd "$repo_root"
exec "${POND_PYTHON:-python}" -m visual_rl.train \
  --config configs/pond/causal/rcm_scm_sfdmd_c3_step4_mqta13_optimized.yaml \
  --nproc-per-node 8 --output-dir "$output_dir" "$@"
