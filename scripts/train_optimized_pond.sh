#!/usr/bin/env bash
# Eight-GPU AnyFlow Wan2.1-T2V POND with the POND_OPTIMIZE=1 optimization bundle.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 OUTPUT_DIR [visual_rl.train options, e.g. --resume latest]" >&2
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
cd "$repo_root"
exec "${POND_PYTHON:-python}" -m visual_rl.train \
  --config configs/pond/video/anyflow/mqta13_gray_bon8_rho05_8gpu.yaml \
  --nproc-per-node 8 --output-dir "$output_dir" "$@"
