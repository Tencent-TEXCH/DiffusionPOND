#!/usr/bin/env bash
# Optional Hopper extension for the existing, pinned Wan environment.
# Does not replace Torch, diffusers, or FlashAttention 2 (used by VideoReward).
set -euo pipefail
destination=${1:?Usage: bash scripts/install_wan_fa3.sh /absolute/path/to/pond-wan}
case "$destination" in /*) ;; *) echo "Environment path must be absolute" >&2; exit 2 ;; esac
python="$destination/bin/python"
[[ -x "$python" ]] || { echo "Missing environment Python: $python" >&2; exit 2; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo "FA3 installation requires Linux x86_64" >&2; exit 2;
}
for binary in git nvcc; do
  command -v "$binary" >/dev/null || { echo "Missing executable: $binary" >&2; exit 2; }
done
"$python" - <<'PY'
import importlib.metadata as metadata
import sys
assert sys.version_info[:2] == (3, 10), "The validated Wan environment uses Python 3.10"
for package, version in (
    ("torch", "2.6.0+cu124"), ("diffusers", "0.33.1"), ("flash-attn", "2.7.4.post1")
):
    actual = metadata.version(package)
    assert actual == version, f"{package}: expected {version}, found {actual}"
PY

commit=ce088ab9ce0fc0434dcd8afa0a791da9fcc3a820
source_dir="$destination/third_party/flash-attention-fa3-compile"
wheel_dir="$destination/wheels"
mkdir -p "$destination/third_party" "$wheel_dir"
if [[ ! -e "$source_dir" ]]; then
  git init -q "$source_dir"
  git -C "$source_dir" remote add origin https://github.com/Dao-AILab/flash-attention.git
  git -C "$source_dir" fetch --depth 1 origin "$commit"
  git -C "$source_dir" checkout -q --detach FETCH_HEAD
fi
[[ $(git -C "$source_dir" rev-parse HEAD) == "$commit" ]] || {
  echo "Existing FA3 checkout must be at $commit" >&2; exit 2;
}
git -C "$source_dir" diff --quiet HEAD || {
  echo "FA3 checkout has tracked edits; use a clean pinned checkout" >&2; exit 2;
}
git -C "$source_dir" submodule update --init --depth 1 csrc/cutlass

# CUDA >=12.3 and a compatible C++ compiler must already be available.
# Set CUDA_HOME, CC and CXX when the system defaults are unsuitable.
export MAX_JOBS=${MAX_JOBS:-8} NVCC_THREADS=${NVCC_THREADS:-2}
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE
export FLASH_ATTENTION_DISABLE_SM80=TRUE FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE FLASH_ATTENTION_DISABLE_APPENDKV=TRUE
export FLASH_ATTENTION_DISABLE_SPLIT=TRUE FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE
export FLASH_ATTENTION_DISABLE_PACKGQA=TRUE
cuda_includes=$("$python" - <<'PY'
import pathlib
import sysconfig
root = pathlib.Path(sysconfig.get_paths()["purelib"]) / "nvidia"
print(":".join(str(p) for p in sorted(root.glob("*/include")) if p.is_dir()))
PY
)
export CPATH="${cuda_includes}${CPATH:+:$CPATH}"
"$python" -m pip wheel "$source_dir/hopper" --no-deps --no-build-isolation -w "$wheel_dir"
"$python" -m pip install --no-deps "$wheel_dir/flash_attn_3-3.0.0-cp310-abi3-linux_x86_64.whl"
"$python" -c 'from flash_attn_interface import flash_attn_func; print("FA3 import OK")'
