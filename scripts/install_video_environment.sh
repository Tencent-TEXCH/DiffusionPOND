#!/usr/bin/env bash
# Install a pinned video RL environment with uv into a NEW virtual environment.
set -euo pipefail
profile=${1:?Usage: bash scripts/install_video_environment.sh hunyuan|wan /absolute/path/to/pond-wan}
destination=${2:?Supply an absolute path for a new environment}
case "$profile" in hunyuan|wan) ;; *) echo "Unknown profile: $profile" >&2; exit 2 ;; esac
case "$destination" in /*) ;; *) echo "Environment path must be absolute" >&2; exit 2 ;; esac
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo "Native video installation requires Linux x86_64" >&2
  exit 2
fi
if [[ -e "$destination" || -L "$destination" ]]; then
  echo "Refusing to modify existing environment: $destination" >&2
  exit 2
fi
for binary in uv git timeout nvcc ffmpeg ffprobe; do
  command -v "$binary" >/dev/null || { echo "Required executable missing: $binary" >&2; exit 2; }
done
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MAX_JOBS=${MAX_JOBS:-4}
echo "Syncing Python 3.10 video environment ($profile) with uv into: $destination"
(
  cd "$repo"
  UV_PROJECT_ENVIRONMENT="$destination" timeout -k 10s 7200s \
    uv sync --locked --no-dev --python 3.10 --extra "$profile"
)
python="$destination/bin/python"
echo "Building FlashAttention 2.7.4.post1 (up to 60 minutes, MAX_JOBS=$MAX_JOBS)"
timeout -k 10s 3600s uv pip install --python "$python" --no-deps --no-build-isolation \
  flash-attn==2.7.4.post1
native="$destination/third_party/DanceGRPO"
mkdir -p "$destination/third_party"
git init -q "$native"
git -C "$native" remote add origin https://github.com/XueZeyue/DanceGRPO.git
timeout -k 5s 600s git -C "$native" fetch --depth 1 origin 15cc71d53cc2e6e18a68ee607d5fb6ba9a99e344
git -C "$native" checkout -q --detach FETCH_HEAD
"$python" -m visual_rl.check_environment --profile "$profile" --native-root "$native"
printf '\nEnvironment ready for GPU/asset validation.\nPython: %s\nDANCEGRPO_ROOT=%s\n' "$python" "$native"
