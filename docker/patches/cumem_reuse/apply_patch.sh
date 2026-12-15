#!/usr/bin/env bash
set -euo pipefail
python_bin=${1:?Pass the target runtime Python executable}
patch_dir=$(cd "$(dirname "$0")" && pwd)
site_dir=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
target="$site_dir/vllm/device_allocator/cumem.py"
current=$(sha256sum "$target" | cut -d' ' -f1)
if [[ "$current" == "f6bcef551118d6367be6688a55f81f2b73272623993a370d72fb21384f122168" ]]; then
    exit 0
fi
[[ "$current" == "97bfcc8d344d2b99b421ab61ddb2bc34c4a05a6a196e86e9765106eaa13094d4" ]] || { echo "Unexpected CuMem source; refusing to overwrite: $target" >&2; exit 1; }
patch --batch --forward --fuzz=0 -d "$site_dir" -p1 < "$patch_dir/cumem_reuse.patch"
[[ $(sha256sum "$target" | cut -d' ' -f1) == "f6bcef551118d6367be6688a55f81f2b73272623993a370d72fb21384f122168" ]]
