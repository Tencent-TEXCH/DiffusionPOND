#!/usr/bin/env bash
# Activate the independent reward environment before using this convenience wrapper.
set -euo pipefail
script_dir=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 -u "$script_dir/run_backend.py" "$@"
