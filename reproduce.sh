#!/usr/bin/env bash
# Run from any working directory. Relative output paths belong to the caller.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -gt 0 && "$1" != -* ]]; then
    set -- --mode "$@"
fi
exec python3 -B -m scripts.reproduce "$@"
