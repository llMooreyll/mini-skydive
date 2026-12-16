#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONWARNINGS=ignore
export TRANSFORMERS_VERBOSITY=error
export PYTHONPATH=.

if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

exec "$PYTHON" -m src.live_demo "$@"
