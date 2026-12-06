#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-8501}"
exec streamlit run app.py \
    --server.address=0.0.0.0 \
    --server.port="${PORT}" \
    --server.headless=true
