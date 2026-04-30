#!/usr/bin/env bash
# One-command runner: sets up venv, installs deps, executes full pipeline.
# Usage:
#   ./run_pipeline.sh                   # full run with Prophet + LightGBM
#   ./run_pipeline.sh --skip-prophet    # LightGBM only (faster)
#   ./run_pipeline.sh --max-skus 5      # quick smoke-test on 5 SKUs
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV="$SCRIPT_DIR/.venv"

if [ ! -d "$VENV" ]; then
    echo "[setup] Creating virtual environment..."
    python3 -m venv "$VENV"
fi

echo "[setup] Activating virtual environment..."
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "[setup] Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "[pipeline] Starting..."
python pipeline.py "$@"

echo ""
echo "Done. Outputs:"
ls -lh "$SCRIPT_DIR/outputs/"
