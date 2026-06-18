#!/usr/bin/env bash
# DDR AI — launch the Streamlit demo (Linux / macOS / server)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH=src
: "${DDR_OLLAMA_MODEL:=gemma3:4b}"   # auto-detected anyway; DDR_LLM=off for extractive-only

PY=".venv/bin/python"
[ -x "$PY" ] || PY=".venv/Scripts/python.exe"   # windows-style venv layout

echo "Starting DDR AI on http://0.0.0.0:8501"
exec "$PY" -m streamlit run src/ddr/app/streamlit_app.py \
    --server.port 8501 --server.address 0.0.0.0 --server.headless true
