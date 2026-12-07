#!/bin/bash
# Earth Eye one-time setup for macOS.
# Double-click this file in Finder, or run:  bash scripts/mac_setup.command
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p data/outputs
exec > >(tee data/outputs/setup_log.txt) 2>&1

echo "== Earth Eye setup  $(date)"
echo "   folder: $(pwd)"
if command -v uv >/dev/null 2>&1; then
  echo "== 1/5 Python 3.11 environment (uv)"
  [ -x .venv/bin/python ] || uv venv --python 3.11 .venv
  echo "== 2/5 Installing requirements"
  uv pip install --python .venv/bin/python -r requirements.txt
else
  PY=$(command -v python3.11 || command -v python3)
  echo "== 1/5 Python environment ($PY)"
  [ -x .venv/bin/python ] || "$PY" -m venv .venv
  echo "== 2/5 Installing requirements"
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
source .venv/bin/activate
python --version

echo "== 3/5 Offline tests"
python -m pytest -q

echo "== Waiting for GOOGLE_API_KEY in .env (needed from here on) ..."
until grep -qE '^GOOGLE_API_KEY=.{20,}' .env 2>/dev/null; do sleep 5; done
echo "   key found"

echo "== 4/5 Building the knowledge base (RAG)"
python -m backend.rag.ingest

echo "== 5/5 Downloading satellite scenes (summers 2015, 2025 and 2026)"
python -m scripts.prefetch_scenes --years 2015 2025 2026

echo "== SETUP COMPLETE  $(date)"
echo "   Start the app with scripts/mac_run_app.command"
