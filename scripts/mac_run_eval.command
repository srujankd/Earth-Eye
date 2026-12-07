#!/bin/bash
# Run the 3-profile evaluation against live Gemini + Landsat data.
# Double-click this file in Finder, or run:  bash scripts/mac_run_eval.command
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
source .venv/bin/activate
mkdir -p data/outputs
python -m scripts.run_eval 2>&1 | tee data/outputs/eval_log.txt
echo "== EVAL FINISHED"
