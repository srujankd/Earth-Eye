#!/bin/bash
# List the Gemini models available to the API key in .env
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
source .venv/bin/activate
mkdir -p data/outputs
python -m scripts.check_models 2>&1 | tee data/outputs/models_log.txt
echo "== CHECK FINISHED"
