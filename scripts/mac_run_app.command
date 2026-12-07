#!/bin/bash
# Start the Earth Eye web app on http://localhost:8501
# Double-click this file in Finder, or run:  bash scripts/mac_run_app.command
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
source .venv/bin/activate
echo "Earth Eye is running at http://localhost:8501"
echo "Close this window or press Ctrl+C to stop."
streamlit run frontend/app.py --server.headless true --browser.gatherUsageStats false
