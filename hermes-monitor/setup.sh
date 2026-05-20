#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "[hermes-monitor] Creating virtual environment..."
python3 -m venv venv

echo "[hermes-monitor] Installing dependencies..."
source venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "[hermes-monitor] Setup complete. Run: source venv/bin/activate && uvicorn monitor:app --host 0.0.0.0 --port 8101"
