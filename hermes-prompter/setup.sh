#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "[hermes-prompter] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo "[hermes-prompter] Setup complete."
