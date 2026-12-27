#!/usr/bin/env bash
# Start TuniEstate locally (macOS / Linux / Git Bash)
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
if [ -f .venv/Scripts/activate ]; then source .venv/Scripts/activate; else source .venv/bin/activate; fi
pip install -q -r requirements.txt
echo "→ App:  http://localhost:8000"
echo "→ Docs: http://localhost:8000/docs"
uvicorn app.backend.api.main:app --reload --port 8000
