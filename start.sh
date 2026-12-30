#!/usr/bin/env bash
# One-command start (Linux / macOS): creates a virtual environment, installs the backend and serves the
# app (API + prebuilt frontend) on http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")/backend"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "Creating virtual environment in backend/.venv ..."
  "$PY" -m venv .venv
  ./.venv/bin/python -m pip install --upgrade pip
  ./.venv/bin/python -m pip install -r requirements.txt
fi
echo "Starting on http://localhost:${PORT:-8000}"
exec ./.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "${PORT:-8000}"
