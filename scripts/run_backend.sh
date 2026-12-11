#!/usr/bin/env bash
# Start the FastAPI backend from the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
uvicorn backend.main:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}" --reload
