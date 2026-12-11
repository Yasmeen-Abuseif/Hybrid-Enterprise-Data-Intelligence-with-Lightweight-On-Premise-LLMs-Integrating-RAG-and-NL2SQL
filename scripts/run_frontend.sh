#!/usr/bin/env bash
# Start the Streamlit frontend (expects the backend on $BACKEND_URL).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export BACKEND_URL="${BACKEND_URL:-http://localhost:8000}"
streamlit run frontend/app.py
