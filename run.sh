#!/usr/bin/env bash
# One-command local setup, verification, and server launcher for macOS / Linux.
# Usage:
#   ./run.sh
#   ./run.sh --port 8080 --reload
#   ./run.sh --rebuild
#   ./run.sh --skip-tests
#   ./run.sh --no-server

set -euo pipefail
cd "$(dirname "$0")"

PORT=8000
BIND_HOST="127.0.0.1"
REBUILD=0
REFRESH_FIGURES=0
SKIP_TESTS=0
NO_SERVER=0
RELOAD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --host) BIND_HOST="$2"; shift 2 ;;
    --rebuild) REBUILD=1; shift ;;
    --refresh-figures) REFRESH_FIGURES=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --no-server) NO_SERVER=1; shift ;;
    --reload) RELOAD=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo ""
echo "==> 1/6 Checking Python virtual environment (.venv)"
if [[ ! -x ".venv/bin/python" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
  if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: Python 3.12+ not found on PATH." >&2
    exit 1
  fi
  "$PYTHON_BIN" -m venv .venv
fi

VENV_PY=".venv/bin/python"
VENV_PYTEST=".venv/bin/pytest"
VENV_UVICORN=".venv/bin/uvicorn"

echo ""
echo "==> 2/6 Installing dependencies from requirements.txt"
if "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  "$VENV_PY" -m pip install --disable-pip-version-check -q -r requirements.txt
elif command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV_PY" -q -r requirements.txt
else
  "$VENV_PY" -m ensurepip --upgrade
  "$VENV_PY" -m pip install --disable-pip-version-check -q -r requirements.txt
fi

echo ""
echo "==> 3/6 Checking environment configuration (.env)"
if [[ ! -f ".env" ]]; then
  if [[ -f ".env.example" ]]; then
    cp .env.example .env
    echo "Warning: Created .env from .env.example. Add your GEMINI_API_KEY before calling POST /ask."
  fi
else
  KEY_OK="$("$VENV_PY" -c "from app.config import get_settings; k = get_settings().gemini_api_key.strip(); print('yes' if (k and 'your_gemini_api_key' not in k) else 'no')")"
  if [[ "$KEY_OK" == "yes" ]]; then
    echo "GEMINI_API_KEY is configured."
  else
    echo "Warning: GEMINI_API_KEY looks unset or placeholder in .env."
  fi
fi

echo ""
echo "==> 4/6 Checking PDF index artifacts"
if [[ "$REFRESH_FIGURES" -eq 1 ]]; then
  "$VENV_PY" -m app.ingestion.build_index --refresh-figures
elif [[ "$REBUILD" -eq 1 || ! -f "data/processed/chunks.json" || ! -f "data/index/chunks.faiss" ]]; then
  "$VENV_PY" -m app.ingestion.build_index
else
  echo "Pre-built index found. Pass --rebuild to regenerate."
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo ""
  echo "==> 5/6 Running automated tests (pytest) and offline Recall@4 check"
  "$VENV_PYTEST" -v
  "$VENV_PY" -m scripts.evaluate --mode retrieval --top-k 4
else
  echo ""
  echo "==> 5/6 Skipping tests (--skip-tests set)"
fi

if [[ "$NO_SERVER" -eq 1 ]]; then
  echo ""
  echo "All setup and verification steps completed (--no-server set)."
  exit 0
fi

echo ""
echo "==> 6/6 Starting FastAPI server on http://${BIND_HOST}:${PORT}"
echo "  Web UI      : http://${BIND_HOST}:${PORT}/"
echo "  POST /ask   : http://${BIND_HOST}:${PORT}/ask"
echo "  Health      : http://${BIND_HOST}:${PORT}/health"
echo "  OpenAPI Docs: http://${BIND_HOST}:${PORT}/docs"
echo ""

if [[ "$RELOAD" -eq 1 ]]; then
  exec "$VENV_UVICORN" app.main:app --host "$BIND_HOST" --port "$PORT" --reload
else
  exec "$VENV_UVICORN" app.main:app --host "$BIND_HOST" --port "$PORT"
fi
