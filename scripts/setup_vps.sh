#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "[1/4] Checking Python 3.10+..."
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'

echo "[2/4] Creating virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
fi

echo "[3/4] Installing dependencies..."
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "[4/4] Initializing .env..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    GENERATED_KEY="$("$PYTHON_BIN" -c 'import secrets; print(secrets.token_hex(32))')"
    sed -i.bak "s|SEARCH_API_KEY=.*|SEARCH_API_KEY=${GENERATED_KEY}|" .env && rm -f .env.bak
    echo "Created .env with a generated SEARCH_API_KEY."
    echo "SEARCH_API_KEY=${GENERATED_KEY}"
else
    echo ".env already exists; keeping existing configuration."
fi

echo "Setup complete. Run manually with: .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8090"
