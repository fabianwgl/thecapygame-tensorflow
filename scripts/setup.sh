#!/usr/bin/env bash
set -euo pipefail

echo "==> Capybara Fruit Run • setup (macOS/Linux)"

# Choose a Python executable
if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "Error: Python not found. Install Python 3 and retry." >&2
  exit 1
fi

# Create venv if missing
if [ ! -d .venv ]; then
  echo "==> Creating virtual environment: .venv"
  "$PY" -m venv .venv
else
  echo "==> Using existing virtual environment: .venv"
fi

VENV_PY=".venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "Error: .venv looks broken (missing python). Try removing .venv and rerun." >&2
  exit 1
fi

echo "==> Upgrading pip"
"$VENV_PY" -m pip install --upgrade pip

echo "==> Installing dependencies"
"$VENV_PY" -m pip install -r requirements.txt

if [[ "${1:-}" == "--run" ]]; then
  echo "==> Launching game"
  exec "$VENV_PY" main.py
fi

cat <<EOF

Setup complete.

Activate the venv and run:
  source .venv/bin/activate
  python main.py

Or run directly without activating:
  .venv/bin/python main.py

Use: scripts/setup.sh --run  to install and start immediately.
EOF

