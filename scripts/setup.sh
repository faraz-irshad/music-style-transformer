#!/usr/bin/env bash
# scripts/setup.sh — create venv, install Python and web dependencies, check tools.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_ROOT/.venv-inference"

echo "=== Setup: Style-Conditioned Piano Accompaniment ==="

# Python venv
if [ ! -f "$VENV/bin/python" ]; then
    echo "Creating Python virtual environment at $VENV ..."
    python3 -m venv "$VENV"
fi

echo "Installing Python package (editable) ..."
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -e "$REPO_ROOT[dev]"

# Web dependencies
if [ -d "$REPO_ROOT/web" ]; then
    echo "Installing web dependencies ..."
    cd "$REPO_ROOT/web" && npm install --silent
fi

# System tool checks (non-fatal)
echo ""
echo "=== System tool check ==="
for tool in fluidsynth node npm; do
    if command -v "$tool" &>/dev/null; then
        echo "  [ok] $tool: $(command -v $tool)"
    else
        echo "  [missing] $tool — see docs/RUNNING.md for installation instructions"
    fi
done

echo ""
echo "Setup complete. Run 'make doctor' to verify the full environment."
