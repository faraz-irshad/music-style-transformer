#!/usr/bin/env bash
# scripts/doctor.sh — check Python version, Node, fluidsynth, GPU, config, adapters.
# Usage: bash scripts/doctor.sh [--quiet]
#   --quiet: suppress OK lines, only print missing/warnings; exit 1 if critical items missing.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_ROOT/.venv-inference"
QUIET=0
[[ "${1:-}" == "--quiet" ]] && QUIET=1

MISSING=0

ok()      { [[ $QUIET -eq 0 ]] && echo "  [ok]      $*"; }
warn()    { echo "  [warn]    $*"; }
missing() { echo "  [MISSING] $*"; MISSING=1; }

[[ $QUIET -eq 0 ]] && echo "=== Doctor: Style-Conditioned Piano Accompaniment ==="

# Python version
if [ -f "$VENV/bin/python" ]; then
    PY_VER=$("$VENV/bin/python" --version 2>&1)
    ok "Python venv: $PY_VER"
else
    missing "Python venv not found at $VENV — run 'make setup'"
fi

# Node
if command -v node &>/dev/null; then
    ok "Node: $(node --version)"
else
    warn "node not found — web UI will not start"
fi

# npm
if command -v npm &>/dev/null; then
    ok "npm: $(npm --version)"
else
    warn "npm not found — web UI will not start"
fi

# FluidSynth
if command -v fluidsynth &>/dev/null; then
    ok "fluidsynth: $(fluidsynth --version 2>&1 | head -1)"
else
    warn "fluidsynth not found — WAV rendering will fall back to numpy sine waves"
fi

# GPU
if [ -f "$VENV/bin/python" ]; then
    GPU=$("$VENV/bin/python" -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "none")
    if [[ "$GPU" == "none" ]]; then
        warn "GPU: not available — real generation requires a CUDA GPU (use Colab)"
    else
        ok "GPU: $GPU"
    fi
fi

# config.yaml
CONFIG="$REPO_ROOT/config.yaml"
if [ -f "$CONFIG" ]; then
    ok "config.yaml: $CONFIG"
else
    missing "config.yaml not found at $CONFIG"
fi

# Adapter paths
for STYLE in baroque romantic; do
    ADAPTER="$REPO_ROOT/artifacts/adapter_${STYLE}/final"
    if [ -d "$ADAPTER" ]; then
        ok "adapter_${STYLE}: $ADAPTER"
    else
        warn "adapter_${STYLE} not found at $ADAPTER — real generation for $STYLE unavailable"
    fi
done

# Demo data
DEMO_DIR="$REPO_ROOT/data/demo"
MANIFEST="$DEMO_DIR/manifest.json"
if [ -f "$MANIFEST" ]; then
    if [ -x "$VENV/bin/python" ]; then
        COUNT=$("$VENV/bin/python" -c '
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(sum(
    1 for styles in data.values() if isinstance(styles, dict)
    for entry in styles.values()
    if isinstance(entry, (str, dict))
))
' "$MANIFEST" 2>/dev/null || echo 0)
    else
        COUNT=0
    fi
    if [[ "$COUNT" =~ ^[0-9]+$ ]] && [ "$COUNT" -gt 0 ]; then
        ok "demo manifest: $COUNT example(s)"
    else
        warn "No demo examples yet — add genuine output with scripts/add_demo_example.py"
    fi
else
    warn "No demo examples yet — add genuine output with scripts/add_demo_example.py"
fi

[[ $QUIET -eq 0 ]] && echo ""
if [[ $MISSING -eq 1 ]]; then
    echo "Doctor found critical missing items. Run 'make setup' first."
    exit 1
fi
[[ $QUIET -eq 0 ]] && echo "Doctor check complete."
exit 0
