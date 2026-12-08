#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-demo}"   # demo | real
URL="http://127.0.0.1:8000"
VENV=".venv-inference"

if [ ! -x "$VENV/bin/uvicorn" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -e .
fi

[ -d web/node_modules ] || (cd web && npm install)

if [ ! -f web/dist/index.html ] || \
   [ -n "$(find web/src web/index.html web/package.json -newer web/dist/index.html -print -quit)" ]; then
  echo "Building web UI..."
  (cd web && npm run build)
fi

(
  for _ in $(seq 120); do
    if curl -sf "$URL/api/health" >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 || open "$URL" >/dev/null 2>&1 || echo "Open $URL"
      break
    fi
    sleep 0.5
  done
) &

echo "Starting in $MODE mode at $URL (Ctrl+C to stop)"
ACCOMPANIMENT_MODE="$MODE" exec "$VENV/bin/uvicorn" \
  accompaniment.api:app --host 127.0.0.1 --port 8000
