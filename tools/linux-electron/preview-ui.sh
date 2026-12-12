#!/usr/bin/env bash
# Launch the FlowHMR Linux Electron shell with the real Web UI.
# Two modes:
#   ./preview-ui.sh          -> UI preview (no torch/models needed; interface only)
#   ./preview-ui.sh real     -> real Python backend (requires deps + models)
set -u
cd "$(dirname "$0")"

if [ "${1:-}" = "real" ]; then
  echo "Starting with REAL Python backend (app.py)..."
  exec npm start
fi

echo "Starting UI preview (interface only; no inference)."
echo "Tip: run with 'real' once dependencies/models are installed."

# WorkBuddy injects ELECTRON_RUN_AS_NODE; clear it so Electron launches as a GUI.
unset ELECTRON_RUN_AS_NODE
unset NODE_OPTIONS

node scripts/ui-server.js 18090 >/dev/null 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null' EXIT
sleep 1
SHELL_TEST_URL=http://127.0.0.1:18090 ./node_modules/.bin/electron . --no-sandbox
