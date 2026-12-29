#!/bin/bash
# Serve behavior_gui_web.py in the browser. Usage: GUIs/run_web_server.sh [port]
# To keep it running in the background, see "Running the web GUI" in ../README.md.
set -euo pipefail
PORT="${1:-5006}"
cd "$(dirname "$0")/.."
exec .venv/bin/panel serve GUIs/behavior_gui_web.py \
    --address 0.0.0.0 \
    --port "$PORT" \
    --allow-websocket-origin='*'
