#!/usr/bin/env bash
set -euo pipefail

TOOLS_DIR="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/scripts/tools"
PY="/Users/anthosintelligence/engram/.venv/bin/python3"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

if [[ "${1:-}" == "--serve" || "${1:-}" == "serve" ]]; then
  shift
  exec "$PY" "$TOOLS_DIR/anthos_server.py" "$@"
fi

# If user passed a plain question like: anthos "who was Fred Hampton?"
if [[ $# -eq 1 && "${1:0:1}" != "-" ]]; then
  exec "$PY" "$TOOLS_DIR/anthos_v2_agent.py" --once "$1"
fi

# If user passed: anthos --verify "question..."
if [[ $# -eq 2 && "$1" == "--verify" && "${2:0:1}" != "-" ]]; then
  exec "$PY" "$TOOLS_DIR/anthos_v2_agent.py" --verify --once "$2"
fi

exec "$PY" "$TOOLS_DIR/anthos_v2_agent.py" "$@"
