#!/bin/sh
# Shared runtime resolver for hook.sh and mcp-server.sh.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
PLUGIN_DIR="$(cd "$SCRIPT_DIR/.." && pwd -P)"
REPO_ROOT="$(cd "$PLUGIN_DIR/.." && pwd -P)"

CUSTOM_PY="${ONE_MEMORY_PYTHON:-${ANTIGRAVITY_MEMORY_PYTHON:-}}"
if [ -n "$CUSTOM_PY" ] && [ -x "$CUSTOM_PY" ]; then
  PY_BIN="$CUSTOM_PY"
elif [ -x "$PLUGIN_DIR/.venv/bin/python" ]; then
  PY_BIN="$PLUGIN_DIR/.venv/bin/python"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY_BIN="$REPO_ROOT/.venv/bin/python"
else
  PY_BIN="$(command -v python3 2>/dev/null || echo /usr/bin/python3)"
fi

if [ -d "$REPO_ROOT/src" ]; then
  export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
elif [ -d "$PLUGIN_DIR/src" ]; then
  export PYTHONPATH="$PLUGIN_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
fi
