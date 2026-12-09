#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
PLUGIN_SRC="$REPO_ROOT/plugin"
PLUGINS_DIR="${ONE_MEMORY_GEMINI_HOME:-${ANTIGRAVITY_GEMINI_HOME:-$HOME/.gemini}}/config/plugins"
TARGET_LINK="$PLUGINS_DIR/one-memory"

NO_VECTORS=0
HARNESS_ARGS=""
for arg in "$@"; do
  case "$arg" in
    --no-vectors) NO_VECTORS=1 ;;
    --harness=*) HARNESS_ARGS="$HARNESS_ARGS --harness ${arg#--harness=}" ;;
    --all) HARNESS_ARGS="$HARNESS_ARGS --harness all" ;;
    --claude) HARNESS_ARGS="$HARNESS_ARGS --harness claude" ;;
    --codex) HARNESS_ARGS="$HARNESS_ARGS --harness codex" ;;
    --antigravity) HARNESS_ARGS="$HARNESS_ARGS --harness antigravity" ;;
  esac
done

chmod +x "$PLUGIN_SRC/scripts/_resolve_env.sh" \
         "$PLUGIN_SRC/scripts/hook.sh" \
         "$PLUGIN_SRC/scripts/mcp-server.sh"

mkdir -p "$PLUGINS_DIR"

EXTRAS="vector,dev"
if [ "$NO_VECTORS" -eq 1 ]; then
  EXTRAS="dev"
fi

if [ ! -d "$REPO_ROOT/.venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating Python 3.12 virtualenv with uv ($EXTRAS)..."
    uv venv --python 3.12 "$REPO_ROOT/.venv"
    uv pip install --python "$REPO_ROOT/.venv/bin/python" -e "$REPO_ROOT[$EXTRAS]" || {
      echo "Vector packages failed to install; falling back to FTS5-only mode..."
      uv pip install --python "$REPO_ROOT/.venv/bin/python" -e "$REPO_ROOT[dev]"
    }
  elif command -v python3 >/dev/null 2>&1; then
    echo "Creating virtualenv with python3 ($EXTRAS)..."
    python3 -m venv "$REPO_ROOT/.venv"
    "$REPO_ROOT/.venv/bin/python" -m pip install --upgrade pip
    "$REPO_ROOT/.venv/bin/pip" install -e "$REPO_ROOT[$EXTRAS]" || {
      echo "Vector packages failed to install; falling back to FTS5-only mode..."
      "$REPO_ROOT/.venv/bin/pip" install -e "$REPO_ROOT[dev]"
    }
  else
    echo "Warning: Neither uv nor python3 found; plugin hooks will fall back to system python3 (FTS5-only)."
  fi
elif ! "$REPO_ROOT/.venv/bin/python" -c "import one_memory" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$REPO_ROOT/.venv/bin/python" -e "$REPO_ROOT[$EXTRAS]" || \
      uv pip install --python "$REPO_ROOT/.venv/bin/python" -e "$REPO_ROOT[dev]"
  else
    "$REPO_ROOT/.venv/bin/pip" install -e "$REPO_ROOT[$EXTRAS]" || \
      "$REPO_ROOT/.venv/bin/pip" install -e "$REPO_ROOT[dev]"
  fi
fi

PY_RUN="$REPO_ROOT/.venv/bin/python"
if [ ! -x "$PY_RUN" ]; then
  PY_RUN="$(command -v python3 || echo /usr/bin/python3)"
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# shellcheck disable=SC2086
"$PY_RUN" -m one_memory.cli install --repo-root "$REPO_ROOT" ${HARNESS_ARGS:-}

if command -v agy >/dev/null 2>&1 && [ -e "$TARGET_LINK" ]; then
  agy plugin validate "$TARGET_LINK" || true
fi

echo ""
echo "Next steps:"
echo "  1. (Optional) Backfill past sessions across Antigravity, Claude Code, and Codex:"
echo "       $REPO_ROOT/.venv/bin/python -m one_memory.cli import"
echo "  2. Restart Antigravity / Claude Code / ChatGPT Codex once so the updated hooks & MCP server load."
