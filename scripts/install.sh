#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
PLUGIN_SRC="$REPO_ROOT/plugin"
PLUGINS_DIR="${ANTIGRAVITY_GEMINI_HOME:-$HOME/.gemini}/config/plugins"
TARGET_LINK="$PLUGINS_DIR/antigravity-memory"

NO_VECTORS=0
for arg in "$@"; do
  case "$arg" in
    --no-vectors) NO_VECTORS=1 ;;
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
fi

if [ -L "$TARGET_LINK" ] || [ -e "$TARGET_LINK" ]; then
  rm -rf "$TARGET_LINK"
fi
ln -s "$PLUGIN_SRC" "$TARGET_LINK"

echo "Installed plugin link: $TARGET_LINK -> $PLUGIN_SRC"

if command -v agy >/dev/null 2>&1; then
  agy plugin validate "$TARGET_LINK" || true
fi

echo ""
echo "Next steps:"
echo "  1. (Optional) Backfill past Antigravity sessions:"
echo "       $REPO_ROOT/.venv/bin/python -m antigravity_memory.cli import"
echo "  2. Restart Antigravity IDE (or reload plugins/MCP) so the new plugin loads."
