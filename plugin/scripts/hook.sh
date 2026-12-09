#!/bin/sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
# shellcheck source=_resolve_env.sh
. "$SCRIPT_DIR/_resolve_env.sh"

EVENT="${1:-}"
HARNESS="${2:-auto}"
exec "$PY_BIN" -m one_memory.cli hook "$EVENT" --harness "$HARNESS"
