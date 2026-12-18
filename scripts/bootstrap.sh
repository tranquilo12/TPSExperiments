#!/usr/bin/env bash
# Bootstrap the nested tranquilo12/mlx-dspark runtime checkout inside TPSExperiments.
# Usage:
#   ./scripts/bootstrap.sh            # Clone mlx-dspark/ if missing (does not modify existing checkout)
#   ./scripts/bootstrap.sh --install  # Also run mlx-dspark/scripts/quickstart.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT_DIR/mlx-dspark"
REPO_URL="${MLX_DSPARK_REPO_URL:-https://github.com/tranquilo12/mlx-dspark.git}"
RUN_INSTALL=0

for arg in "$@"; do
  case "$arg" in
    --install) RUN_INSTALL=1 ;;
    -h|--help)
      echo "Usage: ./scripts/bootstrap.sh [--install]"
      exit 0
      ;;
    *) echo "Unknown flag: $arg" >&2; exit 1 ;;
  esac
done

if [[ -d "$RUNTIME_DIR/.git" ]]; then
  echo "Nested runtime already present at $RUNTIME_DIR ($(git -C "$RUNTIME_DIR" rev-parse --short HEAD))."
else
  echo "Cloning $REPO_URL → $RUNTIME_DIR..."
  git clone "$REPO_URL" "$RUNTIME_DIR"
fi

if [[ "$RUN_INSTALL" -eq 1 ]]; then
  exec "$RUNTIME_DIR/scripts/quickstart.sh"
else
  echo ""
  echo "Next step: ./mlx-dspark/scripts/quickstart.sh   (installs server, router, MLXMonitor.app & runs live check)"
fi
