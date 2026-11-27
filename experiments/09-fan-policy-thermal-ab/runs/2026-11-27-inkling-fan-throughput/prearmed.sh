#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -s restored.json
python3 - <<'PY'
import json
blocks=json.load(open("blocks.json"))
assert [b["arm"] for b in blocks if b["phase"]=="measured"]==["automatic","policy","policy","automatic"]
assert json.load(open("restored.json"))["ready_backends"]==2
PY
bench=$(find "$HOME/.t3/userdata/providers/antigravity" -path '*/19f0a012-9c38-4e78-bf93-0f36069acbec/scratch/bench/benchmark.py' -print -quit)
PYTHONPATH="$(dirname "$bench"):$HOME/.local/share/inkling-mlx/bin" "$HOME/.local/share/inkling-mlx/venv/bin/python" -u run.py --prearmed
