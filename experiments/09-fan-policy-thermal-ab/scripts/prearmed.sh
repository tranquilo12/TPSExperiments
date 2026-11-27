#!/bin/bash
set -euo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
tps_root="$(cd "$script_dir/../../.." && pwd)"
bench_dir="$tps_root/bench/serving-bench"
run_dir="${1:?Usage: prearmed.sh <existing-run-dir>}"
run_dir="$(cd "$run_dir" && pwd)"
test -s "$run_dir/restored.json"
python3 - "$run_dir" <<'PY'
import json, pathlib, sys
rd = pathlib.Path(sys.argv[1])
blocks=json.load(open(rd / "blocks.json"))
assert [b["arm"] for b in blocks if b["phase"]=="measured"]==["automatic","policy","policy","automatic"]
assert json.load(open(rd / "restored.json"))["ready_backends"]==2
PY
PYTHONPATH="$bench_dir:$HOME/.local/share/inkling-mlx/bin" "$HOME/.local/share/inkling-mlx/venv/bin/python" -u "$script_dir/run.py" --prearmed --out-dir "$run_dir"
