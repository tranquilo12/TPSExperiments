#!/bin/bash
set -euo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
tps_root="$(cd "$script_dir/../../.." && pwd)"
bench_dir="$tps_root/bench/serving-bench"
run_dir="${1:-$script_dir/../runs/$(date +%Y-%m-%d-%H%M%S)-fan-throughput}"
mkdir -p "$run_dir"
run_dir="$(cd "$run_dir" && pwd)"
original="$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"
domain="gui/$(id -u)"
service="$domain/local.inkling-mlx.router"
py="$HOME/.local/share/inkling-mlx/venv/bin/python"
test -f "$bench_dir/benchmark.py"
test ! -e "$run_dir/blocks.json"
"$py" - "$original" "$run_dir" "$script_dir/router_for_test.py" <<'PY'
import plistlib,sys,pathlib,json,urllib.request
p=pathlib.Path(sys.argv[2])
h=json.load(urllib.request.urlopen("http://127.0.0.1:18128/health",timeout=3))
assert h["ready_backends"]==2 and all(b['in_flight']==b['reported_active']==0 for b in h['backends']),h
with open(sys.argv[1],"rb") as f: job=plistlib.load(f)
job['ProgramArguments'][-1]=sys.argv[3]
job.setdefault('EnvironmentVariables', {})['FAN_BENCH_SIGNAL_DIR'] = str(p)
with (p/'router.test.plist').open('wb') as f: plistlib.dump(job,f)
PY
restore() {
  rm -f "$run_dir/automatic.signal"
  launchctl bootout "$service" 2>/dev/null || true
  for i in {1..40}; do launchctl print "$service" >/dev/null 2>&1 || break; sleep 0.25; done
  launchctl bootstrap "$domain" "$original"
  for i in {1..40}; do curl -fsS --max-time 1 http://127.0.0.1:18128/health > "$run_dir/restored.json" 2>/dev/null && break; sleep 0.5; done
}
trap restore EXIT
trap 'exit 130' INT TERM
launchctl bootout "$service"
for i in {1..40}; do launchctl print "$service" >/dev/null 2>&1 || break; sleep 0.25; done
touch "$run_dir/automatic.signal"
launchctl bootstrap "$domain" "$run_dir/router.test.plist"
for i in {1..40}; do curl -fsS --max-time 1 http://127.0.0.1:18128/health > /dev/null 2>&1 && break; sleep 0.5; done
PYTHONPATH="$bench_dir:$HOME/.local/share/inkling-mlx/bin" "$py" -u "$script_dir/run.py" --out-dir "$run_dir"
