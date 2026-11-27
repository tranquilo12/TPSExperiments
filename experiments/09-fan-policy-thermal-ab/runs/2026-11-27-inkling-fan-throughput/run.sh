#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
run_dir="$PWD"
original="$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"
domain="gui/$(id -u)"
service="$domain/local.inkling-mlx.router"
py="$HOME/.local/share/inkling-mlx/venv/bin/python"
bench=$(find "$HOME/.t3/userdata/providers/antigravity" -path '*/19f0a012-9c38-4e78-bf93-0f36069acbec/scratch/bench/benchmark.py' -print -quit)
test -f "$bench"
test ! -e blocks.json
"$py" - "$original" "$run_dir" <<'PY'
import plistlib,sys,pathlib,json,urllib.request
p=pathlib.Path(sys.argv[2])
h=json.load(urllib.request.urlopen("http://127.0.0.1:18128/health",timeout=3))
assert h["ready_backends"]==2 and all(b['in_flight']==b['reported_active']==0 for b in h['backends']),h
with open(sys.argv[1],"rb") as f: job=plistlib.load(f)
job['ProgramArguments'][-1]=str(p/'router_for_test.py')
with (p/'router.test.plist').open('wb') as f: plistlib.dump(job,f)
PY
restore() {
  rm -f "$run_dir/automatic.signal"
  launchctl bootout "$service" 2>/dev/null || true
  for i in {1..40}; do launchctl print "$service" >/dev/null 2>&1 || break; sleep 0.25; done
  launchctl bootstrap "$domain" "$original"
  for i in {1..40}; do curl -fsS --max-time 1 http://127.0.0.1:18128/health > restored.json 2>/dev/null && break; sleep 0.5; done
}
trap restore EXIT
trap 'exit 130' INT TERM
launchctl bootout "$service"
for i in {1..40}; do launchctl print "$service" >/dev/null 2>&1 || break; sleep 0.25; done
touch automatic.signal
launchctl bootstrap "$domain" "$run_dir/router.test.plist"
for i in {1..40}; do curl -fsS --max-time 1 http://127.0.0.1:18128/health > /dev/null 2>&1 && break; sleep 0.5; done
PYTHONPATH="$(dirname "$bench"):$HOME/.local/share/inkling-mlx/bin" "$py" -u run.py
