# Experiment 09 — 60% Pre-Armed Fan Policy Sustained Thermal A/B

- **Date:** 2026-11-27
- **Thread:** [Local LLM Serving Performance](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/0ae15b94-1c46-4205-96ec-bb7573be7c51) (Runs 6–7)
- **Scripts:** `scripts/{run.sh,prearmed.sh,run.py,router_for_test.py,summarize.py,plot.py}` (imports `TelemetryCollector` & prompt builders from `bench/serving-bench/benchmark.py` and `fan_control` from `~/.local/share/inkling-mlx/bin`)
- **Verdict:** **REJECT** 60% fan policy as a sustained throughput win — across 4 counterbalanced blocks (`automatic → policy → policy → automatic`), sustained throughput was **56.77 vs 55.43 tok/s (`+2.4%`)**, because macOS automatically reclaimed fan control **22.5 seconds** after load start once die sensors crossed `85 °C`.

## Summary of Results (Apple M3 Max, `mlx-dspark @ 2634733`, 2 Replicas `:18129 + :18130`, AC Power)

Each block ran 32 settling + 64 measured cold unique requests at concurrency `c=2`, `max_tokens=160`, `reasoning_effort="low"`, `T=0.0` (256 total measured requests, 0 errors, 0 cached tokens):

| Arm | Measured Tokens | Wall Time (s) | Pooled Output TPS | Mean Fan RPM (L / R) | Mean GPU MHz / Power | GPU tok/J | Fan Control Observed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| macOS Automatic (Blocks 1 & 4) | 20,480 | 369.45 | **55.43** | 4,891 / 5,277 | 1,225 MHz / 38.13 W | 1.45 | 100% macOS automatic |
| 60% Fan Policy (Blocks 2 & 3) | 20,480 | 360.76 | **56.77** (`+2.4%`) | 5,016 / 5,414 | 1,250 MHz / 39.38 W | 1.44 | 100% macOS thermal control |

### Idle-Start Verification (`prearmed/`)
Starting cool (`≤65 °C`) with both fans verified at 60% manual (~3,221 / 3,441 RPM):
- Last manual sample: **20.5 s** after first request
- First automatic sample (macOS reclaimed above `85 °C`): **22.5 s**
- Policy sustained measured window: **53.24 tok/s** (vs `55.10 tok/s` automatic Block 1)

## Artifacts (`runs/2026-11-27-inkling-fan-throughput/`)
- `config.json`, `summary.json`, `blocks.json`, `replicas.json`, `restored.json`
- `fan.jsonl`, `gpu.jsonl`, `requests.jsonl`, `server.jsonl`, `run.log`, `prearmed.log`
- `prearmed/` — Idle-start verification block raw logs
- `fan-benchmark.png` — Sustained throughput + fan speed ramp plot

## Reproduce

> **Note:** `run.sh` temporarily swaps the `local.inkling-mlx.router` LaunchAgent to `router_for_test.py` and automatically restores the original plist on exit. Requires 2 idle replicas (`:18129`, `:18130`) and `MacFanPro` helper running.

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
RUN_DIR="experiments/09-fan-policy-thermal-ab/runs/$(date +%Y-%m-%d-%H%M%S)-fan-throughput"

# 1. Run 4-block counterbalanced A/B (automatic -> policy -> policy -> automatic)
experiments/09-fan-policy-thermal-ab/scripts/run.sh "$RUN_DIR"

# 2. (Optional) Run idle-start pre-armed 60% verification block into $RUN_DIR/prearmed
experiments/09-fan-policy-thermal-ab/scripts/prearmed.sh "$RUN_DIR"

# 3. Recompute summary.json & fan-benchmark.png from any run directory
"$PY" experiments/09-fan-policy-thermal-ab/scripts/summarize.py "$RUN_DIR"
"$PY" experiments/09-fan-policy-thermal-ab/scripts/plot.py "$RUN_DIR"
```
