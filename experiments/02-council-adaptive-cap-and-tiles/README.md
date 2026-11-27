# Experiment 02 — Council: Adaptive Draft Cap, 8-Bit Drafter & Larger Expert Tile

- **Date:** 2026-11-25
- **Thread:** [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) (Runs 4–10 + Council planner/critic/scorer subagents)
- **Verdict:** **REJECT** adaptive cap (5/7), 8-bit drafter backbone, larger Metal expert tile, and Intuit DSpark head; **KEEP** fixed cap 7 + 4-bit DFlash 2 backbone + installed expert kernel.

## Summary of Results (Apple M3 Max)

Counterbalanced confirmation across 4 workloads (6 greedy repeats + 16 sampled seeds per prompt):

| Workload | Fixed 7 (Greedy) | Adaptive 5/7 (Greedy) | Fixed 7 (Sampled) | Adaptive 5/7 (Sampled) |
| :--- | ---: | ---: | ---: | ---: |
| Short code | 115.4 | 122.4 | 84.0 | 89.7 |
| Long code | 97.5 | 101.3 | 86.1 | 87.1 |
| Math | 97.9 | 96.9 | 99.6 | 97.9 |
| Chat | 63.4 | 65.1 | 66.0 | 68.2 |
| **Mean of medians** | **88.7** (overall) | **91.1** (overall) | — | — |

- **Adaptive cap (5 or 7 from prior 4 rounds):** Primary paired estimate `+1.6%` (`95% CI [-1.7%, +6.4%]`) — missed the required `+3%` gate and CI included a slowdown. Passed quality (22/22 T4; stock NLL delta `+0.0144`, 95% UB `+0.0406 <= 0.05`).
- **8-bit drafter backbone:** `+1.2%` on 4 fresh pairs, `-3.0%` on sampled math → rejected.
- **Larger Metal expert tile:** Bit-identical, but **+16.7% slower** on chat and **+19.5% slower** on short code at width 8 → rejected.
- **Intuit DSpark head challenge:** Deployed DFlash 2 beat Intuit DSpark on 7 of 8 cells.

## Artifacts (`runs/`)
41 files (`council_*.json`, `council_*.json.gz`, `council_run_scripts.zip`, `council_throughput.html`), including pre-registered protocol (`council_protocol.json`), raw confirmation (`council_confirmation_raw.json.gz`), stock oracle scores (`council_confirmation_oracle.json`), expert tile timings (`council_expert_tile.json`), and provenance (`council_manifest.json`, `council_evidence_index.json`).

## Reproduce

### Offline Replay of Saved Confirmation (no model load)
```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
OUT=$(mktemp -d)
R="experiments/02-council-adaptive-cap-and-tiles/runs"

PYTHONPATH=bench/inkling-bench "$PY" -m inkling_bench.compare "$R/council_confirmation_raw.json.gz" \
  --candidate lagged --spec "$R/council_replay_spec.json" --out "$OUT/speed.json"
PYTHONPATH=bench/inkling-bench "$PY" -m inkling_bench.compare_quality "$R/council_confirmation_oracle.json" \
  --candidate lagged --spec "$R/council_replay_spec.json" --out "$OUT/quality.json"
```

### Fresh Screen + Independent Stock Oracle Run
```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
OUT="experiments/02-council-adaptive-cap-and-tiles/runs/repeat-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
R="experiments/02-council-adaptive-cap-and-tiles/runs"

PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench experiment \
  --precision native --schedule "$R/council_screen_native_schedule.json" \
  --out "$OUT/screen.jsonl" --cache-dir "$OUT/calibration"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench.verify_widths "$OUT/logit-widths.json"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench.stock_oracle "$OUT/screen.jsonl" "$OUT/path-scores.json"
```
