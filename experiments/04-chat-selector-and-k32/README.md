# Experiment 04 — Chat Selector Ceiling Diagnostic & DFlash 2 Candidate Width (`K=16` vs `K=32`)

- **Date:** 2026-11-25
- **Thread:** [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) (Runs 13–18)
- **Code:** `bench/inkling-bench/inkling_bench/{selector_diagnostic.py,selector_results.py,selector_visible.py,selector_width.py,selector_width_replay.py,selector_width_visible_replay.py,selector_width_oracle.py,selector_width_results.py,block_yield.py}`
- **Verdict:** **KEEP `K=16`** candidates as default; **REJECT `K=32`** (failed both the 100 TPS chat floor and the stock-oracle NLL non-inferiority gate).

## Summary of Results (Apple M3 Max)

### Part A — `K=16` Selector Ceiling Diagnostic
Even an oracle selector with full future-token knowledge and early-stopping could not hit 100 TPS on held-out sampled chat at the measured round costs:
- On 1,115 sampled round starts, the top-16 candidates covered **92.5%** of target mass at slot 1 (**72.8%** at slot 3), while current selector overlap was **70.8%**.
- Visible-answer actual / optimistic TPS: Neighbour greedy `58.1 / 87.9`, Neighbour sampled `39.2 / 62.8`, Cold-glass greedy `67.1 / 109.2`, Cold-glass sampled `41.6 / 70.1`.

### Part B — `K=16` vs `K=32` Real Inference & Stock Quality Check

| Held-out Chat Prompt | Greedy `K=16` / `K=32` TPS | Sampled `K=16` / `K=32` TPS | Optimistic Sampled Replay (`K=32`) |
| :--- | ---: | ---: | ---: |
| Neighbour | 62.5 / 62.6 | 55.7 / 54.7 | 91.7 |
| Repair café | 61.3 / 72.3 | 61.0 / 62.8 | 96.6 |
| Cold glass | 58.8 / 60.4 | 48.9 / 47.1 | 94.4 |
| Dinner invitation | 70.6 / 70.5 | 54.0 / 58.0 | 94.8 |

- **Coverage gain was small:** Slot-1 target mass rose `92.7% → 95.8%`, but proposal/target overlap barely moved (`71.0% → 71.2%`).
- **Quality gate failed:** Across 3,072 held-out sampled positions per arm scored by stock `mlx-vlm`, mean NLL increased from `1.048 → 1.106` (`Δ = +0.058`, 95% UB `+0.081 > 0.05` non-inferiority limit).

## Artifacts (`runs/`)
14 files: `block_yield_k16.json`, `selector_chat.json`, `selector_chat_traces.jsonl.gz`, `selector_visible.json`, `selector_visible_traces.jsonl.gz`, `selector_width_timing.json`, `selector_width_replay.json`, `selector_width_traces.jsonl.gz`, `selector_width_visible_replay.json`, `selector_width_visible_traces.jsonl.gz`, `selector_width_oracle.json`, `selector_width_oracle_input.json.gz`, `selector_width_summary.json`, `selector_width_collectors.zip`.

## Reproduce

### Offline Replay of Saved Traces
```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
R="experiments/04-chat-selector-and-k32/runs"
OUT=$(mktemp -d)

PYTHONPATH=bench/inkling-bench "$PY" -m inkling_bench.selector_results \
  "$R/selector_chat.json" "$R/selector_chat_traces.jsonl.gz"
PYTHONPATH=bench/inkling-bench "$PY" -m inkling_bench.selector_width_results \
  "$R" "$OUT/selector_width_summary_replay.json"
```

### Fresh `K=16` vs `K=32` Collection
```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
OUT="experiments/04-chat-selector-and-k32/runs/repeat-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m inkling_bench.selector_width \
  "$OUT/selector_width_timing.json"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m inkling_bench.selector_width_replay \
  "$OUT/selector_width_replay.json" "$OUT/selector_width_traces.jsonl.gz" "$OUT/selector_width_timing.json"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m inkling_bench.selector_width_oracle \
  "$OUT/selector_width_timing.json" "$OUT/selector_width_oracle_input.json.gz" "$OUT/selector_width_oracle.json"
```
