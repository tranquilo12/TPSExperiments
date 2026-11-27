# Experiment 05 — Fused Expert Gate & Up Metal Projections

- **Date:** 2026-11-25
- **Thread:** [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) (Runs 19–20)
- **Code:** `bench/inkling-bench/inkling_bench/{fused_projection.metal,fused_projection.py,bench_projections.py}`
- **Verdict:** **REJECT** all three variants (`shared-input`, `split-SIMD`, `joined-grid`) — bit-exact, but none achieved the required ≥3% width-8 verification speedup across 3 sessions.

## Summary of Results (Apple M3 Max, AC Power)

Median width-8 verification latency across 10 rotated blocks (each block = median of 3 synchronized calls):

| Prompt | Installed (ms) | Shared Input (ms) | Split SIMD (ms) | Joined Grid (ms) | Second Installed Control (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Chat prose | 43.79 | 47.33 | 45.51 | 43.65 | 43.47 |
| Cold-glass explanation | 40.73 | 46.74 | 44.31 | 41.24 | 40.62 |
| Short code | 42.57 | 46.81 | 45.31 | 43.41 | 43.43 |

- **Isolated 48-visit projection + activation replay:** Installed `14.26 ms`, Shared input `14.62 ms`, Split SIMD `14.45 ms`, Joined grid `13.97 ms` (`-2.0%`).
- **Parity:** Bit-exact logits & features at widths 1, 6, 8; 36/36 generation pairs matched identically.

## Artifacts (`runs/`)
- `fused_projections_m3max.json` — Session 1 (12 blocks)
- `fused_projections_m3max_confirm.json` — Session 2 (15 blocks)
- `fused_projections_m3max_ac.json` — Session 3 on AC power (10 blocks + 48-visit replay)
- `fused_projections_session1_sources.zip` — Snapshot of kernel/runner sources as executed in Session 1

## Reproduce

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" \
  -m inkling_bench.bench_projections \
  "experiments/05-fused-gate-up-projections/runs/fused_projection_repeat_$(date +%Y%m%d-%H%M%S).json" \
  --pairs 10 --inner 3 --seed 94649
```
