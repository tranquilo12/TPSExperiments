# Experiment 08 — 2-Replica Parallel Serving Concurrency & Power Benchmark

- **Date:** 2026-11-26
- **Thread:** [Local LLM Serving Performance](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/0ae15b94-1c46-4205-96ec-bb7573be7c51) (Runs 1–5)
- **Harness:** `bench/serving-bench/{benchmark.py,hw_telemetry.swift}` (migrated out of Antigravity scratch into `bench/serving-bench/`)
- **Verdict:** **INFORMATIVE** — Prefix-cache sticky routing across 2 replicas delivered **69.48 tok/s**, **535 ms TTFT p50**, and **4.36 tok/J**; sequential cold testing caught a classic Apple Silicon silent thermal downclocking artifact (`ProcessInfo.thermalState` stayed `nominal` while GPU power dropped `37.6 W → 16.4 W`), confirmed by an interleaved steady-state A/B (`48.61` vs `46.36 tok/s`).

## Summary of Results (Apple M3 Max, `mlx-dspark @ b72a04a`, `qvgo8` DFlash, `max_tokens=160`)

### 6-Scenario Suite (`runs/2026-11-26-pool2-6scenarios/results.json`)

| Scenario | Aggregate TPS | TTFT p50 (ms) | Mean GPU Power (W) | Efficiency (tok/J) | Prefix Hit Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `S1_single_c1_cold` (1 rep `:18129`, c=1) | 44.70 | 1,618 | 37.60 | 1.19 | 50%* |
| `S2_single_c2_cold` (1 rep `:18129`, c=2 serial) | 42.60 | 5,399 | 29.78 | 1.43 | 50%* |
| `S3_pool2_c2_cold` (2 reps via `:18128`, c=2) | 31.95 | 3,652 | 16.38 | 1.95 | 0% |
| `S4_pool2_c4_cold` (2 reps via `:18128`, c=4) | 33.13 | 10,451 | 17.09 | 1.94 | 50%* |
| **`S5_pool2_c2_warm_prefix`** (2 sticky >2k sessions) | **69.48** | **535** | **15.95** | **4.36** | **100%** |
| `S6_pool2_poisson_0.6rps` (open-loop λ=0.60) | 39.72 | 6,271 | 21.26 | 1.87 | 0% |

*\*Note: `cached_tokens_total == 0` across all cold scenarios; see `checklist` inside `results.json`.*

### Interleaved Steady-State A/B (`runs/2026-11-26-pool2-6scenarios/ab_results.json`)
After discovering that sequential `S1 → S3` ran `S3` thermally heat-soaked (`16.4 W` vs `37.6 W`), an interleaved steady-state A/B at matched thermal equilibrium (`~40–41 W`) measured:
- `A_1rep_c1`: **46.36 tok/s**, TTFT p50 `1,722 ms`, `40.08 W`, `1.16 tok/J`
- `B_2rep_c2`: **48.61 tok/s** (`+4.9%`), TTFT p50 `2,477 ms`, `41.17 W`, `1.18 tok/J`

## Artifacts (`runs/2026-11-26-pool2-6scenarios/`)
- `config.json`, `corpus.json`, `results.json`, `telemetry.jsonl`, `server_metrics.jsonl`
- `ab_results.json`, `ab_telemetry.jsonl`, `ab_srv.jsonl`
- `bench_dashboard.html` — Interactive 6-scenario + A/B telemetry dashboard

## Reproduce

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"

# Ensure hw_telemetry is compiled (if not already built)
test -x bench/serving-bench/hw_telemetry || swiftc -O bench/serving-bench/hw_telemetry.swift -o bench/serving-bench/hw_telemetry

# Ensure 2 replicas (:18129, :18130) + pool router (:18128) are ready and idle, then run:
"$PY" bench/serving-bench/benchmark.py \
  --out-dir "experiments/08-serving-concurrency-bench/runs/$(date +%Y-%m-%d-%H%M%S)-pool2-6scenarios"
```
