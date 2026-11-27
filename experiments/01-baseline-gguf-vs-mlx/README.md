# Experiment 01 — Baseline: Unsloth GGUF vs `mlx-dspark` (`bf16`, DSpark, DFlash 2, `tb8`)

- **Dates:** 2026-11-23 to 2026-11-25
- **Threads:** [Increase Inkling Model Throughput](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/4af4c9e5-d239-417d-b2d0-94e75ede19ba) · [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) (Runs 1–3)
- **Verdict:** **KEEP** released `bf16` target + Inco AI **DFlash 2** (`max_draft=7`) + 2,048-token prefix-cache rungs; **REJECT** full-target 8-bit quantization (`tb8`).

## Summary of Results (Apple M3 Max)

| Configuration | Temp | Short Code | Long Code | Math | Chat | Mean Median TPS | Quality Gate |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unsloth Desktop GGUF (`AD-Q4_K`, `ngram-mod`) | 0.0 | 27.3 | — | — | 25.2 (4.3k) | ~25–27 | Baseline |
| `llama.cpp` `b12631` GGUF + DSpark (`n_max=2`) | 0.0 | 37.9 | — | — | — | ~35–38 | Baseline |
| `mlx-dspark` `bf16` + DSpark (`max_draft=5`) | 0.0 | 76.46 | 55.55 | 53.23 | 41.76 | **56.75** | Reference |
| `mlx-dspark` `bf16` + **DFlash 2** (`max_draft=7`) | 0.0 | 129.67 | 105.11 | 104.47 | 70.53 | **102.44** | Tiers 1–3 **PASS** · Tier 4 **20/22** |
| `mlx-dspark` `bf16` + **DFlash 2** (`max_draft=7`) | 1.0 | 97.44 | 102.47 | 110.23 | 57.52 | **91.92** | — |
| `mlx-dspark` `tb8` (8-bit target) + DFlash 2 (`max_draft=3`) | 0.0 | 104.64 | 75.06 | 98.31 | 77.85 | **88.97** | Tier 2 **FAIL** (logit drift) |

### Key Takeaways
1. ~73.5%–75.0% of the MLX speedup over stock `mlx-vlm` came from fused Metal kernels (short conv, in-place KV attention, grouped expert weight reuse); the rest came from speculative drafting.
2. Upgrading the drafter from DSpark (`max_draft=5`) to Inco AI DFlash 2 (`max_draft=7`) lifted mean greedy decode from **56.75 → 102.44 tok/s** (`+80.5%`) while passing all 3 lossless quality gates.
3. Full 8-bit target quantization (`tb8`) degraded Tier 2 logit fidelity and was slower than `bf16` at `max_draft=3`.

## Artifacts (`runs/`)
- `server_check.json` — Live HTTP health, DFlash 2 speed, and 2,048-token prefix-cache hit verification
- `profile_bf16_dflash2.json`, `profile_tb8_dflash2.json` — Per-component M3 Max roofline breakdowns (`M=1,4,7,8`)
- `bench_bf16_dspark_t0.json`, `bench_bf16_dflash2_t0.json`, `bench_bf16_dflash2_t1.json`, `bench_tb8_dflash2_t0.json`
- `verify_bf16_dflash2.json`, `verify_tb8_dflash2.json` — Tiers 1–3 quality verification against unmodified stock `mlx-vlm`
- `tier4_live_dflash2.json` — Live HTTP 22-task Tier 4 capability baseline (`20/22`)
- `summary_chart.html` — Baseline comparison chart

## Reproduce

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
OUT="experiments/01-baseline-gguf-vs-mlx/runs/repeat-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench server-check --out "$OUT/server_check.json"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench profile --mode dflash --out "$OUT/profile_bf16.json"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench bench --mode dflash --trials 3 --out "$OUT/bench_bf16_dflash2_t0.json"
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench verify --mode dflash --tiers 1,2,3 --out "$OUT/verify_bf16_dflash2.json"
PYTHONPATH=bench/inkling-bench "$PY" -m inkling_bench eval-server --server http://127.0.0.1:18129 --out "$OUT/tier4_live.json"
```
