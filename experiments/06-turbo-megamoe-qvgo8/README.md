# Experiment 06 — Turbo MegaMoE + Mixed Precision (`qvgo8`) + One-Sync GPU Sampled Tree

- **Date:** 2026-11-25
- **Thread:** [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) (Runs 21–26)
- **Code:**
  - Prototype / bench harness: `bench/inkling-bench/inkling_bench/{turbo_kernels.py,tree_sampling.py}` · `bench/inkling-bench/native/turbo_moe/` · `bench/inkling-bench/scripts/{run_turbo_gates.py,run_turbo_tier4.py,run_turbo_bench.py}`
  - Production integration: `mlx-dspark/src/mlx_dspark/{inkling_turbo.py,tree_sampling.py}` · `mlx-dspark/native/turbo_moe/`
- **Verdict:** **ACCEPTED & SHIPPED (Candidate C)** — integrated into `tranquilo12/mlx-dspark` (`main`), live on `local.inkling-mlx` (`:18129`).

## Architecture Tested

- **Candidate A (`bf16` + Turbo):** Native C++/Metal L2-resident MegaMoE (`_inkling_turbo_moe`), fused QRSG attention prep, and one-sync GPU sampled tree verification (100% released `bf16` weights).
- **Candidate B (`head_only 8b gs64` + Turbo):** Candidate A + 8-bit `gs64` `lm_head` (fp32 scales/biases, shared with drafter).
- **Candidate C (`qvgo8` + Turbo — SHIPPED):** Candidate B + 8-bit `gs32` on `q_proj`, `v_proj`, `gate_proj`, `o_proj` across attention layers (keeping `k_proj` in `bf16` to preserve RoPE/attention precision).

## Summary of Results (Apple M3 Max, 256 tokens, Counterbalanced)

### Throughput (T=0.0: 2-pass fwd+rev; T=1.0: 3-seed counterbalanced)

| Arm | T=0.0 Mean TPS (`ms/rnd`) | Short Code | Long Code | Math | Chat | T=1.0 Mean TPS (`ms/rnd`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Installed Baseline (`bf16`, chain) | 96.58 (`46.13`) | 85.44 | 108.06 | 126.13 | 66.70 | 82.64 (`46.07`) |
| Candidate A (`bf16` + Turbo) | 92.29 (`48.05`) | 95.97 | 84.89 | 123.53 | 64.78 | 84.94 chain / 81.16 tree |
| Candidate B (`head8` + Turbo) | 101.47 (`42.56`) | 97.62 | 100.44 | 132.39 | 75.44 | 86.18 tree (`44.88`) |
| **Candidate C (`qvgo8` + Turbo)** | **105.45 (`40.76`)** | **96.03** | **106.17** | **136.19** | **83.41** | **90.11 tree (`42.24`)** |

### Airtight 4-Tier Quality Verification (vs Unmodified Stock `mlx-vlm` on Released `bf16`)

| Arm | Tier 1 (48-visit bit-exact) | Tier 2 (`M=8` KL / `ΔPPL` / large) | Tier 3a (`token_force`) | Tier 3b (T=1 Tree NLL) | Tier 4 (22 tasks) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Baseline | PASS | Ref | Ref (`0.694%`) | `0.4298` chain | 20/22 |
| Candidate A | **PASS** (`max_abs=0.0`) | **PASS** (`0.00186` / `+0.06%` / `0`) | **PASS** | **PASS** (`0.4343`, `z=0.054`) | 21/22 |
| Candidate B | **PASS** | **PASS** (`0.00187` / `+0.06%` / `0`) | **PASS** | **PASS** | 21/22 |
| **Candidate C** | **PASS** | **PASS** (`0.00239` / `-0.08%` / `0`) | **PASS** (`0` large) | **PASS** | **22/22** |

## Artifacts (`runs/`)
- `turbo_quality_gates.json` — Full Tiers 1, 2, 3a, and 3b quality verification data
- `turbo_tier4_results.json` — Per-task graded Tier 4 results across `base`, `A`, `B`, `C`
- `turbo_final_bench.json` — Counterbalanced T=0.0 and 3-seed T=1.0 throughput + telemetry
- `turbo_pareto_chart.html` — Interactive throughput vs quality Pareto visualization

## Reproduce

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
OUT="experiments/06-turbo-megamoe-qvgo8/runs/repeat-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

# 1. Build native MegaMoE extension (if needed)
(cd bench/inkling-bench && "$PY" native/turbo_moe/build.py)

# 2. Run Tiers 1–3 quality gates against unmodified stock mlx-vlm
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" bench/inkling-bench/scripts/run_turbo_gates.py \
  --out "$OUT/turbo_quality_gates.json"

# 3. Run Tier 4 22-task capability suite
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" bench/inkling-bench/scripts/run_turbo_tier4.py \
  --arms base A B C --out "$OUT/turbo_tier4_results.json"

# 4. Run counterbalanced T=0.0 + 3-seed T=1.0 throughput benchmark
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" bench/inkling-bench/scripts/run_turbo_bench.py \
  --arms base A B C --out "$OUT/turbo_final_bench.json"
```
