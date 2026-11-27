# Experiment 03 — Fixed-Grid Metal Verifier (Rust Planner + C++/Metal Bridge)

- **Date:** 2026-11-25
- **Thread:** [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) (Runs 11–12)
- **Reports:** [Inkling Metal verification kernels](../../docs/reports/Inkling%20Metal%20verification%20kernels.md) · [Inkling Metal interface contract](../../docs/reports/Inkling%20Metal%20interface%20contract.md)
- **Code:** `bench/inkling-bench/inkling_metal/` · `bench/inkling-bench/native/fixed_grid/{planner.rs,planner.h,bridge.cpp,shaders.py,build.py}` · `bench/inkling-bench/inkling_bench/fixed_grid.py`
- **Verdict:** **REJECT** as default — bit-exact across all tested paths, but saved only **1.64%–2.47%** width-8 verification time (missed the required **≥3%** release gate in both sessions).

## Summary of Results (Apple M3 Max)

At width 8, the compact schedule cuts per-output-tile route slots from 64 to 32 with GPU-resident active expert run-lists. Measured across 12 paired rotated blocks per prompt and width:

| Width-8 Verification | Installed (ms) | Native Reference (ms) | Compact 32-Slot Grid (ms) | Time Saved vs Installed |
| :--- | ---: | ---: | ---: | ---: |
| Chat, Session 1 | 41.84 | 41.86 | 41.15 | 1.64% |
| Chat, Session 2 (repeat) | 42.48 | 41.99 | 41.55 | 2.18% |
| Short code, Session 1 | 41.38 | 41.64 | 40.61 | 1.84% |
| Short code, Session 2 (repeat) | 41.86 | 41.62 | 40.82 | 2.47% |

- **Parity:** Bit-exact logits and intermediate features across widths 1–8, NVFP4 & MXFP8, and 24/24 generation pairs (exact token IDs, accepted lengths, and stop reasons).
- **Decode TPS medians (6 measurements):** Chat T=0 `70.31 → 73.10`, Chat T=1 `68.88 → 69.46`, Short code T=0 `121.73 → 124.17`, Short code T=1 `102.86 → 104.96`.

## Artifacts (`runs/`)
- `fixed_grid_m3max.json` — Session 1 paired timings, build hashes, and parity checks
- `fixed_grid_m3max_confirm.json` — Session 2 confirmation with full per-layer packing and exact verification inputs

## Reproduce

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"

# 1. Build native Rust+C++/Metal extension
(cd bench/inkling-bench && "$PY" native/fixed_grid/build.py)

# 2. Run Rust ABI unit tests
rustc --edition=2021 --test bench/inkling-bench/native/fixed_grid/planner.rs -o "$TMPDIR/inkling-grid-tests" && "$TMPDIR/inkling-grid-tests"

# 3. Run Python hardware verification tests (optional: requires GPU)
TEST_DEPS=$(mktemp -d)
uv pip install --python "$PY" --target "$TEST_DEPS" pytest==9.0.2
INKLING_METAL_TEST=1 PYTHONPATH="bench/inkling-bench:$TEST_DEPS" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$PY" -m pytest -q bench/inkling-bench/tests/test_fixed_grid.py

# 4. Run full paired benchmark to a fresh output file
PYTHONPATH=bench/inkling-bench HF_HUB_OFFLINE=1 "$PY" -m inkling_bench.fixed_grid \
  --out "experiments/03-fixed-grid-metal-verifier/runs/fixed_grid_repeat_$(date +%Y%m%d-%H%M%S).json"
```
