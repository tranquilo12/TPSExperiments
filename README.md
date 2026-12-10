# TPSExperiments — Inkling-2-Mini Apple Silicon Throughput Research

Systematic, reproducible throughput and serving-latency experiments for **Inkling-2-Mini** on **Apple M3 Max** (16-core CPU, 40-core GPU, 128 GB unified memory, macOS 27.2.1).

Every attempt is isolated under `experiments/NN-<slug>/` with its hypothesis, exact reproduction commands, raw run artifacts, quality gates, and **KEEP / REJECT** verdict.

---

## Experiment Ledger

| # | Attempt | Date | Headline Result (M3 Max) | Quality Gate | Verdict | Directory |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | Baseline: Unsloth GGUF vs `mlx-dspark` (`bf16`, DSpark, DFlash 2, `tb8`) | Nov 23–25 | `bf16` + DFlash 2: **102.44 tok/s** T=0 mean (`129.67` short code, `70.53` chat) vs `56.75` DSpark & `25–38` GGUF; `tb8` dropped to `88.97` | `bf16` Tiers 1–3 **PASS** (20/22 T4); `tb8` **FAIL** Tier 2 | **KEEP** `bf16` + DFlash 2; **REJECT** `tb8` | [01-baseline-gguf-vs-mlx](experiments/01-baseline-gguf-vs-mlx/README.md) |
| **02** | Council: Adaptive draft cap (5/7), 8-bit drafter, larger Metal expert tile, Intuit DSpark | Nov 25 | Adaptive cap `+1.6%` (`95% CI [-1.7%, +6.4%]`, inconclusive); larger expert tile **+16.7%–19.5% slower**; 8b drafter `+1.2%` / `-3.0%` math | 22/22 T4, stock NLL `+0.0144` (within `+0.05` limit) | **REJECT** all three; **KEEP** fixed cap 7 + 4b DFlash 2 | [02-council-adaptive-cap-and-tiles](experiments/02-council-adaptive-cap-and-tiles/README.md) |
| **03** | Fixed-Grid Metal Verifier (Rust planner + C++/Metal 32-slot schedule) | Nov 25 | Saved **1.64%–2.47%** width-8 verify time across 2 sessions (missed 3% gate) | Bit-exact logits & 24/24 generation pairs matched | **REJECT** (keep 64-slot schedule) | [03-fixed-grid-metal-verifier](experiments/03-fixed-grid-metal-verifier/README.md) |
| **04** | Chat Selector Ceiling Diagnostic & DFlash 2 Width `K=16` vs `K=32` | Nov 25 | `K=16` optimistic replay ceiling `52–75 tok/s` on held-out chat; `K=32` real decode `47–72 tok/s` (still <100) | `K=32` sampled NLL `+0.058` (`95% UB +0.081 > 0.05` limit) — **FAIL** | **KEEP** `K=16`; **REJECT** `K=32` | [04-chat-selector-and-k32](experiments/04-chat-selector-and-k32/README.md) |
| **05** | Fused Expert Gate & Up Metal Projections (shared-input, split-SIMD, joined-grid) | Nov 25 | Shared-input & split-SIMD **slower**; joined-grid flat (`-0.3%` to `+2.0%`, missed 3% gate) | Bit-exact & 36/36 generation pairs matched | **REJECT** | [05-fused-gate-up-projections](experiments/05-fused-gate-up-projections/README.md) |
| **06** | Turbo MegaMoE + Mixed Precision (`qvgo8`) + One-Sync GPU Sampled Tree (Cand A/B/C) | Nov 25 | Cand C: **105.45 tok/s** T=0 mean (`+9.2%`, `40.76 ms/rnd`), **90.11 tok/s** T=1 mean (`+9.0%` vs `82.64` base) | Tiers 1–3 **PASS** (`KL=0.00239`, `0` large mismatches, T3b `z=0.05`), **22/22** Tier 4 | **ACCEPTED & SHIPPED** in `mlx-dspark` | [06-turbo-megamoe-qvgo8](experiments/06-turbo-megamoe-qvgo8/README.md) |
| **07** | Unsloth `llama.cpp` `b12649-mix-c7059d6` Metal Benchmark (`AD-Q4_K` + DSpark) | Nov 26 | **40.99 tok/s** short code (`+8.2%` vs `b12631`), **38.40 / 34.80 tok/s** `inkling-bench`; 4k prefill `-16%` (`14.55s -> 12.21s`). CUDA-only fusion PRs `#400–#418` did not affect Metal | Both `fused` & `f_rnn` drafters loaded cleanly | **KEEP** MLX Turbo as primary (`2.7x` faster decode) | [07-unsloth-b12649-comparison](experiments/07-unsloth-b12649-comparison/README.md) |
| **08** | 2-Replica Parallel Serving Concurrency & Power Benchmark (`S1–S6` + Steady-State A/B) | Nov 26 | Warm >2k prefix sticky pool: **69.48 tok/s**, **535 ms** TTFT p50, **4.36 tok/J**; steady-state cold A/B: `48.61` (2-rep) vs `46.36` (1-rep) + caught silent thermal downclocking | 100% requests OK; 10-point benchmark hygiene checklist passed | **INFORMATIVE** — prefix caching & thermal ceiling dominate | [08-serving-concurrency-bench](experiments/08-serving-concurrency-bench/README.md) |
| **09** | 60% Pre-Armed Fan Policy Sustained Thermal A/B (4-block + idle start) | Nov 27 | **56.77 tok/s** policy vs **55.43 tok/s** automatic (`+2.4%`); macOS reclaimed fans at **22.5 s** past `85 °C` (`53.24 tok/s` idle-start) | 256/256 requests OK, 0 cached tokens, server counters matched | **REJECT** 60% fan policy as sustained throughput fix | [09-fan-policy-thermal-ab](experiments/09-fan-policy-thermal-ab/README.md) |
| **10** | Unified Single-Stream Baseline Sweep (`b12629` → Cand C) & KL Spotlight | Nov 27 | Quiet-host 4-prompt 256-tok sweep (`T=0 / T=1`): `29.8 / 26.5` (`b12629`) → `30.2 / 30.2` (Stock MLX) → `74.4 / 67.7` (Fused+DSpark) → **`105.98 / 92.48`** (Cand C `qvgo8`) | Captured real pos-4 KL distribution (`0.193` Naive 8b flip vs `0.0045` Cand C) | **PRIMARY PAPER & BLOG ANCHOR** | [10-unified-single-stream-baseline](experiments/10-unified-single-stream-baseline/README.md) |
| **11** | Inkling Turbo v2 and v3 on M3 Max | Nov 28–29 | Turbo v3: **113.05 tok/s** T=0 (+4.83%), **105.60 tok/s** T=1 (+4.16%) vs Turbo v2; chat diagnosis: 94.98 / 86.84 tok/s (visible prose 84.0–85.5 T=0, 74.0 T=1) | Tiers 1–4 **PASS** (0-byte kernel diff, KL≤0.00242, PPL≤0.262%, 5/576 greedy near-ties, T3b ΔNLL +0.009, 22/22 visible T4) | **KEEP** Turbo v3 (locked at `fcc1d88`) | [11-m3max-turbo-v2-v3](experiments/11-m3max-turbo-v2-v3/README.md) |
| **12** | NVFP4 (`L20–23`) Quality & Visible-Chat Bench + Decoupled `T=1` Replay & 100%-Accounted Verify Floor | Dec 1 | NVFP4 saved **1.91 GB** active RAM but slowed decode (**−6.13%** T=0, **−3.29%** T=1, **−3.20%** direct T=0); decoupled `T=1` max **+0.0007 tok/rd**; `verify_tree` reconciled within **0.11%–1.17%** (MoE 55–62%); side-branch commit ≤**0.86 ms/rd** | NVFP4 **FAIL** Tier 2 (`M=1` +0.532% > 0.50%) & Tier 4 (`21/22` vs `22/22`); 12B bit-exact Metal parity (`0.0` diff) | **REJECT** NVFP4 default (opt-in low-RAM only); **NO-GO** 12B-1 & 12B-2B; **KEEP** Turbo v3 (`fcc1d88`) | [12-nvfp4-and-chat-probes](experiments/12-nvfp4-and-chat-probes/README.md) |
| **13** | Turbo v3 Batched Speculation & MoE Expert-Union Micro-Probe | Dec 1 | Lone raw pass (`T=0 chat_prose B=4, W=4`: **203.03** agg / **50.76/user**) collapsed under Carbon audit (**43.70/user** @ `E=2.6667`, `39.50` `direct_chat`); `mixed` union hit **46.1–51.5** experts (`B=4`, `95.8% >32`), clearing **0/144** clean configs; `W=1` `MegaMoE+QRSG` saved **+0.47–1.70 ms/step** | Option 7A **FAIL**; `slots_cap=32 vs 64` bit-exact **0.0** diff across `2,304` visits (`32` faster **0.14–1.56 ms**); batched drafter `chain_match=0.0` on `chat_tcp` | **NO-GO / ARCHIVE** Exp 13A; zero `mlx-dspark/` 13B changes; **KEEP** Turbo v3 (`fcc1d88`) | [13-turbo-v3-batched-spec](experiments/13-turbo-v3-batched-spec/README.md) |
| **14** | DFlash 2 Dual-Target Drafter Alignment & `ste_bf16` Self-Distillation (Runs 1–3) | Dec 7–10 | Base vs Uncensored gap **0.0204 tok/rd** (`2.820` vs `2.800`); `ste_bf16` merged with **0.0** diff; Run 2 lost **−7.5% to −22.3%** accept/rd; Run 3 peaked at **2.3171** vs **2.3200** stock (`12/12` below stock); `stock×1.15` (`2.3496`) proven **~−1.9%** `D-Cut` width artifact | Option 6A **NO-GO** (halted at Stage 4 `val > 2.3200` gate); Carbon audit verified `0` train/val/eval overlap & ruled out `+10%` chat gain | **NO-GO / ARCHIVE** Exp 14; keep stock DFlash 2 & Turbo v3 (`fcc1d88`) | [14-dflash2-drafter-alignment](experiments/14-dflash2-drafter-alignment/README.md) |
| **15** | Upstream & Drafter Audit + Hardening Bundle & 49k Empirical FR-Spec Shortlist (`15F`) | Dec 10–11 | Hardening (`8daf9ce`): `G0/G1` pass (`1,271` GPU pass, `24/24` greedy identical); `49k` empirical FR-Spec (`2ede57d`, `−25%` sub-head): **`+1.74%`** paired decode TPS (`[+1.37%, +2.11%]` in-proc, `[+1.17%, +2.30%]` ABBA; Exp 14 Direct+Ext `T=1` **`+5.37%` / `+3.85%`**), F2 top-16 match **`92.68%` vs `76.60%`** chat & **`88.72%` vs `83.46%`** code | G0/G1/F1/F2 **PASS** (`0.000%` S3 gen leakage); full `200k` matches `49k` on `7/7` where live `65k` diverges; Carbon **Verdict (A)** superseded literal F3(a) (`chat_tcp` tok `164` = `0.122 ULP` tie) | **PROMOTED** in `mlx-dspark` (`658847c`) | [15-upstream-and-drafter-audit](experiments/15-upstream-and-drafter-audit/README.md) |

---

## Repository & Workspace Layout

```text
TPSExperiments/                          # Git repo (research harness, docs, bifurcated experiment runs)
├── README.md                            # This master dashboard
├── docs/
│   ├── threads.md                       # Complete T3 Code thread lineage & clickable links
│   ├── reports/                         # Deep technical reports & full thread transcript export
│   └── notes/                           # Research notes (environment, methods, routing)
├── mlx-dspark/                          # Standalone git repo (tranquilo12/mlx-dspark, upstream ARahim3/mlx-dspark)
│   ├── src/mlx_dspark/                  # Production MLX runtime + Turbo C (inkling_turbo.py, tree_sampling.py)
│   ├── native/turbo_moe/                # Native C++/Metal MegaMoE extension (_inkling_turbo_moe)
│   ├── apps/MLXMonitor/                 # Liquid Glass Swift menu bar app + router/ (mlx_router.py, fan_control.py)
│   └── scripts/                         # install.sh, uninstall.sh, selective_upstream_sync.py
├── bench/
│   ├── inkling-bench/                   # Core kernel/drafter/4-tier quality harness, fixed-grid Rust+C++ code, pytest suite
│   └── serving-bench/                   # 6-scenario concurrent serving harness + rootless Swift IOReport telemetry
└── experiments/
    ├── 01-baseline-gguf-vs-mlx/
    ├── 02-council-adaptive-cap-and-tiles/
    ├── 03-fixed-grid-metal-verifier/
    ├── 04-chat-selector-and-k32/
    ├── 05-fused-gate-up-projections/
    ├── 06-turbo-megamoe-qvgo8/
    ├── 07-unsloth-b12649-comparison/
    ├── 08-serving-concurrency-bench/
    ├── 09-fan-policy-thermal-ab/
    ├── 10-unified-single-stream-baseline/
    ├── 11-m3max-turbo-v2-v3/
    ├── 12-nvfp4-and-chat-probes/
    ├── 13-turbo-v3-batched-spec/
    ├── 14-dflash2-drafter-alignment/
    └── 15-upstream-and-drafter-audit/
```

---

## Live Local Runtime Links

The production `mlx-dspark` stack stays installed under `~/.local/share/inkling-mlx/` and points directly to this workspace:
- **Editable package install**: `~/.local/share/inkling-mlx/venv` → `TPSExperiments/mlx-dspark`
- **Compatibility symlink**: `~/.local/share/inkling-mlx/src/mlx-dspark` → `TPSExperiments/mlx-dspark`
- **Daily selective upgrader**: `~/.local/share/inkling-mlx/bin/mlx-dspark-upgrade` (`--repo TPSExperiments/mlx-dspark`)
- **Live endpoints**:
  - Pool router (`local.inkling-mlx.router`): `http://127.0.0.1:18128/health`
  - Primary replica (`local.inkling-mlx`): `http://127.0.0.1:18129/health`
  - Parallel replica (when spawned via MLXMonitor): `http://127.0.0.1:18130/health`

---

## Quick Verification Commands

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"

# 1. Verify mlx-dspark selective sync invariants & router fan-control unit tests
"$PY" -m unittest mlx-dspark/tests/test_selective_sync.py -v
PYTHONPATH="mlx-dspark/apps/MLXMonitor/router" "$PY" -m unittest mlx-dspark/apps/MLXMonitor/router/test_fan_control.py -v

# 2. Dry-check upstream ARahim3/mlx-dspark commits without modifying anything
~/.local/share/inkling-mlx/bin/mlx-dspark-upgrade --check

# 3. Run model-free inkling-bench unit tests
TEST_DEPS=$(mktemp -d)
uv pip install --python "$PY" --target "$TEST_DEPS" pytest==9.0.2
PYTHONPATH="bench/inkling-bench:$TEST_DEPS" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q bench/inkling-bench/tests

# 4. Run Rust ABI tests for the fixed-grid planner
rustc --edition=2021 --test bench/inkling-bench/native/fixed_grid/planner.rs -o "$TMPDIR/inkling-grid-tests" && "$TMPDIR/inkling-grid-tests"
```

---

## Adding a New Experiment

1. Create `experiments/NN-<short-slug>/{README.md,runs/}` (plus `scripts/` if custom drivers are needed).
2. Always write new runs to a **fresh timestamped folder or filename** under `runs/` — never overwrite archived baseline files.
3. Record exact `mlx-dspark` git SHA, power/thermal/load state, command executed, quality gate outcome, and a clear **KEEP / REJECT** verdict in `README.md`, then add a row to the ledger above.
