# Experiment 10 — Unified Single-Stream Apples-to-Apples Baseline & KL Snapshot

- **Date:** 2026-11-27
- **Hardware:** Apple M3 Max (16-core CPU, 40-core GPU, 128 GB unified memory, AC power, 90% free memory, `loadavg_1m = 3.70`)
- **Script:** [run_unified_bench.py](run_unified_bench.py)
- **Raw Output:** [runs/unified_m3max.json](runs/unified_m3max.json)

## Protocol (One Identical Anchor Across Every Milestone)

- **Prompts:** All 4 `THROUGHPUT_PROMPTS` (`short_code` 108 tok, `long_code` 4,528 tok, `math_reasoning` 57 tok, `chat_prose` 71 tok) with `reasoning_effort="none"`.
- **Token budget:** `256` tokens per prompt.
- **Temperatures:**
  - `T = 0.0` (greedy): 2 warmed passes per prompt.
  - `T = 1.0` (sampled): 3 fixed seeds `[42, 137, 999]` per prompt.
- **Quiet host:** Both live MLX replicas (`:18129`, `:18130`) stopped before timing and restored immediately after.

## Summary Results (4-Prompt Mean Decode tok/s)

| Milestone | `T=0.0` Mean | Short | Long (4.5k) | Math | Chat | `T=1.0` Mean | `T=0` Acc (`ms/rnd`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Unsloth Desktop `b12629` (`AD-Q4_K`, `ngram-mod`) | **29.82** | 33.0 | 27.4 | 29.2 | 29.7 | **26.48** | — |
| Unsloth `b12649` (`AD-Q4_K`, no drafter — Exp 07 ref) | **28.32** | 28.6 | 27.7 | 28.1 | 28.9 | **27.81** | — |
| Unsloth `b12649` (`AD-Q4_K` + DSpark `n_max=2` — Exp 07 ref) | **38.41** | 38.5 | 40.9 | 41.0 | 33.3 | **34.43** | 2.30 |
| Stock `mlx-vlm` (`bf16`, unfused, no drafter) | **30.20** | 30.6 | 29.0 | 30.7 | 30.5 | **30.21** | 1.00 (`33.1 ms`) |
| Stock `mlx-vlm` + DSpark (`cap=5`, unfused) | **35.79** | 32.9 | 35.3 | 45.7 | 29.3 | **33.73** | 3.01 (`84.0 ms`) |
| Fused Metal (`bf16`, no drafter) | **46.94** | 47.6 | 44.8 | 47.7 | 47.7 | **46.77** | 1.00 (`21.3 ms`) |
| Fused Metal + DSpark (`cap=5`) | **74.41** | 73.1 | 68.5 | 98.0 | 58.0 | **67.70** | 3.05 (`41.1 ms`) |
| Naive 8-bit (`target_bits=8`) + DFlash 2 (`cap=3`) | **95.59** | 92.8 | 98.1 | 107.1 | 84.3 | **87.92** | 3.12 (`32.6 ms`) — **FAIL KL** |
| Fused Metal + DFlash 2 (`bf16`, chain) | **96.52** | 86.1 | 106.8 | 123.8 | 69.4 | **80.69** | 4.43 (`45.9 ms`) |
| Cand A: Turbo (`bf16`, L2-MegaMoE + GPU Tree) | **99.08** | 94.9 | 96.4 | 132.9 | 72.1 | **87.25** | 4.35 (`44.1 ms`) |
| Cand B: Turbo + `head8` (`gs64`, `-521 MB`) | **100.11** | 96.6 | 98.4 | 130.6 | 74.9 | **88.16** | 4.31 (`43.1 ms`) |
| **Cand C (Shipped): Turbo + `qvgo8` (`k_proj bf16`)** | **105.98** | **100.1** | **105.2** | **134.0** | **84.6** | **92.48** | **4.27 (`40.4 ms`)** |

## Real Token Probability Spotlight (`systems_prose`, Position 4: `"Looped transformers de"`)

| Model | `KL` at pos 4 | Mean `KL` (127 pos) | Max `KL` | `P("compose")` | `P("coding")` | Top-1 Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Stock `mlx-vlm` (`bf16`) | `0.0000` | `0.00000` | `0.00000` | `22.1%` | `11.8%` | Ref |
| Cand B (`head8` `gs64`) | `0.0038` | `0.00223` | `0.01952` | — | — | ✓ |
| **Shipped Cand C (`qvgo8`, `k_proj bf16`)** | **`0.0045`** | **`0.00317`** | **`0.02871`** | **`21.3%`** | **`13.2%`** | **✓** |
| Cand C + `k_proj` 8-bit (`gs32`) | `0.0675` | `0.00589` | `0.06747` | `16.9%` | `15.5%` | ✓ (15× KL spike) |
| Naive 8-bit (`target_bits=8`) | **`0.1929`** | **`0.00725`** | **`0.19289`** | **`12.7%`** | **`15.1%`** | **✗ FLIP (`0.629` nat)** |
