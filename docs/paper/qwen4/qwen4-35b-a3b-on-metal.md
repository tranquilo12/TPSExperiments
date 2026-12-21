---
title: "Qwen4-35B-A3B on Metal"
subtitle: "Sequential notes on Experiments 16–19 (M3 Max)"
eyebrow: "Qwen4-35B-A3B on Metal · Experiments 16–19"
author: "Shriram Sunder"
date: "December 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Qwen4-35B-A3B on Metal — Experiments 16–19"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "Four sequential experiments on an M3 Max: audit, DFlash 2, Metal fusion, and 32K QA."
---

::: {.pagebreak}
:::

::: {.callout title="Summary of results"}
Across four sequential experiments on a 128 GB M3 Max, stacking DFlash 2 (bf16, width 6), frequency shortlisting (`FR-Spec`), and zero-hook fused Metal kernels lifted `Qwen4-35B-A3B-abliterated-MLX` from **42.61 to 98.34 tok/s** on primary sampled workloads (**2.233×**, 95% CI [2.038, 2.468]). Peak GPU memory stayed between **45.31 and 45.85 GB** from 512 to 32,768 tokens. Tiers 1, 2, 3-primary, and 4 passed; a secondary unrestricted sampling flag (`n=5`) resolved null-consistent overall at `n=25` with one prompt shift detailed in Chapter 4.
:::

## Experiment 16: Audit, Roofline, and Tap Selection {#exp16 desc="Audit, P0 roofline (m=1..16), P1 tap screen."}

[**Test machine.** Apple M3 Max, 128 GB unified memory, 329.1 GB/s measured DRAM ceiling, single stream. Target: `Qwen4-35B-A3B-abliterated-MLX-43GB` (40 layers, 256 routed experts, 8 active/token, 248,320 vocab).]{.aside}Earlier Inkling-2-Mini runs pushed a 21 GB looped model past 100 tok/s on this machine. Moving to Qwen4-35B-A3B doubled the resident weight footprint and replaced uniform attention with a 3:1 hybrid stack: thirty Gated DeltaNet (`GDN`) linear-attention layers, ten sparse block-selected attention (`QSA`) layers (every fourth layer), four-stream hyper-connections (`HC=4`), and per-layer n-gram embeddings (`PLE`) at layer 2.

Before timing anything, Experiment 16 verified the weights and rollback mechanics. The target audit confirmed all 9 shards intact, 2,191 indexed keys matching shard headers, zero incomplete downloads, and unmodified `1+w` hyper-connection norms across 81 tensors (median 0.996). The two DFlash 2 drafter checkpoints were checked against their roofline byte budgets: **790.3 MB** for the bf16 drafter (81 tensors) and **539.2 MB** for the 8-bit drafter (175 tensors, saving 251.2 MB). All 34 Tier 1 GPU rollback and negative-control tests passed before the first benchmark call.

### Reconciled roofline (P0)

[**Why measure first.** On sparse MoE, extra rows pull extra experts from DRAM.]{.aside}Experiment 16 timed five workloads (23.08–25.06 ms at m = 1). Table 1 isolates `chat_prose-512` (m = 1, 6, 16) to separate fixed costs from MoE routing growth.

| Component (`chat_prose-512`) | m = 1 (ms) | m = 6 (ms) | m = 16 (ms) |
| :--- | ---: | ---: | ---: |
| Mean distinct experts/layer | 8.0 | 28.1 | 48.7 |
| Routed MoE (`routed_moe`) | 3.34 | 11.95 | 25.50 |
| Gated DeltaNet (`gdn`) | 5.47 | 6.01 | 8.05 |
| Hyper-connections (`hc`) | 5.44 | 7.04 | 8.54 |
| Sparse attention (`qsa`) | 1.77 | 1.93 | 2.57 |
| Output layer (`lm_head`) | 0.96 | 1.13 | 1.60 |
| Per-layer embeddings (`ple`) | 1.18 | 1.38 | 1.08 |
| Router, shared MoE, glue | 4.82 | 5.52 | 5.32 |
| **Total reconciled step** | **23.29** | **35.54** | **52.08** |

: Table 1. Experiment 16 reconciled component timings from `exp16_summary.json`. At width 1, `gdn` and `hc` exceed `routed_moe`; by width 6, `routed_moe` multiplies by 3.58× as expert union jumps from 8.0 to 28.1. {#tbl-p0 layout="full"}

Two conclusions follow: at m = 1, `gdn` (5.47 ms) and `hc` (5.44 ms) take nearly half the step, so fusion cannot target `lm_head` or `qsa` alone; widening 1 → 16 raises experts/layer (8.0 → 48.7) and `routed_moe` (3.34 → 25.50 ms).

### Five-tap screen and negative control (P1)

[**Tap control.** Five candidate activation sites (`A`–`E`) feed the DFlash 2 context projector. A deliberate `wrong` tap checks that acceptance collapses without aligned target features.]{.aside}DFlash 2 predicts drafts from tapped target states. Across five candidate sites plus a misaligned `wrong` tap, **Tap A** led at **4.92** accepted tokens/round (math 6.50, code 3.33, margin 0.198), ahead of E (4.10), D (3.52), B (2.96), C (2.40), and `wrong` (1.35).

::: {.callout .verdict-pass title="Experiment 16 decision"}
The checkpoint audit, reconciled roofline, and negative-control tap screen all passed. **Tap A** unlocked Experiment 17, with fusion priorities set on `routed_moe`, `hc`, and `gdn`.
:::

## Experiment 17: DFlash 2 Width and Shortlists {#exp17 desc="Widths m=2..8, 8-bit, FR-Spec, oracle baseline."}

[**MoE union tax.** Extra unaccepted draft rows do not share weights for free on a sparse MoE: they pull extra experts from DRAM and slow every token that did pass.]{.aside}With Tap A locked, Experiment 17 asked three sequential questions before touching Metal kernels: how wide should the draft chain run, does an 8-bit drafter match bf16, and does `FR-Spec` vocabulary shortlisting pay off across Qwen4's 248,320-token head?

The width sweep tested m = 2, 4, 6, and 8 on the stock MLX path. On math reasoning, acceptance grew steadily from 1.93 (m = 2) to 3.43 (m = 4), 4.42 (m = 6), and 5.25 tokens/round (m = 8), while verification climbed from 28.96 to 42.10 ms (drafting from 4.10 to 5.63 ms). On chat prose, however, acceptance plateaued at 2.61 tokens/round (m = 6, verify 38.42 ms) and slipped to 2.34 at m = 8 (verify 42.34 ms), crashing chat throughput from **60.07 to 48.74 tok/s**. Primary pooled throughput therefore peaked at **m = 6 (75.14 tok/s)**, ahead of m = 4 (70.10) and m = 8 (73.33).

![Figure 1. Primary pooled throughput (four non-chat workloads, *T*~1~) vs chat prose across draft widths in Experiment 17. Width 6 peaks before the MoE union tax pulls width 8 down, especially on chat.](figures/qwen4-fig2-moe-and-width.pdf){#fig-qwen4-fig2-moe-and-width alt="DFlash 2 width sweep · Experiment 17 (tok/s)" layout="portrait" width="full"}

Two isolated pairwise A/B tests then separated drafter precision from shortlisting. Swapping the 790.3 MB bf16 drafter for the 539.2 MB 8-bit drafter yielded no net speed gain (73.70 → 73.60 tok/s, **0.995×**, 95% CI [0.943, 1.049]), so bf16 remained locked. Turning on `FR-Spec` shortlisting over the 248,320-token output head lifted primary decode from 73.69 to 76.39 tok/s (**+3.47%**, 1.035×, 95% CI [1.004, 1.066]).

### Calibrating the unmodified oracle baseline

[**Why calibrate stock-6?** Batched verification changes bf16 matmul tiling relative to single-token decode. Comparing against stock-6 instead of zero avoids mistaking benign rounding for kernel bugs.]{.aside}Experiment 17 also recorded the reference Tier 2 distribution for unmodified `stock-6` against clean-room `qwen4_oracle` across 5,632 positions: mean KL **0.01189**, margin > 0.50 flip rate **0.515%**, and greedy mismatch rate **5.10%**. Every later excess KL and flip-rate check in Experiment 19 subtracts this unmodified baseline rather than zero.

::: {.callout .verdict-pass title="Experiment 17 decision"}
Width **m = 6**, **bf16** drafter precision, and **`FR-Spec`** shortlisting were locked as `bf16-frspec-m6` (41.71 → 73.83 tok/s, 1.714× in the sweep), advancing to guarded confirmation and kernel fusion in Experiment 18.
:::

## Experiment 18: Confirmation and Metal Fusion {#exp18 desc="Confirm run, _qwen4_turbo fusion, O(1) rollback."}

[**ABBA controls.** Each 35-block stage runs A/B/B/A plus five A/A controls to cancel drift.]{.aside}Experiment 18 split verification into two guarded 35-block stages so algorithmic speculation gains and custom Metal kernel gains stayed strictly separated.

### Stage 1: Stock-path confirmation (`confirm`)

First, `confirm` paired `stock-m1` against `bf16-frspec-m6` on the unmodified MLX execution path (guarded, 38/38 parity tests passing, max A/A control noise 1.03%). Primary pooled decode rose from **43.43 to 76.95 tok/s** (**1.704×**, 95% CI [1.540, 1.906]; workload bootstrap [1.445, 2.227]). Math reached 115.26 tok/s (2.561×), short code 71.45 (1.577×), 4K code 61.56 (1.464×), 16K code 59.53 (1.427×), and chat 60.07 (1.320×).

### Stage 2: Zero-hook Metal fusion (`turbo`)

[**O(1) rollback.** Rewinds `GDN`, `QSA`, and `PLE` state in constant time without copying full KV caches.]{.aside}On the stock path, Python hook dispatch and separate `hc`, `gdn`, and `routed_moe` launches left significant M3 Max bandwidth unused. `_qwen4_turbo` (`turbo_model.py`) replaced the hooked forward pass with direct fused Metal primitives—`hc_inject_and_norm`, `gdn_conv_silu_qknorm`, `gated_delta_packed_hist`, `sparse_moe_fused`, concatenated `qmm8` projections, and a compiled `QSA` block selector—paired with constant-time rollback across `GDN`, `QSA`, and `PLE`.

Before timing, every fusion had to pass **42/42** GPU parity and rollback tests—including zero-ULP 40-layer parity checks at widths 6 and 8 and negative controls that deliberately corrupt `GDN` offset, skip `PLE` rollback, or skip `QSA` trimming.

With `FR-Spec` held off on both arms to isolate kernel speed alone, `turbo` lifted `bf16-m6` from **76.03 to 99.32 tok/s** (**1.295×**, 95% CI [1.209, 1.381]; workload bootstrap [1.239, 1.344]). Math hit 145.92 tok/s (1.360×) and short code cleared 100 at 101.60 (1.299×). Control noise hit **3.24%**—higher than `confirm` (1.03%)—which prompted explicit out-of-window thermal cooldowns in Experiment 19.

| Stage | Ref arm | Candidate | Ref | Cand | Geo-mean (CI95) | Noise |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Exp 18 `confirm` | `stock-m1` | `bf16-frspec-m6` | 43.43 | 76.95 | 1.704× [1.540, 1.906] | 1.03% |
| Exp 18 `turbo` | `bf16-m6` | `turbo-bf16-m6` | 76.03 | 99.32 | 1.295× [1.209, 1.381] | 3.24% |
| Exp 19 `champion` | `stock-m1` | `turbo-bf16-frspec-m6` | **42.61** | **98.34** | **2.233× [2.038, 2.468]** | **0.256%** |

: Table 2. Staged progression across all three guarded 35/35 ABBA runs (5 A/A controls, primary pool n = 20 at *T*~1~, tok/s). `turbo` held `FR-Spec` off. {#tbl-stages layout="full"}

| Workload (Exp 18) | Confirm (stock → cand) | Turbo (base → fused) |
| :--- | ---: | ---: |
| Math reasoning (512) | 44.96 → 115.26 (2.561×) | 107.38 → 145.92 (1.360×) |
| Short code (512) | 45.24 → 71.45 (1.577×) | 78.28 → 101.60 (1.299×) |
| Long code (4,096) | 41.89 → 61.56 (1.464×) | 60.71 → 73.69 (1.216×) |
| Long code (16,384) | 41.64 → 59.53 (1.427×) | 57.76 → 76.05 (1.311×) |
| Chat prose (512, sep.) | 45.39 → 60.07 (1.320×) | 58.35 → 77.85 (1.336×) |
| **Primary pooled (n = 20)** | **43.43 → 76.95 (1.704×)** | **76.03 → 99.32 (1.295×)** |

: Table 3. Per-workload Experiment 18 `confirm` and `turbo` means (`comparison.json`, *T*~1~). {#tbl-e18-pw layout="full"}

::: {.callout .verdict-pass title="Experiment 18 decision"}
Both speculation (`confirm`, 1.704×) and zero-hook Metal fusion (`turbo`, 1.295×) cleared the +3% threshold independently with passing GPU parity. Experiment 19 stacked both, added thermal cooldowns, tested remaining ablations, scaled to 32K, and ran the full four-tier quality contract.
:::

## Experiment 19: Ablations, 32K Scaling, and Quality {#exp19 desc="Ablations, 32K, 2.233× champion, QA, raw probe."}

Experiment 19 closed the Qwen4 track across five strictly guarded sequential stages—every stage exited with `guard.json` `ok: true` and zero violations.

### Stage 1: Ablations — two Inkling wins rejected

[**Promotion rule.** Each 9-block probe required geo-mean ≥ 1.03× and CI95 lower > 1.00×.]{.aside}Two optimizations that helped Inkling-2-Mini were tested directly on top of `turbo-bf16-frspec-m6`: the 8-bit quantized drafter and `DynamicCut` branch pruning. Both probes ran nine counterbalanced blocks and are summarized alongside the four-slot prefill hygiene comparison in Table 4.

| Probe | Comparison | Blocks | Ref | Cand | Ratio | 95% CI | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Drafter precision | `bf16` vs `8-bit` | 9 | 93.50 tok/s | 92.30 tok/s | 0.989× | [0.947, 1.038] | [✗ Reject]{.verdict-fail} |
| `DynamicCut` | off vs on | 9 | 83.27 tok/s | 81.84 tok/s | 0.983× | [0.944, 1.019] | [✗ Reject]{.verdict-fail} |
| Hygiene (16K) | legacy vs step=4096 | 4 slots | 14.35 s | 14.37 s | 0.999× | — | Flat |
| Hygiene (32K) | legacy vs step=4096 | 4 slots | 29.70 s | 29.41 s | 1.010× | — | Flat |

: Table 4. Experiment 19 ablations (`ablations.json`) and Stage 2 prefill hygiene A/B (`scaling.json`). Both `8-bit` and `DynamicCut` fell slightly below parity and were excluded from the champion. {#tbl-rejected layout="full"}

::: {.callout .verdict-fail title="Reject 8-bit drafter and DynamicCut"}
The 8-bit drafter ([0.989×]{.loss}) gave back the small memory saving to dequantization and lost acceptance. `DynamicCut` ([0.983×]{.loss}) had worked on Inkling's wider 8-row sampled tree, where low-score side branches waste expert visits; on Qwen4's tighter 6-token chain, pruning frequently cut continuations that the target would have accepted, ending rounds early. Both were dropped; **`turbo-bf16-frspec-m6`** locked as champion.
:::

### Stage 2: Prefill hygiene and 512–32,768 context scaling

[**Suffix fix.** An initial scaling sweep sliced off the 77-token closing suffix at 512 and 8K, causing premature stops. Preserving that suffix yielded full 128-token decodes at all five lengths.]{.aside}Before scaling decode, a four-slot A/B checked prefill hygiene (`kv_cache.step = 4096`, `idx_cache.step = 4096`, and tail-2047 tap trimming): TTFT was throughput-neutral at 16K (14.35 → 14.37 s, 0.999×) and 32K (29.70 → 29.41 s, 1.010×), so hygiene stays purely for bounded scratch memory.

With full 128-token decodes verified across all five contexts (GPU clocks 1330–1376 MHz), `scaling` compared `stock-m1` against `turbo-bf16-frspec-m6` from 512 to 32,768 tokens.

![Figure 2. Decode throughput from 512 to 32,768 tokens at *T*~1~ (seed 42). Sustained 1.65× to 2.42× advantage across a 64× context span.](figures/qwen4-fig3-context-scaling.pdf){#fig-qwen4-fig3-context-scaling alt="Context scaling · T=1, seed 42 (tok/s)" layout="portrait" width="full"}

| Context | Stock *T*~1~ | Champ *T*~1~ | Ratio | Champ *T*~0~ | Draft / Ver (ms) | E/rd | TTFT (s) | Peak GB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 44.29 | 107.37 | 2.42× | 145.18 | 4.36 / 27.58 | 3.43 | 0.46 | 45.47 |
| 4,096 | 38.27 | 64.14 | 1.68× | 72.85 | 4.53 / 29.16 | 2.49 | 3.36 | 45.33 |
| 8,192 | 37.63 | 67.01 | 1.78× | 69.73 | 5.04 / 31.50 | 2.95 | 7.00 | 45.62 |
| 16,384 | 37.37 | 61.66 | 1.65× | 62.89 | 5.01 / 31.58 | 2.70 | 14.43 | 45.71 |
| 32,768 | 36.63 | 62.07 | 1.69× | 52.41 | 5.02 / 32.01 | 2.70 | 29.85 | 45.79 |

: Table 5. Experiment 19 context scaling (`scaling.json`, seed 42). Draft/verify medians and emitted tokens/round (`E/rd`) come from *T*~1~ champion runs. Greedy 512 reaches 145.18 tok/s (3.26× vs 44.48 stock). {#tbl-scaling layout="full"}

The architectural payoff of 3:1 `GDN` + sparse `QSA` shows starkly in Table 5. Across a 64× jump in prompt length, primary GPU memory grew by only **0.46 GB** (overall range 45.31–45.85 GB), and median verify time crept from 27.58 ms to just 32.01 ms. The step down from 512 (107.37 tok/s, 3.43 tokens/round) to 4K (64.14, 2.49) reflects lower acceptance on long code review rather than KV bandwidth saturation; from 4K to 32K, decode holds nearly flat at 62.07 tok/s.

### Stage 3: Stacked champion (35/35 ABBA)

Adding out-of-window cooldowns between retries and blocks cut A/A control noise from 3.24% in Experiment 18 `turbo` down to **0.256%** (a 12× reduction). Passing 42/42 GPU parity tests, `turbo-bf16-frspec-m6` lifted primary pooled decode from **42.61 to 98.34 tok/s** (**2.233×**, 95% CI [2.038, 2.468]; workload bootstrap [1.885, 2.816]; all five workloads n = 25: 2.149×, CI [1.987, 2.346]).

![Figure 3. Per-workload decode throughput in Experiment 19 `champion` (35/35 ABBA, *T*~1~). Math reaches 141.69 tok/s; short code nears 100 tok/s. Dashed rule marks 100 tok/s.](figures/qwen4-fig1-progression.pdf){#fig-qwen4-fig1-progression alt="Experiment 19 champion · 35/35 ABBA (tok/s)" layout="portrait" width="full"}

### Stages 4 & 5: Four-tier quality contract and the 5-seed raw probe

[**Unmodified record.** `quality.json` retains `all_tiers_passed = false` due to the secondary `raw (n=5)` CI lower bound (+0.0540). We never loosened a threshold; we ran a larger probe instead.]{.aside}Stage 4 evaluated `turbo-bf16-frspec-m6` across all four quality tiers. Tier 2 compared 5,632 positions against `qwen4_oracle` minus Exp 17 `stock-6`: pooled PPL +0.002% (spans 512: −0.113%, 4K: +0.159%, 16K: −0.564%), excess KL +0.00092 (spans: +0.00444, +0.00058, +0.00049), and excess flip>0.50 −0.00053. Tier 3 core passed with greedy mismatch 1.54% (vs 5.10% baseline) and flip>0.50 0.05% (vs 0.51%). Tier 4 matched visible math exactly (208 = 208 at 145.98 vs 44.51 tok/s, 3.28×) and scored 29 → 28 on 36 visible items (−2.8 pp, McNemar two-sided p = 1.0, one-sided p = 0.5), with one discordant coding item (`mbppplus_462`, reversed subset ordering).

| Tier | Check | Measured result | Status |
| :--- | :--- | :--- | :---: |
| Tier 1 | GPU parity & negative controls | 42/42 tests passed | [✓ Pass]{.verdict-pass} |
| Tier 2 | 5,632 pos. vs oracle (`stock-6` cal.) | PPL +0.002%, ex. KL +0.00092, flip −0.00053 | [✓ Pass]{.verdict-pass} |
| Tier 3 (core) | Primary NLL (n = 25) | −0.0267, [−0.0860, +0.0295]; mis. 1.54% | [✓ Pass]{.verdict-pass} |
| Tier 3 (sec.) | Unrestricted `raw` (n = 5 → 25) | n=5 lo +0.0540; n=25 +0.0754, [−0.0436, +0.1957] | [Caveat]{.caveat} |
| Tier 4 | Math + 36-item QA | 208=208 (3.28×); QA 29→28 (p=1.0) | [✓ Pass]{.verdict-pass} |

: Table 6. Experiment 19 four-tier checks (`quality.json`, `raw_probe.json`). Tier 4: knowledge 8/8 → 8/8, math 8/8 → 8/8, instruction 6/8 → 6/8, coding 7/8 → 6/8 (`mbppplus_462`), long ctx 0/4 → 0/4. {#tbl-quality layout="full"}

In `quality.json`, secondary `raw` (`T=1, top_p=1, top_k=0`, n=5) hit mean +0.3464 (CI low [+0.0540]{.loss}, above 0.05); Stage 5 ran a 5-seed `raw_probe` (n=25, `raw_probe.json`).

![Figure 4. Paired excess NLL across 25 unrestricted pairs (`qwen4_oracle`); only `long_code-4096` shifts positive.](figures/qwen4-fig4-raw-probe.pdf){#fig-qwen4-fig4-raw-probe alt="Raw verification probe · excess NLL (n=25, T=1, top_p=1)" layout="portrait" width="full"}

::: {.callout .caveat title="Unrestricted sampling diagnosis (Stage 5)"}
Over 25 pairs: NLL 0.5867→0.6621, excess +0.0754 (CI [−0.0436, +0.1957]): **null-consistent** (`raw_null_consistent = true`), above +0.05 (`raw_non_inferior = false`). Four workloads sat near zero (`short_code-512` −0.0698, `math_reasoning-512` +0.0021, `chat_prose-512` +0.0055, `long_code-16384` +0.0277); only `long_code-4096` shifted up 5/5 ([+0.4114]{.loss}, CI [+0.1878, +0.7044]) because `stock-m1` opened `bench_projections.py` (4/5) while champion opened `block_yield.py` (5/5). Greedy matched; primary mixed cleanly.
:::

## Transfer Ledger and Measurement Discipline {#transfer desc="Inkling transfer matrix and hardware guards."}

[**Hardware guard.** `gpu_guard.py` (5% idle), `runner.py` (2% drift), and `hw_telemetry`.]{.aside}Table 7 compares what carried over from the 21 GB Inkling-2-Mini series versus what changed on the 43 GB hybrid MoE under AC power and clock telemetry.

| Technique | Inkling-2-Mini (21 GB, looped) | Qwen4-35B-A3B (43 GB, hybrid MoE) |
| :--- | :--- | :--- |
| DFlash 2 + Tap screen | Transferred directly | Required `P1` tap screen (Tap A won) |
| Zero-hook Metal fusion | Core win (Turbo v1–v3) | Core win (1.295× isolated; 2.233× stacked) |
| `FR-Spec` shortlisting | Promoted (49K empirical) | Promoted (+3.47% in Exp 17) |
| 8-bit drafter | Explored alongside `lm_head` | [✗ Rejected]{.verdict-fail} (0.989×) |
| `DynamicCut` pruning | Promoted in Turbo v3 (*T*~1~) | [✗ Rejected]{.verdict-fail} (0.983×) |
| Long-context memory | Linear KV growth (opt-in KV8) | Flat 45.31–45.85 GB to 32K via 3:1 `GDN` |
| 4-tier + oracle contract | Caught NVFP4 & `k_proj` flips | Caught `raw n=5` variance & `mbppplus_462` |

: Table 7. Inkling-2-Mini (Series 1) vs Qwen4-35B-A3B (Experiments 16–19). {#tbl-transfer layout="full"}

Aggregate inputs, guard verdicts, and SHA-256 hashes for all 21 source files appear in the [evidence index](https://shriramsunder.com/papers/qwen4-evidence.html) (`experiments/16-*` to `experiments/19-*`).

::: {.pagebreak}
:::

## Appendix A: Technical Glossary {#glossary .unnumbered}

### Gated DeltaNet (`GDN`) {#gloss-gdn}

A linear-attention recurrence occupying 30 of Qwen4's 40 layers. Fixed-size recurrent state keeps memory flat as prompt length scales 64×.

### Sparse Attention (`QSA`) {#gloss-qsa}

Every fourth layer uses sparse block-selected attention with a compact key/value cache (`kv_cache.step = 4096` under prefill hygiene).

### Per-Layer Embeddings (`PLE`) {#gloss-ple}

An n-gram lookup embedding applied at layer 2 requiring exact rollback on rejected speculative tokens, verified by negative controls.

### Hyper-Connections (`HC=4`) {#gloss-hc}

Four parallel residual streams mixed and normalized around each block; fused into `hc_inject_and_norm` inside `_qwen4_turbo`.

### Tap A, DFlash 2, and `FR-Spec` {#gloss-tapa}

Tap A supplies aligned target features to the DFlash 2 drafter; `FR-Spec` restricts the drafter's head to frequent tokens while the target keeps the full 248,320 vocabulary.

### Clean-Room Oracle & Counterbalanced ABBA {#gloss-oracle}

`qwen4_oracle` scores candidate probabilities independently in float32. `A/B/B/A` block ordering cancels linear thermal drift across 35 paired blocks.

::: {.pagebreak}
:::

## Appendix B: Evidence Ledger {#appendix-b .unnumbered}

| Exp | Run record | Guard / Parity | Role |
| :--- | :--- | :--- | :--- |
| 16 | `exp16_summary.json` | Audit ok, 34/34 T1 | Roofline `P0` + tap `P1` |
| 17 | `exp17_summary.json` | Tier 1 pass | Width m=2..8 + `FR-Spec` |
| 18 | `20261219T094547Z-confirm` | Ok, 38/38 | Stock `bf16-frspec-m6` |
| 18 | `20261219T103928Z-turbo` | Ok, 42/42 | Isolated Turbo (no `FR-Spec`) |
| 19 | `20261220T110141Z-ablations` | Guard ok | Rejects 8-bit & `DynamicCut` |
| 19 | `20261220T113610Z-scaling` | Guard ok | Hygiene + 512–32K scaling |
| 19 | `20261220T114814Z-champion` | Ok, 42/42 | Stacked 35/35 ABBA |
| 19 | `20261220T123023Z-quality` | Ok, 42/42 | Unmodified 4-tier QA |
| 19 | `20261220T155451Z-raw_probe` | Guard ok | 5-seed `raw` probe (n=25) |

: Table B.1. Canonical run records locked by SHA-256 in `publication.lock.json`. {#tbl-b1 layout="full"}

| Workload (Exp 19) | Stock *T*~1~ | Champ *T*~1~ | Geo-mean | 95% CI |
| :--- | ---: | ---: | ---: | ---: |
| Math reasoning (512) | 44.29 | 141.69 | 3.199× | [3.153, 3.257] |
| Short code (512) | 44.19 | 96.92 | 2.188× | [2.054, 2.328] |
| Long code (4,096) | 41.25 | 79.29 | 1.921× | [1.849, 1.984] |
| Long code (16,384) | 40.71 | 75.45 | 1.851× | [1.785, 1.941] |
| Chat prose (512, separate) | 44.99 | 82.96 | 1.842× | [1.775, 1.912] |
| **Primary pooled (n = 20)** | **42.61** | **98.34** | **2.233×** | **[2.038, 2.468]** |

: Table B.2. Exp 19 `champion` breakdown (`comparison.json`, tok/s). {#tbl-b2 layout="full"}
