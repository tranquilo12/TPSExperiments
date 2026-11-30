---
title: "Turbo v2/v3, D-Cut, and 16k Scaling on Metal"
subtitle: "Experiment 11: Pushing Inkling-2-Mini to 113.05 tok/s, Characterizing 16,384-Token Contexts, and Bounding the 400 GB/s Wall"
eyebrow: "Part II · Apple Silicon Inference"
author: "Shriram Sunder"
date: "November 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Chasing 100 TPS on Metal — Part II"
palette: riso
paper: letter
contents: false
tables: flow
---

[Part II continues directly from Candidate C (`qvgo8`) in Part I, evaluated under counterbalanced paired protocols on a 128 GB Apple M3 Max (`mlx 0.32.5`).]{.aside}[Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/) established that kernel fusion, GPU sampled tree verification, and precision-gated `qvgo8` lifted single-stream Inkling-2-Mini decode on Apple M3 Max from `29.8 / 26.5 tok/s` in Unsloth `llama.cpp` `b12629` to `106.0 / 92.5 tok/s`. Yet that `40.4 ms/round` engine remained at roughly half the M3 Max's `400 GB/s` theoretical specification (`~204 tok/s` zero-overhead ceiling), left tail draft rows unpruned inside wide `M = 8` target batches, and had not been stress-tested across long `16,384`-token contexts.

Experiment 11 evaluates four engineering veins (Veins 1–4) under strict paired controls and probability-preservation checks. Three veins shipped cleanly into **Turbo v3** (`113.05 tok/s` greedy, `105.60 tok/s` sampled — **`+7.5% / +16.3%`** over the Candidate C chat-template anchor), while four hardware-plausible branches were rejected on silicon. Vein 4 isolates context growth out to `16,384` tokens (`+2.71 ms` across a 64× span), ships opt-in Global `KV8` (`-31%` KV RAM at `16k`), quantifies opt-in Layer 20–23 `NVFP4` (`120.81 / 106.87 tok/s`), and recalibrates the practical engine ceiling to **`~130–145 tok/s`**. Plain-language definitions of technical terms link to the [Appendix](#glossary).

## Paired Roadmap Across Turbo v2 and Turbo v3 {#roadmap desc="Paired counterbalanced evaluation of Turbo v2 and live Turbo v3 across four chat-template workloads"}

[Paired A/B/B/A blocks at `T=0` and 5 fixed seeds `[42, 137, 999, 2025, 7777]` at `T=1` cancel thermal and OS background drift between runs.]{.aside}To avoid subtle run-order bias on long thermal sweeps, Experiment 11 measured every milestone using alternating [`A/B/B/A` counterbalanced blocks](#gloss-counterbalanced-ab) at greedy `T = 0.0` (`2` blocks × `2` runs) and `5` fixed seeds at sampled `T = 1.0` across the standardized 256-token chat-template suite (`short_code`, `long_code` [`6,214` prompt tokens with template], `math_reasoning`, `chat_prose`).

![Figure 1. Directed optimization graph across Experiment 11 (Veins 1–4), four silicon-rejected branches, opt-in precisions, and the recalibrated ~130–145 tok/s ceiling vs. the 204 tok/s 400 GB/s silicon wall.](figures/part2-fig1-roadmap-spine.pdf){#fig-roadmap alt="Directed optimization roadmap starting from Stock mlx-vlm through Candidate C, Turbo v2, live Turbo v3 (113.05/105.60 tok/s), Veins 1-3, four rejected branches, opt-in KV8/NVFP4, and the 204 tok/s 400 GB/s wall." layout="portrait" width="full" maxh="0.72"}

Across two sequential paired evaluations (`bench_m3max_final.py` comparing Candidate C vs. Turbo v2; `bench_m3max_turbo3.py` comparing Turbo v2 vs. Turbo v3), both releases improved mean throughput at both temperatures while cutting mean verification round time from `40.23 ms` (Candidate C) down to `35.84 ms` (Turbo v2) and `34.75–35.48 ms` (Turbo v3):

| Paired Run & Comparison | Regime | Mean (`tok/s`) | Short | Long | Math | Chat | `ms/rd` | Greedy Match (`short/long/math/chat`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Nov 28 · Cand C (Anchor)** | `T=0` | 105.21 | 102.50 | 96.99 | 132.50 | 88.85 | 40.23 | Reference |
| **Nov 28 · Turbo v2** (`+6.62%`) | `T=0` | 112.17 | 110.94 | 107.17 | 140.95 | 89.62 | 35.84 | `256 / 193 / 256 / 165` |
| **Nov 28 · Cand C (Anchor)** | `T=1` | 90.81 | 83.35 | 83.45 | 131.82 | 64.64 | 40.95 | 5 seeds (`42, 137, 999, 2025, 7777`) |
| **Nov 28 · Turbo v2** (`+12.07%`) | `T=1` | 101.77 | 94.21 | 99.24 | 137.86 | 75.78 | 37.09 | `chi-sq` & NLL lossless |
| **Nov 29 · Turbo v2 (Paired)** | `T=0` | 107.84 | 104.93 | 102.23 | 138.62 | 85.57 | 35.80 | Paired reference for v3 |
| **Nov 29 · Turbo v3 (Live, `+4.83%`)** | `T=0` | **113.05** | **109.31** | **104.06** | **145.01** | **93.82** | **35.48** | **`182 / 126 / 256 / 256`** |
| **Nov 29 · Turbo v2 (Paired)** | `T=1` | 101.38 | 89.00 | 91.55 | 143.33 | 81.62 | 36.77 | 5 seeds (`42, 137, 999, 2025, 7777`) |
| **Nov 29 · Turbo v3 (Live, `+4.16%`)** | `T=1` | **105.60** | **90.87** | **101.72** | **142.44** | **87.37** | **34.75** | **`chi-sq = 26.5` (lossless)** |

: Table 1. Counterbalanced paired benchmarks on Apple M3 Max across Turbo v2 and live Turbo v3 (`bench_m3max_final.py` and `bench_m3max_turbo3.py`, `256` output tokens, chat-template prompts). {#tbl-paired layout="full"}

Cumulative gains from Candidate C (`105.21 / 90.81`) to live Turbo v3 (`113.05 / 105.60`) reach **`+7.5%`** greedy (`+7.84 tok/s`) and **`+16.3%`** sampled (`+14.79 tok/s`). Notably, live Turbo v3 drove its largest gains on the hardest workloads: **`chat_prose` `T = 0.0` jumped `+9.63%`** (`85.57 → 93.82 tok/s`), **`chat_prose` `T = 1.0` jumped `+7.04%`** (`81.62 → 87.37 tok/s`), and **`long_code` `T = 1.0` rose `+11.11%`** (`91.55 → 101.72 tok/s`). Note that `bench_m3max_turbo3.py` measured the same Turbo v2 binary slightly slower at `T = 0.0` (`107.84`) than Nov 28 (`112.17`) due to session-to-session variance; every reported gain is anchored strictly within its counterbalanced A/B/B/A pair.

## Veins 1 and 2: Vocabulary Shrinkage, `MegaMoE v3`, and Fusions {#veins-1-2 desc="FR-Spec 65k draft head, Metal tree construction, MegaMoE v3 dynamic row counts, and non-MoE fusions"}

Before tackling speculative tree pruning, Turbo v3 eliminated two structural bottlenecks exposed inside Turbo v2's `~35.8 ms/round` budget:

1. **Vein 1 (`FR-Spec` 65k Shortlist + Native Metal Tree Builder):** In Turbo v2, the compact DFlash 2 drafter projected logits over the full `200,000`-token vocabulary (`1.60 ms`), despite draft acceptances clustering overwhelmingly within frequent tokens. Restricting the draft projection head via [`FR-Spec`](#gloss-dspark-dflash) to a `65k` shortlist cut draft-head time from **`1.60 ms → 0.69 ms`** (`2.3×`), while shifting sampled-tree assembly and without-replacement candidate bookkeeping into Metal accelerated tree construction **`2.7–5.2×`**, saving **`-1.46 ms/round`** across the round loop.
2. **Vein 2 (`MegaMoE v3` Variable Rows + Non-MoE Fusions):** Earlier `MegaMoE` kernels padded execution grids around fixed batch sizes (`M = 1, 4, 8`). `MegaMoE v3` dispatches dynamically across active row counts `rows 1..16` (saving `-3.15 ms` at `W = 12` relative to padded dispatch) with [`max_abs = 0.0`](#gloss-chi-squared) kernel parity across verified shapes (`W8_act4` and `W12_act6`). Paired with residual, loop-controller, and strided normalization fusions, Vein 2 provided the zero-overhead variable-width execution substrate needed by Vein 3's dynamic row pruning.

## Vein 3: Depth-Aware D-Cut and Zero-Sync GPU Masking {#vein-3 desc="Width-latency ladder across M=1..8, depth-aware D-Cut probability pruning, and avoidance of host sync stalls"}

[In Mixture-of-Experts models, active MoE cost scales almost linearly with candidate width `M` because extra rows pull additional distinct experts per visit.]{.aside}Why prune speculative draft rows dynamically when verification executes in parallel? Telemetry from `dcut_telemetry_0325.json` (`ctx = 128`) resolves this directly (Figure 2A). Unlike dense transformers where verification batching is nearly free, Inkling-2-Mini's 128-expert `MoE48` stack scales verification latency linearly across width `M = 1..8`: total verify time climbs from **`17.78 ms` (`M=1`) to `28.75 ms` (`M=8`)**, driven directly by `moe48_extrouter` (**`7.51 → 21.33 ms`**, `+13.82 ms`), even while [`lm_head`](#gloss-lm-head) stays flat (`1.61 → 1.63 ms`). Verifying low-probability tail draft rows pays real MoE weight bandwidth on every loop visit.

![Figure 2. M3 Max target width-latency ladder across M=1..8 (A) showing linear MoE48 growth versus flat lm_head, paired with D-Cut threshold sweeps (B) demonstrating why zero-sync GPU row masking beats host truncation.](figures/part2-fig2-dcut-ladder.pdf){#fig-dcut alt="Two-panel plot from dcut_telemetry_0325.json showing verify time rising from 17.78 ms (M=1) to 28.75 ms (M=8) alongside D-Cut threshold sweeps where GPU row masking outperforms host truncation across T=0 and T=1." layout="portrait" width="full"}

Under standard tree verification, deeper tree positions on ambiguous prompts (`chat_prose`) frequently fail verification while still occupying rows `5–8`. Because [`D-Cut`](#gloss-d-cut) predicts node acceptance strongly (`ROC AUC = 0.9055` at `T = 0.0` and `0.8863` at `T = 1.0`), nodes whose draft score falls below depth-scaled threshold `tau(d)` can be dropped before the target model touches them.

Crucially, *how* those rows are dropped determines whether D-Cut wins or stalls (Figure 2B):

- **Host-side truncation (`dashed curves`) stalls the pipeline:** Copying active counts back to Python so the CPU builds a ragged verify shape introduces a [host–device synchronization stall](#gloss-host-sync) between drafting and verification, flattening or reversing gains (`T = 1.0` peaks near `106.9` and drops to `103.9 tok/s` at `tau = 0.4`).
- **Zero-sync GPU row masking (`solid curves`) wins cleanly:** Using `MegaMoE v3`'s GPU-resident active mask keeps scheduling inside the Metal command queue, eliminating host syncs and driving simulated throughput up monotonically into the calibrated operating points: **`T = 0.0 tau = 0.20`** and **`T = 1.0 tau = 0.08, gamma = 1.35`**.

In end-to-end live Turbo v3 benchmarks, Vein 3 delivered the largest single workload jumps of Experiment 11 (`chat_prose` `+9.63%` at `T = 0.0`; `+7.04%` at `T = 1.0`) with verified zero bias (`chi-squared = 26.5`). Note that because greedy tie-breaks remain unconstrained on non-identical verification rows, greedy exact-match prefixes vs. Turbo v2 span `182` (`short`), `126` (`long`), `256` (`math`), and `256` (`chat`) tokens with full semantic equivalence.

## Silicon-Rejected Branches in Experiment 11 {#rejected desc="Four plausible optimizations rejected by silicon measurement"}

[Measuring kernel changes against M3 Max hardware timing saved complexity that looked favorable in analytical bandwidth models.]{.aside}Four intuitive Experiment 11 branches were benchmarked on M3 Max and rejected outright (Table 2):

| Rejected Branch | Hypothesis | Measured Effect | Hardware Root Cause | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Wide trees (`W=10–12`, `T=0 & T=1`)** | Larger trees lift token yield/round | `+11.2%` cost `>` `+5.9%` acc gain | Linear MoE + row scaling favors `W=8` optimum | ✗ Reject |
| **`FP4` LUT / `BLOCK=512` / ping-pong L2** | Higher tile density or dual buffers | **`+1.2 to +3.3 ms` slower** | Constant-table stall, register spill, L2 thrashing | ✗ Reject |
| **Smart lookup copy (`min_n=8`, `W<=16`)** | Bypass drafter on n-gram matches | **`-1.7 to -16.5 tok/s` regression** | DFlash 2 already yields `5.82` accepted tokens/rd | ✗ Reject |
| **Per-thread KV8 `V`-dequant** | Dequantize 8-bit values inline/thread | **`+2.1 ms` slower at `16k`** | Lost cooperative `kstage + vstage` vector staging | ✗ Reject |

: Table 2. Four silicon-rejected Experiment 11 branches measured on Apple M3 Max. {#tbl-rejected-exp11 layout="full"}

## Vein 4: `16k` Context Scaling, Opt-In Precisions, and Silicon Ceilings {#vein-4 desc="256 to 16,384 context scaling, opt-in Global KV8 (-31% RAM), opt-in MXFP8->NVFP4 (120.8 tok/s), and the 400 GB/s wall"}

[Architectural window caps bound `40` of `48` target visits at `1,024` tokens, making `16k` verification nearly latency-invariant.]{.aside}Speculative decoding at short prompts leaves open whether verification latency collapses under multi-thousand-token histories. Sweeping width-8 verification (`48` visits) across a `64×` span from `256` to `16,384` context tokens (`Figure 3` and `Table 3`) revealed remarkable flatness: **verify latency grows by only `+2.71 ms` (`37.27 → 39.98 ms`, `+7.3%`)**. Only `8` global attention layers grow past `1,024` tokens (`+32 MB` per `1,000` tokens), whereas all `40` sliding target layers cap permanently at `1,024` tokens (`160 MB`) and all `5` DFlash 2 drafter layers cap at `2,048` tokens.

![Figure 3. Context-length scaling from 256 to 16,384 tokens (M=8, 48 visits) comparing BF16 and Global-layer KV8 on verify latency (A, +2.7 ms across 64x span) and KV cache memory (B, -31% at 16k).](figures/part2-fig3-context-scaling.pdf){#fig-ctx alt="Two-panel plot across 256 to 16,384 tokens: Panel A shows BF16 latency rising only from 37.27 to 39.98 ms (+2.71 ms) and KV8 adding just +0.65 ms at 16k; Panel B shows KV8 reducing KV memory from 800 to 552 MB (-31%)." layout="portrait" width="full"}

| Context | BF16 `ms` | BF16 KV | KV8 `ms` | KV8 RAM | `KL` (`KV8`) | Architectural Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `256` tok | 37.27 | 96 MB | 36.46 | 84 MB | 0.0042 | Baseline window; all `48` visits below sliding cap |
| `1,024` tok | 37.41 | 240 MB | 37.73 | 217 MB | 0.0071 | All `40` target sliding visits hit permanent `1k` cap |
| `4,096` tok | 37.65 | 416 MB | 37.66 | 348 MB | 0.0166 | `5` DFlash 2 layers capped at `2,048`; only `8` global grow |
| `8,192` tok | 38.73 | 544 MB | 38.86 | 416 MB | 0.0285 | `-128 MB` RAM (`-24%`), `100%` top-1, `+0.13 ms` |
| **`16,384` tok** | **39.98** | **800 MB** | **40.63** | **552 MB** | **0.0227** | **`64×` span adds `+2.71 ms`; `KV8` saves `248 MB` (`-31%`)** |

: Table 3. Context-length scaling (`256 → 16,384` tokens, `M=8`, `48` layer visits) comparing `bf16` KV cache against opt-in Global-layer `KV8` (`--kv-bits 8`). {#tbl-ctx layout="full"}

### Opt-In Vein 4b (`--kv-bits 8`) and Vein 4c (`MXFP8 → NVFP4`)

Two specialized modes remain opt-in outside the default lossless profile so long-context efficiency and maximum speed remain explicit user choices:

- **Vein 4b · Global-Layer `KV8` (`--kv-bits 8`):** Quantizing only the `8` global attention layers' KV caches using cooperative `kstage + vstage` Metal staging cuts `16k` KV memory from `800 MB` down to **`552 MB` (`-248 MB`, `-31%`)** at `+0.65 ms` verify cost (`40.63 ms`), with `0.0` kernel parity, `100%` top-1 agreement, and `KL = 0.0227` at `16,384` tokens.
- **Vein 4c · Opt-In `MXFP8 → NVFP4` (`L20–23`):** With `MLX_DSPARK_INKLING_MXFP8_TO_NVFP4=1` (OFF by default), re-quantizing layers `20–23` from [`MXFP8` to `NVFP4`](#gloss-fp4-fp8) cuts round latency `-1.5 ms/rd`, lifting raw non-chat decode **`118.54 → 120.81 tok/s` (`T = 0.0`)** and **`104.32 → 106.87 tok/s` (`T = 1.0`)** (`KL = 0.00047`, `99.4%` top-1 preservation).

### Where the Remaining Headroom Sits: `~130–145` Practical vs. `~204 tok/s` Wall

Accounting for the fixed active byte volume per verification round (`8.05 GB` moved across weights, routed experts, and `lm_head` at nominal `400 GB/s`) puts the zero-overhead silicon bandwidth limit at `20.1 ms/round` (**`~204 tok/s`**). Live Turbo v3 (`113.05 tok/s`) captures **`55.4%`** of that theoretical wall, and opt-in `NVFP4` (`120.81 tok/s`) reaches **`59.2%`**. Once Vein 2 and Vein 3 eliminated padding waste and dynamic host stalls, M3 Max's empirical engine overhead places the **recalibrated practical ceiling at `~130–145 tok/s`**. Crossing further beyond `120 tok/s` on M3 Max now depends either on a higher-acceptance speculative drafter (`>6` tokens/round at similar latency) or compressing `34.7–35.5 ms/round` verification down toward `~28 ms/round`.

## Appendix: Technical Glossary {#glossary desc="Plain-language technical glossary for Part II"}

### Model Architecture and Precision

#### `bf16` (BFloat16) Reference {#gloss-bf16}

A 16-bit floating-point format pairing `8` exponent bits with `7` mantissa bits. Serves as the baseline activation and `k_proj` representation across Parts I and II.

#### `MXFP8` and `NVFP4` Microscaled Formats {#gloss-fp4-fp8}

Microscaled 8-bit (`MXFP8`) and 4-bit (`NVFP4`) floating-point formats storing compact exponent-scaled weight blocks (`L20–23` opt-in Vein 4c). Halving late-layer bytes trims `1.5 ms/round` (`KL = 0.00047`, `99.4%` top-1 preservation).

#### KV Cache Quantization (`KV8`) {#gloss-kv-cache}

Compressing cached Key and Value attention vectors in the `8` non-sliding global layers down to 8-bit (`--kv-bits 8`) shrinks `16,384`-token KV cache memory from `800 MB` to `552 MB` (`-31%`) while holding top-1 token identity at `100%`.

#### Mixture-of-Experts (`MoE48`) and `lm_head` {#gloss-lm-head}

Inkling-2-Mini traverses `48` looped layer visits (`MoE48`, routing `top_k = 8` of `128` experts per visit) before projecting to `200,000` vocabulary logits (`lm_head`). `MoE48` verify time grows linearly (`7.51 → 21.33 ms`) with width `M=1..8`, whereas `lm_head` stays flat (`1.61 → 1.63 ms`).

### Speculative Decoding and Draft Trees

#### `FR-Spec` Shortlist and Metal Tree Builder {#gloss-dspark-dflash}

Frequency-Ranked Speculation (`FR-Spec`, `65k` shortlist) restricts draft logits to frequent tokens (`1.60 → 0.69 ms`), while Metal assembly speeds tree building `2.7–5.2×`.

#### Depth-Aware `D-Cut` (`tau(d)` and `gamma`) {#gloss-d-cut}

Pruning policy masking draft nodes below depth-scaled confidence threshold `tau(d)` (`T=0`: `tau = 0.20`; `T=1`: `tau = 0.08, gamma = 1.35`) before triggering `MoE48` verify rows.

#### Receiver Operating Characteristic (`AUC`) {#gloss-auc}

Probability-ranking accuracy metric (`0.5` = random, `1.0` = perfect) measuring how well D-Cut predicts accepted nodes (`0.9055` at `T=0.0`, `0.8863` at `T=1.0`).

### Apple Silicon and Metal Systems Engineering

#### Host–Device Synchronization Stall {#gloss-host-sync}

Idle bubble caused when Python reads pruned array lengths back from GPU before queuing the next command graph; GPU row masking keeps execution inside Metal.

#### Counterbalanced Paired Benchmarking (`A/B/B/A`) {#gloss-counterbalanced-ab}

Executing baseline `A` and candidate `B` in mirrored `A -> B -> B -> A` order on a quiet host so thermal drift cancels cleanly.

### Evaluation and Probability Verification

#### Chi-Squared Goodness-of-Fit and `max_abs` Parity {#gloss-chi-squared}

`max_abs = 0.0` certifies bit-exact agreement between refactored Metal kernels (`MegaMoE v3`) and `bf16` operators (`W8_act4`, `W12_act6`), while `chi-squared = 26.5` confirms unbiased `T = 1.0` sampling.
