---
title: "Chasing 100 TPS on Metal"
subtitle: "Single-Stream Speculative Decode Optimization for Inkling-2-Mini on Apple M3 Max"
eyebrow: "Part I · Apple Silicon Inference"
author: "Shriram Sunder"
date: "November 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Chasing 100 TPS on Metal — Part I"
palette: riso
paper: letter
contents: false
tables: flow
---

[Every measurement in Part I uses a fixed single-stream anchor on a 128 GB Apple M3 Max: 4 prompts, 256-token budget, `reasoning_effort="none"`, AC power, and 90% free unified memory.]{.aside}Running a capable local language model at interactive speed depends on memory bandwidth, kernel dispatch efficiency, and probability-preserving verification rather than peak FLOPs alone. On a 128 GB Apple M3 Max, Inkling-2-Mini (`31.1B` total parameters, `1.9B` active per token) cleared practical daily utility bars for code refactoring, structured JSON generation, and mathematical reasoning, yet baseline single-stream serving in Unsloth Desktop (`llama.cpp` `b12629`, `AD-Q4_K`, `ngram-mod`) stalled at `29.8 tok/s` greedy and `26.5 tok/s` sampled.

Profiling the M3 Max against its measured **`329.1 GB/s`** sustained Metal DRAM read ceiling revealed that `~30 tok/s` left nearly the entire memory bus underutilized. This monograph (Part I) documents how kernel fusion, [speculative decoding](#gloss-speculative-decoding), GPU tree rejection sampling, and selective quantization lifted single-stream throughput **3.55×** to **`106.0 / 92.5 tok/s`** while passing a strict four-tier quality contract against unmodified stock [`mlx-vlm`](#gloss-bf16) `bf16`. [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/) extends the stack through Turbo v3 (`113.05 / 105.60 tok/s`) and `16,384`-token scaling. Technical terms throughout the text link directly to plain-language definitions in the [Appendix](#glossary).

## Standardized Measurement Protocol {#unified-baseline desc="Single-stream throughput across all 12 configurations on one identical 4-prompt benchmark"}

[Holding prompt chunk size, decode length, sampling seed, and host load constant eliminates benchmark drift between sessions.]{.aside}Early notes mixed `192`-token and `256`-token runs, greedy and sampled regimes, and warm versus contended hosts. To isolate causal effects, every configuration — from `llama.cpp` `b12629` and stock `mlx-vlm` through fused Metal kernels, both drafters, naive 8-bit quantization, and the final shipped Candidate C (`qvgo8`) — was re-evaluated on one quiet-host sweep across four standardized workloads: `short_code` (`108` prompt tokens), `long_code` (`4,528` tokens across eleven Python telemetry modules), `math_reasoning` (`57` tokens), and `chat_prose` (`71` tokens). Each prompt generated `256` tokens with `reasoning_effort="none"`, reported at greedy [`T = 0.0`](#gloss-tok-per-sec) (2-pass mean) and sampled `T = 1.0` (3 fixed seeds: `42, 137, 999`).

| Milestone & Setup | `T=0` | Short | Long | Math | Chat | `T=1` | Quality Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unsloth `b12629` (`AD-Q4_K`, `ngram-mod`) | 29.8 | 33.0 | 27.4 | 29.2 | 29.7 | 26.5 | Baseline |
| Unsloth `b12649` (`AD-Q4_K`, DSpark off) | 28.3 | 28.6 | 27.7 | 28.1 | 28.9 | 27.8 | Ref (Exp 07) |
| Unsloth `b12649` + DSpark (`n_max=2`) | 38.4 | 38.5 | 40.9 | 41.0 | 33.3 | 34.4 | Ref (Exp 07) |
| Stock `mlx-vlm` (`bf16`, no drafter) | 30.2 | 30.6 | 29.0 | 30.7 | 30.5 | 30.2 | Oracle |
| Stock `mlx-vlm` + DSpark (unfused) | 35.8 | 32.9 | 35.3 | 45.7 | 29.3 | 33.7 | Reference |
| Fused Metal (`bf16`, no drafter) | 46.9 | 47.6 | 44.8 | 47.7 | 47.7 | 46.8 | Lossless |
| Fused Metal + DSpark (`bf16`, `cap=5`) | 74.4 | 73.1 | 68.5 | 98.0 | 58.0 | 67.7 | Lossless |
| Naive 8-bit + DFlash 2 (all 8b, `cap=3`) | 95.6 | 92.8 | 98.1 | 107.1 | 84.3 | 87.9 | ✗ FAIL Tier 2 |
| Fused Metal + DFlash 2 (`bf16`, chain) | 96.5 | 86.1 | 106.8 | 123.8 | 69.4 | 80.7 | ✓ PASS (20/22) |
| Cand A: Turbo (`bf16`, L2-MegaMoE + Tree) | 99.1 | 94.9 | 96.4 | 132.9 | 72.1 | 87.3 | ✓ PASS (21/22) |
| Cand B: Turbo + `head8` (8b head, -521 MB) | 100.1 | 96.6 | 98.4 | 130.6 | 74.9 | 88.2 | ✓ PASS (21/22) |
| **Cand C: Turbo + `qvgo8` (`k_proj` bf16)** | **106.0** | **100.1** | **105.2** | **134.0** | **84.6** | **92.5** | **✓ PASS (22/22)** |

: Table 1. Unified single-stream decode throughput (`tok/s`) on Apple M3 Max (128 GB, quiet host, AC power, 256 tokens, `reasoning_effort="none"`). {#tbl-unified layout="full"}

![Figure 1. Directed optimization spine and shared throughput scale from Unsloth b12629 (29.8 / 26.5 tok/s) to shipped Candidate C qvgo8 (106.0 / 92.5 tok/s), alongside seven silicon-rejected branches.](figures/part1-fig1-spine.pdf){#fig-spine alt="Directed optimization spine from Unsloth b12629 through Stock mlx-vlm, Fused Metal, DFlash 2, and Candidate C qvgo8, with seven rejected branches and a shared 0-120 tok/s horizontal scale." layout="portrait" width="full" maxh="0.72"}

Two patterns govern the trajectory in Table 1 and Figure 1. First, moving from 4-bit GGUF in Unsloth `b12629` (`29.8 / 26.5 tok/s`) to unfused `bf16` in stock `mlx-vlm` (`30.2 / 30.2 tok/s`) yields no meaningful throughput gain because both hit Python/Metal launch and [KV-cache](#gloss-kv-cache) overhead well before saturating DRAM bandwidth. Second, crossing `100 tok/s` required attacking launch overhead, multi-token verification cost, and DRAM byte volume simultaneously.

## Kernel Fusion Versus Speculative Drafting {#mechanism desc="Isolating the 2x2 factorial impact of fused Metal kernels versus speculative drafting"}

[Inkling-2-Mini is a looped MoE transformer: layers 6–17 execute three times per token (48 effective layer visits from 24 physical layers), routing 8 of 128 experts per visit with short convolutions and loop controllers.]{.aside}Standard autoregressive decoding generates one token per full 48-visit target pass (`256` target passes per `256`-token completion). Under speculative decoding, a compact drafter network (`~400 MB`, `~4 ms` per round) proposes `5` to `7` candidate tokens; the target model then scores the entire candidate window in a single multi-row verification pass, committing any matching prefix plus one bonus token. With [`DSpark`](#gloss-dspark-dflash) (`cap = 5`, `3.05` accepted tokens/round), full target passes on `short_code` dropped from `256` to `~86`, and later to `~60` passes with [`DFlash 2`](#gloss-dspark-dflash) (`4.43` accepted tokens/round).

Yet pass compression alone does not translate into speedup if multi-row verification scales super-linearly. To decompose the `30.2 → 74.4 tok/s` (`T = 0.0`) and `30.2 → 67.7 tok/s` (`T = 1.0`) jump, we ran a balanced 2×2 factorial experiment on identical untouched `bf16` weights:

- **Drafter without kernel fusion (`Stock mlx-vlm + DSpark`):** Mean throughput rose only `+5.6 tok/s` greedy (`30.2 → 35.8`) and `+3.5 tok/s` sampled (`30.2 → 33.7`). Although DSpark averaged `3.01` accepted tokens/round, unfused `mlx-vlm` spent `84.0 ms` verifying a 6-token batch — `2.54×` slower than a single-token step (`33.1 ms`).
- **Fused Metal kernels without drafter (`Fused Metal, M=1`):** Cut single-token step latency from `33.1 ms` to `21.3 ms`, lifting throughput straight to `46.9 / 46.8 tok/s` (`+16.7 / +16.6 tok/s`) with zero speculation.
- **Both combined (`Fused Metal + DSpark`):** [Kernel fusion](#gloss-kernel-fusion) halved multi-token verification time (`84.0 → 41.1 ms`), letting the `3.05×` pass reduction convert cleanly into **`74.4 / 67.7 tok/s`**.

![Figure 2. Factorial 2x2 Shapley attribution on identical bf16 weights separating fused Metal kernels (63% at T=0, 67% at T=1) from speculative drafting (37% at T=0, 33% at T=1).](figures/part1-fig2-ablation.pdf){#fig-ablation alt="2x2 factorial attribution chart showing Stock bf16 at 30.2, Stock plus DSpark at 35.8, Fused Metal at 46.9, and Combined at 74.4 tok/s, with 63% T=0 and 67% T=1 Shapley share from fused Metal kernels." layout="portrait" width="full"}

Across the 2×2 Shapley decomposition, **fused Metal kernels drove `63%` of the speedup at `T = 0.0` (`67%` at `T = 1.0`)**. By reading the KV cache in place, fusing short-convolution taps, and amortizing active [MoE](#gloss-moe) expert reads across candidate rows, fusion made verification cheap. Upgrading the drafter to Inco AI's 5-layer block-diffusion **DFlash 2** (`4.43` accepted/round) then pushed greedy mean throughput to **`96.5 tok/s`** (`80.7` at `T = 1.0`, `45.9 ms/round`).

## Probability-Preserving Verification Contract {#quality-contract desc="The 4-tier verification harness, prefill chunk non-associativity, and KL divergence anatomy"}

[An automated evaluation harness runs candidate builds alongside stock `mlx-vlm`, enforcing parity, vocabulary KL gates, and 22 auto-graded tasks.]{.aside}Informal output inspection cannot catch tail-distribution distortion or occasional logit flips under low-bit precision or GPU shader refactors. Every candidate was gated by an automated four-tier [`inkling-bench`](#gloss-evaluation-harness) contract against unmodified stock `mlx-vlm` (`bf16`).

| Tier | Verification Scope | Protocol & Probes | Release Gate |
| :---: | :--- | :--- | :--- |
| **1** | Kernel causality & parity | `selftest`, `tree_selftest`, 48-visit parity (`M = 1, 4, 8`, `TREE`) | Bit-exact (`max_abs = 0.0`) on `bf16` |
| **2** | Full-vocab probability drift | Teacher-forced KL divergence & perplexity across 4 corpora (`M = 1, 4, 8`) | Mean `KL <= 0.005`, `abs(PPL delta) <= 0.5%`, `0` flips `> 0.50` nats |
| **3** | Speculative rollouts (`T=0, T=1`) | SpecPilot `token_force` greedy parity + 12-rollout stock NLL non-inferiority | `0` large margins; `T = 1.0` NLL `z < 2.0` |
| **4** | Downstream capabilities | 22 tasks: 8 Python unit tests, 6 math, 4 strict JSON/tools, 4 `>4k` needles | Zero regressions (`20/22` base; **`22/22`** shipped) |

: Table 2. Four-tier quality contract enforced against stock `mlx-vlm` on released `bf16` weights. {#tbl-tiers layout="full"}

### Floating-Point Non-Associativity in Prefill Chunking

Initial Tier 1 runs revealed an instructive divergence: stock `mlx-vlm` evaluated against itself on the `4,528`-token `long_code` prompt produced a different **ninth greedy token** when prefill chunking changed from `256` tokens to `512` tokens. Because IEEE-754 `bfloat16` matrix multiplications are not associative, altered tile-reduction orders shift final logits by a few thousandths. At token 9, two candidates were near-tied, flipping the argmax and branching the subsequent rollout. Locking prefill chunking to `512` tokens restored exact `128/128` greedy identity between stock `mlx-vlm` and DFlash 2 across all four workloads.

### Anatomy of Tier 2 Rejection: Naive 8-Bit Versus Selective `qvgo8`

Blindly quantizing all dense linear layers to 8-bit (`target_bits = 8`) yielded `95.6 / 87.9 tok/s` — slower than `bf16` at `T = 0.0` because calibration forced `max_draft` down from `7` to `3` — while producing superficially plausible prose. Tier 2 rejected it immediately: mean [KL divergence](#gloss-kl-divergence) breached the gate, peak KL rose `10×` (`0.019 → 0.193 nats`), and the oracle flagged a `0.629`-nat top-1 reversal.

Figure 3 isolates the mechanism using measured logits from `systems_prose` (`M = 1`). After `"Looped transformers de"` (Position 4), stock `bf16` assigns `22.1%` to `"compose"` vs. `11.8%` to `"coding"`. Naive 8-bit drops `"compose"` to `12.7%` and raises `"coding"` to `15.1%` (`KL = 0.1929`, mean `0.00725`). Quantizing *only* `k_proj` on top of Candidate C raises Position-4 KL `15×` (`0.0045 → 0.0675`, passage mean `0.00317 → 0.00589`, failing the `0.005` gate). Leaving [`k_proj`](#gloss-lm-head) in `bf16` preserves the ground-truth distribution (`21.3%` vs. `13.2%`).

![Figure 3. Measured per-token KL divergence across systems prose (top) and Position-4 next-token probabilities (bottom), contrasting Naive 8-bit, quantized k_proj, and shipped Candidate C qvgo8.](figures/part1-fig3-kl.pdf){#fig-kl alt="Two-panel plot showing Position-4 KL divergence spiking to 0.1929 nats under Naive 8-bit and 0.0675 under quantized k_proj while Candidate C qvgo8 tracks Stock bf16 closely at 0.0045 nats." layout="portrait" width="full"}

## Silicon-Rejected Branches and Fixed-Grid Compaction {#dead-ends desc="Seven rejected branches and the 32-slot Rust/C++/Metal schedule reused in MegaMoE"}

[Every optimization faced a strict gate: at least `+3%` repeatable verification speedup on rotated AC blocks AND full pass across Tiers 1–4.]{.aside}Between `96.5 tok/s` (DFlash 2 chain) and clearing `100 tok/s`, seven plausible optimizations failed either M3 Max silicon timing or probability fidelity gates (Table 3).

| Attempted Optimization | Hypothesis | Measured Outcome | Rejection Mechanism | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| Naive 8-bit (`target_bits=8`) | Halving dense bytes lifts decode | `95.6` `T=0`, `0.629`-nat flip | Forced `cap=3`; `k_proj` corruption (`0.193` peak KL) | ✗ Reject |
| Wider MoE tile (5–8 routes) | Share packed reads across routes | **`16.7–19.5%` slower** | Extra tile registers collapsed GPU occupancy | ✗ Reject |
| Adaptive draft cap (`5` / `7`) | Cut tail cost on low acceptance | `+1.6%` (`95% CI [-1.7, +6.4]`) | CI crossed zero; missed `+3%` gate | ✗ Reject |
| Intuit DSpark / 8b drafter | Stronger or higher-precision draft | DFlash 2 won `7/8`; `-3.0%` math | Higher draft latency outweighed tiny acc gains | ✗ Reject |
| `K=32` candidate lattice | Wider top-`K` lifts chat acc | `47–72` chat; **FAIL** NLL (`+0.058`) | Overlap `+0.2%` (`71.2%`); breached `T=1` gate | ✗ Reject |
| Fused `gate + up` MoE | Read hidden state once | `8–15%` slower / `-0.3..+2%` | Split-SIMD & register pressure erased `0.29 ms` gain | ✗ Reject |
| 32-slot fixed-grid (solo) | Compact 64 route slots to 32 | `1.64–2.47%` saved (`bit-exact`) | Real saving below `+3%` solo gate (reused) | ✗ Solo (Reused) |

: Table 3. Rejected branches measured against the installed `bf16` + DFlash 2 baseline on Apple M3 Max. {#tbl-dead-ends layout="full"}

Wider MoE tiles demonstrated why analytical byte counts mislead without hardware profiling: sharing packed weight reads across `5–8` expert routes cut memory traffic by `~8%` and preserved bit-exactness across `>2,000` launches, yet slowed execution by `16.7–19.5%` because register spills collapsed [occupancy](#gloss-l2-slc) on the 40-core M3 Max GPU.

Conversely, the standalone **32-slot fixed-grid verifier (`inkling_metal`)** established the execution template for our later win. When verifying `M = 8` tokens (`top_k = 8` out of `128` experts = `64` routes/visit), consecutive draft tokens overlap heavily (`~26–30` active experts). We built a three-layer bridge — a zero-allocation Rust planner producing a 32-byte `#[repr(C)]` ABI descriptor (`planner.rs`), an on-GPU Metal compaction pass collapsing `64` routes into `32` grouped slots without CPU sync, and an Objective-C++ `mx::Primitive` encoder (`bridge.cpp`). Solo compaction saved `1.64–2.47%` (`41.84 → 41.15 ms` chat; `41.38 → 40.61 ms` short code, bit-exact), below the `3%` standalone threshold, so we merged it directly into `MegaMoESConvOp`.

## Roofline Profiling, L2 Fusion, and Selective Precision {#scrape-through desc="329.1 GB/s roofline anatomy, MegaMoESConvOp, ONE-SYNC sampled tree, k_proj protection, and 1-ULP parity"}

[While M3 Max advertises 400 GB/s peak DRAM bandwidth, sustained Metal DRAM reads on this unit plateau at **329.1 GB/s** (Figure 4).]{.aside}Profiling a `41.25 ms` width-8 verification pass against the machine's measured **`329.1 GB/s`** sustained Metal ceiling (`Figure 4`) pinpointed four optimization targets: [`lm_head`](#gloss-lm-head) (`200k` vocabulary) already saturated DRAM bandwidth at **`316 GB/s` (`96%` of ceiling)**; isolated `bf16` attention projections stalled at `156–177 GB/s` (`47–54%`), vs. `272 GB/s` (`83%`) when concatenated (`qkvg`); `MoE` (`21.47 ms`), `Attention` (`7.54 ms`), and `lm_head` (`2.75 ms`) summed to `31.76 ms`; and non-weight glue consumed `9.49 ms` alongside `4.41 ms` in DFlash 2.

![Figure 4. Measured M3 Max DRAM bandwidth utilization relative to the 329.1 GB/s sustained Metal ceiling (left) and the 41.25 ms width-8 verification plus DFlash 2 latency waterfall (right).](figures/part1-fig4-roofline.pdf){#fig-roofline alt="Two-panel roofline graphic showing lm_head at 316 GB/s (96%) and isolated bf16 projections at 47-54% against 329.1 GB/s, plus the 41.25 ms verify and 4.41 ms drafter breakdown." layout="portrait" width="full"}

### L2-Resident `MegaMoESConvOp` and Lossless Fusions

Extending the 32-slot compaction primitive, we consolidated routing, `up_proj`, `gate_proj`, `softcapped_swiglu`, `down_proj`, and `combine + mlp_sconv + residual` into one native `mx::Primitive` (`MegaMoESConvOp`) backed by a shared **`726 KB` L2-resident `MTL::Buffer`** reused across all 48 visits (`-1.01 ms`, `max_abs = 0.0`). Six surrounding lossless fusions — `fused_kv_sconv_head_prep`, `fuse_qrsg`, `batched_ctrl_norm_3`, `lazy_sink_kv`, lowering `PACKED_MIN_KEYS` (`1024 → 64`), and fused DFlash 2 convolution + single-pass K/V (`4.41 → 3.98 ms`) — trimmed the `9.49 ms` glue overhead while reverting fusions (`mlp_ctrl_norm_1`, `fused_attn_res_norm`, `concurrent_ug=True`) that starved cores or thrashed SLC.

### Bit-Exact Parity and the 4-in-590,000 Parenthesis Bug

Tier 1's 48-visit parity test flagged a single-layer numerical divergence in the initial `MegaMoESConvOp` shader. Root-cause tracing isolated line 135 of `turbo_softcapped_swiglu`: Python's `mlx_vlm` evaluates `(((tg * sig) * tanh(u / 25)) * 25)` strictly left-to-right, whereas the Metal shader had grouped `(tg * sig) * (tanh(u / 25) * 25)`. That algebraic reassociation shifted `4` of `590,000` `float32` outputs by [`1 ULP`](#gloss-ulp), flipping a near-zero router tie across `128` experts on a subsequent loop visit. Restoring strict left-to-right multiplication dropped 48-visit parity (`M = 1, 4, 8`, `TREE`) to `max_abs = 0.0`.

### ONE-SYNC GPU Sampled Tree for `T = 1.0`

Linear draft chains lose efficiency under `T = 1.0` sampling because high-entropy next-token distributions cause early chain rejections that discard downstream tokens. We replaced the 7-token linear chain with a lossless **ONE-SYNC GPU [sampled tree](#gloss-sampled-tree)** (`N = 7` draft nodes, `max_branch = 3`) inside the same 8-row verification pass:

1. Sample the draft tree on GPU inside `@mx.compile` via `mx.async_eval`, overlapping Python graph construction for the 48-visit target pass with GPU drafting.
2. Transfer only target probabilities on the drafter's top-16 candidate lattice (`8 × 16` floats = **`512 bytes`** vs. `6.4 MB` for full `[8 × 200k]` logits) to verify sibling branches via exact without-replacement residual rejection sampling (`p_res = norm(max(0, p_target - p_draft))`).

Twenty-thousand-draw Monte Carlo validation confirmed zero sampling bias (`chi-squared = 32.36`, `df = 31`) alongside 12-rollout stock-[NLL](#gloss-perplexity) non-inferiority (`0.4343` tree vs. `0.4298` chain, `z = 0.054`). On untouched `bf16` (**Candidate A**), Turbo + GPU sampled tree lifted `T = 1.0` mean throughput from `80.7` to `87.3 tok/s` (`chat_prose`: `58.2 → 67.2 tok/s`).

### Selective 8-Bit Precision: Quantize `lm_head` and `qvgo`, Protect `k_proj`

Because `lm_head` sat at `96%` of memory bandwidth, affine 8-bit [quantization](#gloss-quantization) (`gs64`, `fp32` scales/biases) shared with DFlash 2 recovered `521 MB` of unified memory, lifted greedy throughput over `100 tok/s` (`100.1 / 88.2 tok/s`, **Candidate B**), and matched stock `bf16`'s `token_force` mismatch count (`4/576`, `0.090` max margin). Extending affine 8-bit (`gs32`) to `q_proj`, `v_proj`, `gate_proj`, and `o_proj` while keeping **`k_proj` in `bf16`** produced **Candidate C (`qvgo8`)** at **`106.0 / 92.5 tok/s`** (`40.4 ms/round`).

Protecting `k_proj` is essential for Inkling-2-Mini's architecture: `k_proj` outputs pass through a 4-tap depthwise convolution (`k_sconv`) and L2 clipping prior to `Q·K^T`, and layers `6–17` execute three looped visits per token, compounding key quantization error across 48 visits. Because `k_proj` uses narrow grouped-query heads (`n_kv < n_heads`), keeping it in `bf16` adds negligible DRAM traffic while achieving `0.00239` four-corpus `M=8` mean KL, `0` Tier 3 large-margin flips (`z = 0.04`), and `22/22` (`100%`) Tier 4 accuracy.

## Pareto Frontier, Unsloth `b12649` Control, and Synthesis {#pareto-unsloth desc="Final Pareto frontier across Candidates A-C and quiet-host Unsloth llama.cpp b12649 check"}

Table 4 summarizes the quiet-host Pareto frontier against unmodified stock `mlx-vlm` (`bf16`).

| Candidate | Precision & Weights | `T=0` | `T=1` | `ms/r` | Tier 2 (`M=8` KL / PPL) | Tier 3 (flips / `z`) | Tier 4 |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| Installed baseline | Untouched `bf16`, chain | 96.5 | 80.7 | 45.9 | Ref | Ref (`0.69%`) | 20/22 |
| **Cand A: Turbo `bf16`** | 100% untouched `bf16` | 99.1 | 87.3 | 44.1 | `0.00186` / `+0.06%` | `0` / `z=0.05` | 21/22 |
| **Cand B: Turbo `head8`** | `lm_head` 8b `gs64` (-521 MB) | 100.1 | 88.2 | 43.1 | `0.00187` / `+0.06%` | `0` (`0.69%`) | 21/22 |
| **Cand C: Turbo `qvgo8`** | **+ `q/v/gate/o` 8b, `k_proj` bf16** | **106.0** | **92.5** | **40.4** | **`0.00239` / `-0.08%`** | **`0` / `z=0.04`** | **22/22** |

: Table 4. Final Part I Pareto frontier on Apple M3 Max (256 tokens, quiet host) under 4-tier verification. {#tbl-pareto layout="full"}

[A stray background compilation (`clang`) during early Candidate A runs spiked load average to `200`, cutting throughput by `15 tok/s` and prompting a quiet-host guard across all final runs.]{.aside}As a contemporaneous control (Experiment 07), we benchmarked Unsloth `llama.cpp` **`b12649-mix-c7059d6`** (which resolved the `b12629` `f_rnn` AtomicChat drafter tensor mismatch and merged Inkling-2 fusion PRs `#400–#418`) on the identical four-prompt quiet-host harness. Metal prefill on `4,347` tokens improved by `16%` (`14.55 → 12.21 s`), and DSpark (`n_max=2`) lifted mean decode to `38.4 / 34.4 tok/s` (`41.0` peak on `short_code`, vs. `28.3 / 27.8` drafter off). Decode still plateaued near `38 tok/s` — and regressed (`35.7 → 28.8 tok/s`) when raising `n_max` from `2` to `7` — because PRs `#400–#418` accelerated `ggml-cuda` rather than Metal's multi-row verification bottleneck.

Four principles carry directly into [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/), where Experiment 11 pushes decode past `113 tok/s` and resolves `16,384`-token memory scaling:

1. **Measure on one invariant ruler:** Hold prompt suite, prefill chunking, sampling seeds, and host load constant.
2. **Speculation requires cheap verification:** Kernel fusion drove `63–67%` of the gain by halving multi-row verification latency before drafting could scale.
3. **Treat probability preservation as an invariant:** Automated Tier 1 parity (`max_abs = 0.0`) and Tier 2 KL gates caught both the `1-ULP` parenthesis bug and `k_proj` quantization drift.
4. **Target actual roofline bottlenecks:** Attacking `lm_head` (`96%` DRAM peak) and unfused projections while protecting narrow recurrent key projections unlocked `106.0 / 92.5 tok/s`.

## Appendix: Technical Glossary {#glossary desc="Plain-language technical glossary for Part I"}

### Model Architecture and Precision

#### bf16 (BFloat16) {#gloss-bf16}

A 16-bit floating-point format keeping the same dynamic exponent range as 32-bit `fp32` (`8` exponent bits) while trimming precision to `7` mantissa bits. It serves as the untouched reference precision (`bf16` weights in stock `mlx-vlm`) against which all Part I optimizations are verified.

#### Mixed-Precision Quantization (`gs32`, `gs64`) {#gloss-quantization}

Compressing weight matrices from 16-bit `bf16` down to 8-bit or 4-bit values per group (`gs32` = `32` weights per `fp32` scale/zero; `gs64` = `64` weights). Cutting bytes per weight speeds DRAM reads on Apple Silicon GPUs, though over-quantizing key projections distorts logits.

#### Mixture-of-Experts (`MoE` and `top_k`) {#gloss-moe}

Each feed-forward block houses `128` specialized experts, with a router activating only the top `top_k = 8` per token (`1.9B` active of `31.1B` parameters). Compute stays low, shifting the bottleneck to routing dispatch and gathering scattered expert weights across candidate rows.

#### Looped Transformer Architecture (`48` Effective Visits) {#gloss-looped-transformer}

Rather than stacking 48 distinct layers, Inkling-2-Mini repeats layers `6–17` three times per token (`48` effective visits from `24` physical layers) under loop controllers, compounding numerical error across three loop passes.

#### KV Cache and Short Convolution (`sconv`) {#gloss-kv-cache}

Previous tokens' Key and Value attention vectors are stored in GPU memory so each step does not recompute the full prompt. Inkling-2-Mini pairs attention and MoE blocks with 4-tap causal short convolutions (`k_sconv`, `mlp_sconv`), making attention keys (`k_proj`) sensitive to rounding distortion before dot products are computed.

#### `lm_head` and `qvgo8` vs. `k_proj` {#gloss-lm-head}

`lm_head` is the final output matrix mapping hidden states to probabilities across the `200,000`-token vocabulary (`316 GB/s` DRAM-bound). `qvgo8` quantizes `q_proj`, `v_proj`, `gate_proj`, and `o_proj` to 8-bit (`gs32`) while holding `k_proj` in `bf16` so convolutional key representations stay distortion-free.

#### `ULP` and IEEE-754 Non-Associativity {#gloss-ulp}

One Unit in the Last Place (`ULP`) is the smallest representable gap between two adjacent floating-point numbers. Because finite-precision rounding makes `(a * b) * (c * d)` subtly differ from `(((a * b) * c) * d)` in IEEE-754 arithmetic, a `1-ULP` shift can flip ties inside a sparse 128-expert router.

### Speculative Decoding and Draft Trees

#### Speculative Decoding and Pass Compression {#gloss-speculative-decoding}

A small, fast drafter model proposes multiple candidate future tokens ahead of the full model, which verifies all candidates simultaneously in one batched forward pass. Correct prefixes commit in one round plus a bonus token, trading unused compute capacity for fewer sequential full-model memory passes.

#### `tok/s`, Greedy (`T = 0.0`), and Sampled (`T = 1.0`) {#gloss-tok-per-sec}

Tokens per second (`tok/s`) measures single-stream generation throughput. Greedy decoding (`T = 0.0`) deterministically picks the highest-probability next token; sampled decoding (`T = 1.0`) draws randomly from the full probability distribution, lowering acceptance rates for rigid linear chains and requiring tree branching.

#### `DSpark` vs. `DFlash 2` Block-Diffusion Drafters {#gloss-dspark-dflash}

`DSpark` (cap `5`, `3.05` accepted/round) is the bundled autoregressive/RNN speculative drafter shipped with `mlx-dspark`. `DFlash 2` (`4.43` accepted/round) is a 5-layer parallel block-diffusion drafter predicting multi-token windows in one compact forward pass.

#### Lossless GPU Sampled Tree and Residual Rejection Sampling {#gloss-sampled-tree}

Verifying a small branching tree (`N = 7` candidate nodes across `max_branch = 3`) in the same `8`-row target pass recovers tokens when a primary branch misses under `T = 1.0`. Without-replacement residual rejection sampling (`norm(max(0, p_target - p_draft))`) guarantees mathematically identical token distributions to sampling directly from the target model.

### Apple Silicon and Metal Systems Engineering

#### Unified Memory and `329.1 GB/s` Bandwidth Ceiling {#gloss-unified-memory}

Apple Silicon shares one physical DRAM pool between CPU and GPU, eliminating PCIe copies. While M3 Max carries a `400 GB/s` theoretical specification, sustained Metal DRAM reads on this machine cap cleanly near `329.1 GB/s`, bounding single-stream decoding by weight and KV bytes transferred per round.

#### Kernel Fusion and `mx::Primitive` Command Encoding {#gloss-kernel-fusion}

Combining multiple consecutive GPU operations (such as routing, projection, activation, short convolution, and residual addition) into one compiled Metal kernel (`mx::Primitive`) eliminates intermediate global-memory round trips and Python graph-dispatch overhead (`MegaMoESConvOp`).

#### L2 Cache, `SLC`, and GPU Register Occupancy {#gloss-l2-slc}

On-chip `L2` cache (`726 KB` reusable scratchpad) and System-Level Cache (`SLC`) keep intermediate tensors off DRAM. Register occupancy measures how many active GPU threads execute concurrently on M3 Max's `40` cores; widening tiles to `5–8` expert routes spilled registers and collapsed parallelism.

### Evaluation and Probability Verification

#### Kullback–Leibler (`KL`) Divergence and `nats` {#gloss-kl-divergence}

`D_KL(P_stock || P_cand)` measures information loss in natural-log units (`nats`) when an approximate candidate's probability vector replaces the stock `bf16` distribution over all `200,000` vocabulary tokens (`0` = identical distribution; `>0.05` flags meaningful distortion).

#### Perplexity (`PPL`) and Stock `NLL` Non-Inferiority (`z`) {#gloss-perplexity}

Perplexity (`exp(mean NLL)`) measures language-model prediction uncertainty on held-out text. At `T = 1.0`, comparing 12 candidate rollouts against stock negative log-likelihood (`z`-test) verifies that stochastic sampling quality matches the unmodified model within statistical noise.

#### Four-Tier Evaluation Harness and Prefill Chunking {#gloss-evaluation-harness}

Automated regression harness (`inkling-bench`) holding prompt suite, seeds, host load, and `512`-token prefill tiles fixed so `bfloat16` rounding order does not shift tie-breaks (`token 9` on `long_code`) across parity, KL, rollout, and `22` task gates.
