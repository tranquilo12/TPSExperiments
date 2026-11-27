---
title: "Chasing 100 TPS on Metal"
subtitle: "Pushing single-stream Inkling-2-Mini decode past 100 tokens/sec on an Apple M3 Max without breaking the model"
eyebrow: "Apple Silicon Inference · M3 Max 128 GB"
author: "Shriram Sunder"
date: "November 2026"
organization: "Dubai & Vancouver"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Chasing 100 TPS on Metal"
palette: saffron
paper: letter
contents: false
tables: flow
---

[Every throughput figure in this essay shares one quiet-host anchor: the same 4 prompts, 256-token budget, `reasoning_effort="none"`, AC power, and 90% free unified memory on a 128 GB Apple M3 Max.]{.aside}My MacBook's moment has arrived. I bought this overly expensive machine foolishly hoping that good small models would be the future and that I would save a ton of money on API subscriptions. Egg on my face: I have been ruinously paying for those subscriptions so far, simply because the Qwen models were not quite good enough (a lesson for another day), Kimi was too large to live locally, and I never bothered finding the fine-tuning balance where Gemma shines. None of them managed to scratch the itch.

With Inkling-2-Mini, I finally cancelled my monthly $20 DeepSeek API reload. DeepSeek had been handling all of my personal housekeeping — classifying messy directories for cleanup, scaffolding small macOS and iPadOS utilities, tidying up local scripts — nothing mission-critical, just real daily work that a local model ought to own. Inkling-2-Mini cleared that bar easily.

The catch was speed. All of that work happened at the measly 22–27 tokens per second I was getting out of the Unsloth Desktop app (`llama.cpp` `b12629` running `AD-Q4_K` with n-gram lookup). Naturally, I had to put all my remaining AI subscriptions to work fixing it.

All of this runs on a 128 GB Apple M3 Max with roughly 329 GB/s of real, measurable Metal memory bandwidth. Sitting at 26–30 tok/s meant leaving almost the entire memory bus on the table. So the engineering question was concrete: how do we push single-stream decode past 100 tokens per second *without* degrading the quality of the model's output?

## One Ruler Across Every Milestone {#unified-baseline desc="Single-stream throughput across all 12 configurations on one identical 4-prompt benchmark"}

[Why insist on one script? Early notes mixed 192-token and 256-token runs, `T=0` and `T=1`, and warm vs. busy hosts. Re-running every milestone on one quiet-host harness keeps every delta honest.]{.aside}Before touching kernels, drafters, or quantization, you need a ruler that does not stretch between measurements. Every milestone in this essay — from the starting Unsloth `llama.cpp` server through stock MLX, fused Metal kernels, both speculative drafters, naive 8-bit quantization, and the final shipped Turbo stack — was measured on one quiet-host sweep across the exact same four workloads: `short_code` (108 prompt tokens), `long_code` (4,528 tokens across eleven Python telemetry modules), `math_reasoning` (57 tokens), and `chat_prose` (71 tokens). Each prompt generated 256 tokens with `reasoning_effort="none"`, evaluated at both **greedy (`T = 0.0`, 2-pass mean)** and **sampled (`T = 1.0`, 3 fixed seeds: 42, 137, 999)**.

| Milestone & Setup | `T=0` | Short | Long | Math | Chat | `T=1` | Quality Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unsloth `b12629` (`AD-Q4_K`, `ngram-mod`) | 29.8 | 33.0 | 27.4 | 29.2 | 29.7 | 26.5 | Baseline |
| Unsloth `b12649` (`AD-Q4_K`, DSpark off) | 28.3 | 28.6 | 27.7 | 28.1 | 28.9 | 27.8 | Ref (Exp 07) |
| Unsloth `b12649` + DSpark (`n_max=2`) | 38.4 | 38.5 | 40.9 | 41.0 | 33.3 | 34.4 | Ref (Exp 07) |
| Stock `mlx-vlm` (`bf16`, no drafter) | 30.2 | 30.6 | 29.0 | 30.7 | 30.5 | 30.2 | Ground truth |
| Stock `mlx-vlm` + DSpark (unfused) | 35.8 | 32.9 | 35.3 | 45.7 | 29.3 | 33.7 | Reference |
| Fused Metal (`bf16`, no drafter) | 46.9 | 47.6 | 44.8 | 47.7 | 47.7 | 46.8 | Lossless |
| Fused Metal + DSpark (`bf16`, `cap=5`) | 74.4 | 73.1 | 68.5 | 98.0 | 58.0 | 67.7 | Lossless |
| Naive 8-bit + DFlash 2 (all 8b, `cap=3`) | 95.6 | 92.8 | 98.1 | 107.1 | 84.3 | 87.9 | ✗ FAIL Tier 2 |
| Fused Metal + DFlash 2 (`bf16`, chain) | 96.5 | 86.1 | 106.8 | 123.8 | 69.4 | 80.7 | ✓ PASS (20/22) |
| Cand A: Turbo (`bf16`, L2-MegaMoE + Tree) | 99.1 | 94.9 | 96.4 | 132.9 | 72.1 | 87.3 | ✓ PASS (21/22) |
| Cand B: Turbo + `head8` (8b head, -521 MB) | 100.1 | 96.6 | 98.4 | 130.6 | 74.9 | 88.2 | ✓ PASS (21/22) |
| **Cand C: Turbo + `qvgo8` (`k_proj` bf16)** | **106.0** | **100.1** | **105.2** | **134.0** | **84.6** | **92.5** | **✓ PASS (22/22)** |

: Table 1. Unified single-stream decode throughput (tok/s) across every milestone on Apple M3 Max (128 GB, quiet host, AC power, 256 tokens, `reasoning_effort="none"`). {#tbl-unified layout="full"}

![Figure 1. Single-stream decode trajectory from Unsloth Desktop b12629 (29.8 / 26.5 tok/s) to shipped Candidate C qvgo8 (106.0 / 92.5 tok/s) across identical 4-prompt 256-token workloads at both T=0.0 and T=1.0.](figures/fig1-trajectory.pdf){#fig-trajectory alt="Horizontal dumbbell chart showing greedy T=0.0 and sampled T=1.0 decode throughput rising from 29.8/26.5 tok/s on Unsloth b12629 to 106.0/92.5 tok/s on Candidate C qvgo8 across all eleven milestones." layout="portrait" width="full"}

Two things jump off that chart immediately. First, moving from Unsloth's 4-bit GGUF desktop build (`29.8` greedy / `26.5` sampled) to stock unfused MLX on full released `bf16` weights (`30.2 / 30.2`) barely changes speed at all — both sit right around 30 tok/s. Second, crossing 100 tok/s was never one magic trick. It took separating where the GPU actually burned time from where intuition guessed it did.

## Kernels vs. Speculation {#mechanism desc="Isolating the 2x2 factorial impact of fused Metal kernels versus speculative drafting"}

[Inkling-2-Mini is a *looped* MoE transformer: layers 6–17 run three times per token (48 effective visits from 24 physical layers), activating 8 of 128 experts per visit plus short convolutions and loop controllers.]{.aside}When switching from stock `mlx-vlm` (`30.2 tok/s`) to `mlx-dspark` with the bundled DSpark drafter (`74.4 tok/s`), my intuition was that there had to be an error somewhere. More than doubling throughput never comes that early in the process.

To understand what happened, it helps to be precise about what speculative decoding actually does. Normally, generating 256 tokens requires **256 full passes** through all 48 looped layer visits of Inkling-2-Mini — one token per pass. Speculative decoding introduces a tiny *drafter* network (~400 MB) that guesses the next 5 to 7 tokens cheaply (~4 ms total). The full Inkling target model then scores that entire batch of guesses in a **single parallel verification pass**. Any matching prefix gets committed immediately (plus one free bonus token from the target), cutting full target passes on `short_code` from **256 down to ~86 passes** with DSpark — and down to **~60 passes** later with DFlash 2.

That sounds great on paper, except pass compression alone cannot explain the jump. When I ran a clean 2×2 ablation on identical released `bf16` weights — turning fused Metal kernels and the DSpark drafter on and off independently — the real culprit showed up immediately:

- **Drafter only (`Stock mlx-vlm + DSpark`, unfused):** Throughput barely budged from `30.2 → 35.8 tok/s` (`+5.6 tok/s`, and only `+3.5 tok/s` at `T = 1.0`). Even though DSpark averaged **3.01 accepted tokens per round**, unfused `mlx-vlm` took **`84.0 ms`** to verify a 6-token batch — more than 2.5× the single-token pass time (`33.1 ms`). Verification overhead ate almost the entire win.
- **Fused Metal kernels only (`no drafter`):** Throughput jumped straight from `30.2 → 46.9 tok/s` (`+16.7 tok/s`), slicing single-token pass latency from **`33.1 ms → 21.3 ms`** without guessing a single token.
- **Both combined (`Fused Metal + DSpark`):** Throughput leaped to **`74.4 tok/s` (`67.7` at `T = 1.0`)**. Fused Metal kernels cut the 6-token verification round *in half* (`84.0 ms → 41.1 ms`), finally allowing the `3.05×` acceptance length to convert into real tokens per second.

![Figure 2. 2x2 ablation separating fused Metal kernels from speculative drafting on identical bf16 weights, paired with how pass compression and cheap verification multiply.](figures/fig2-ablation-75pct.pdf){#fig-ablation alt="Two-panel graphic: left panel shows 2x2 ablation bars from 30.2 to 74.4 tok/s attributing 63% to fused Metal kernels and 37% to drafting; right panel diagrams how fused kernels shrink pass latency while drafting shrinks pass count." layout="portrait" width="full"}

On our original single-stream profile — and across the unified 2×2 Shapley decomposition (`63%` at `T=0`, `67%` at `T=1`, and up to `75%` on the early short-code check) — **the majority of the speedup came from the fused Metal kernels, not the drafter**. Those kernels collapsed dozens of tiny Python-dispatched ops into single GPU launches, read the KV cache in place without copying, fused the short-convolution taps, and most importantly *reused active MoE expert weights across candidate rows* during multi-token verification.

Once verification became cheap, upgrading the drafter from bundled DSpark (`cap = 5`, `3.05` accepted/round) to Inco AI's block-diffusion **DFlash 2** (`cap = 7`, `4.43` accepted/round) pushed greedy mean throughput straight to **`96.5 tok/s`** (`80.7` at `T = 1.0`) — knocking on the door of 100 tok/s, while exposing why we needed a strict quality contract before pushing any further.

## Quality as a Contract {#quality-contract desc="The 4-tier verification harness, why prompt chunking diverged at token 9, and visual KL divergence"}

Modifying Metal kernels and weight precision without a test bench is a wild way to live, and sadly I am not that wild. Eyeballing a few chat replies tells you almost nothing: a broken kernel or sloppy quantization can produce fluent, confident English while quietly corrupting probabilities on edge cases, tool calls, or code.

So before optimizing any further, I built an automated **4-tier verification harness** (`inkling-bench`)[An *evaluation harness* runs candidate kernels beside stock `mlx-vlm` on fixed prompts, checking layer parity, probability drift, and auto-graded coding and math tasks.]{.aside} that judges every candidate strictly against unmodified stock `mlx-vlm` running released `bf16` weights. Nothing ships unless it clears all four tiers.

| Tier | Name | What It Actually Checks | Pass Gate |
| :---: | :--- | :--- | :--- |
| **1** | Kernel causality & parity | Built-in `selftest`, `tree_selftest`, and 48-visit layer parity at widths `M = 1, 4, 8` and `TREE` | Bit-exact (`max_abs = 0.0`) on untouched `bf16` |
| **2** | Full-vocab probability drift | Teacher-forced KL divergence (stock vs. cand), perplexity delta, and top-1 flips across 4 corpora (`M = 1, 4, 8`) | Mean `KL ≤ 0.005`, `abs(PPL delta) ≤ 0.5%`, **0** large flips (`> 0.50` nats) |
| **3** | Speculative rollouts (`T=0` & `T=1`) | SpecPilot `token_force` on greedy rollouts plus 12-rollout stock-NLL non-inferiority at `T = 1.0` | `0` large-margin events; `T = 1.0` NLL `z < 2.0` |
| **4** | Downstream capability suite | 22 auto-graded tasks: 8 executable Python unit tests, 6 multi-step math, 4 strict JSON/tool schemas, 4 >4k long-context needles | Zero regressions vs. baseline (`20/22` live; shipped **`22/22`**) |

: Table 2. The 4-tier quality contract enforced against unmodified stock `mlx-vlm` on released `bf16` weights. {#tbl-tiers layout="full"}

### Why Stock MLX Diverged at Token 9 (and Why Chunk Size Matters)

Building the harness immediately taught a humbling lesson about floating-point arithmetic on GPUs. When we compared stock `mlx-vlm` against itself on the 4,528-token `long_code` prompt, **stock MLX chose a different ninth token** simply because we changed the prefill chunk size from `256` tokens to `512` tokens.

Nothing was buggy. Matrix multiplications in `bfloat16` are not strictly associative: splitting a 4.5k prompt into 256-token tiles versus 512-token tiles accumulates dot products in a slightly different reduction order, shifting final logits by a few thousandths. At token 9 of `long_code`, two candidate tokens sat nearly tied, so that tiny prefill rounding difference nudged the winner from one token to the other — and once greedy decoding picks a different token 9, every subsequent token branches down a different trajectory. When we locked prefill chunking to the server's 512-token chunks, stock MLX and DFlash 2 matched **all 128 greedy tokens identically** across all four workloads. The lesson stuck: hold prefill chunking constant in your oracle, or you will chase floating-point ghosts all afternoon.

### Visualizing KL Divergence: How Tier 2 Caught Naive 8-Bit

Good thing I spent time on Tier 2. On the very first quantization test — blindly converting all dense layers of the model to 8-bit (`target_bits = 8`) — the greedily generated prose looked completely fine at a glance, and throughput landed at `95.6 / 87.9 tok/s` (actually *slower* than `bf16` at `T = 0` because calibration had to drop `max_draft` from 7 down to 3).

Tier 2 failed it immediately. Mean KL divergence jumped across the board, **peak KL spiked 10× (`0.019 → 0.193 nats`)**, and the harness flagged a **0.629-nat top-token flip**. That was suspicious.

What does a `0.193-nat` KL spike actually *look* like inside the model? Think of **Kullback–Leibler (KL) divergence**, `D_KL(P_stock || P_cand)`, as the extra surprise — measured in natural-log units called *nats* — you suffer when the quantized model predicts a different probability distribution over the 200,000-token vocabulary than the true `bf16` model. If the probability bars match, `KL = 0`. When quantization scrambles the probabilities, KL spikes.

Figure 3 shows this directly using real measured logits from our `systems_prose` test passage. At **Position 4** — right after the prefix `"Looped transformers de"` — the ground-truth `bf16` model puts **`22.1%`** probability on `"compose"` and **`11.8%`** on `"coding"` (a comfortable `0.629-nat` log-odds lead). Naive 8-bit quantization collapses `"compose"` down to `12.7%` and boosts `"coding"` to `15.1%`, **flipping the #1 token** (`KL = 0.1929`). Even quantizing *only* `k_proj` to 8-bit on top of our final Candidate C causes KL at Position 4 to jump **15×** (`0.0045 → 0.0675`, pushing passage mean KL to `0.00589`, above the `0.005` gate). Keeping `k_proj` in `bf16` (Shipped Candidate C) leaves the bars almost superimposed on Stock `bf16` (`21.3%` vs `13.2%`, `KL = 0.0045`).

![Figure 3. Measured per-token KL divergence across 127 tokens of systems prose (top) and zoomed next-token probabilities at Position 4 showing Naive 8-bit flipping 'compose' to 'coding' while Candidate C preserves Stock bf16.](figures/fig3-kl-divergence-visual.pdf){#fig-kl alt="Two-panel plot: top shows per-token KL divergence spiking to 0.193 nats at position 4 under Naive 8-bit and 0.067 under quantized k_proj while Candidate C stays flat; bottom compares probability bars for compose, coding, myst, couple across Stock bf16, Candidate C, and Naive 8-bit." layout="portrait" width="full"}

## What Didn't Work {#dead-ends desc="Table of rejected hypotheses plus the 32-slot fixed-grid Rust/C++ Metal schedule"}

[Every candidate in Table 3 faced a hard release bar: ≥3% repeatable verification speedup across rotated AC-powered blocks AND full pass on all four quality tiers. Almost every clever idea failed.]{.aside}I thought I had some intuition about GPU kernels. Proven wrong again — repeatedly. Between hitting `96.5 tok/s` with DFlash 2 and actually breaking 100 tok/s cleanly on both short code and sustained chat, we tested seven plausible optimizations and rejected every single one of them on the hardware.

| Attempted Optimization | Hypothesis | Measured Outcome (M3 Max) | Why It Failed | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Naive 8-bit (`target_bits=8`)** | Halving dense bytes should speed up decode | `95.6` T=0 (slower than `bf16`), `0.629`-nat flip | Forced `cap=3`; corrupted `k_proj` & Tier 2 KL (`0.193` peak) | ✗ Reject |
| **Wider MoE expert tile (5–8 routes)** | Share packed weight reads across more routes | **16.7%–19.5% slower** across every prompt | Extra tile registers wrecked GPU occupancy on M3 Max | ✗ Reject |
| **Adaptive draft cap (5 or 7)** | Drop cap to 5 when recent acceptance dips | `+1.6%` (`95% CI [-1.7%, +6.4%]`) | Missed `+3%` gate; CI included a real slowdown | ✗ Reject |
| **Intuit DSpark & 8-bit drafter** | Stronger or higher-precision draft backbone | DFlash 2 beat Intuit on 7/8 cells; 8b `-3.0%` math | Higher draft latency outweighed tiny acceptance bumps | ✗ Reject |
| **`K=32` candidate lattice** | Wider top-K set should lift chat acceptance | `47–72 tok/s` chat; **FAIL** stock NLL (`+0.058`) | Overlap barely moved (`71.0% → 71.2%`); breached quality gate | ✗ Reject |
| **Fused gate + up MoE projections** | Read hidden input once for both projections | Shared-input `8–15%` slower; joined `-0.3%..+2%` | Split-SIMD & register pressure erased the `0.29 ms` gain | ✗ Reject |
| **32-slot fixed-grid verifier (standalone)** | Cut 64 route slots/tile to 32 via Rust/C++ | **1.64%–2.47%** verify time saved (`bit-exact`) | Clean, real saving, but missed the standalone `≥3%` gate | ✗ Standalone (→ Reused!) |

: Table 3. Every rejected experiment during the sub-100 TPS trough, measured against the installed `bf16` + DFlash 2 baseline. {#tbl-dead-ends layout="full"}

The **wider MoE expert tile** hurt my ego the most. Widening the Metal MoE tile to process 5–8 expert routes together cut packed weight reads by roughly 8% and matched the baseline bit for bit across more than 2,000 kernel launches. Promising, right? Wrong — it was **17–19% slower on every single test** against the baseline. Reaching into Apple's Metal optimization docs and developer forums explained why: on M3 Max's 40-core GPU, the extra registers required by our wider tile spilled occupancy off a cliff, completely swamping the 8% memory savings.

### Inside the Rust–C++–Metal 32-Slot Fixed-Grid Schedule

One rejected standalone experiment deserves a closer look because its architecture became the backbone of our final win.

When Inkling-2-Mini verifies 8 candidate tokens (`M = 8`), each token picks `top_k = 8` out of `128` experts — up to **64 route invocations** per layer visit. In the default `mlx-dspark` schedule, Metal dispatches a padded 64-slot grid across the output tiles, leaving many slots empty or fragmented because consecutive draft tokens share experts (on average only ~26–30 distinct experts fire out of 128).

To compact that work without Python overhead, we built a **three-layer Python → Rust → Objective-C++/Metal fixed-grid bridge** (`inkling_metal` / `fixed_grid`):

1. **Deterministic Rust planner (`planner.rs`):** Packs the layer's dimensions, quantization bit-width (4-bit NVFP4 or 8-bit MXFP8), and active slot budget into a flat, validated **32-byte C-ABI dispatch record** (`#[repr(C)]`, zero heap allocation, verified by standalone Rust ABI unit tests).
2. **GPU-resident route compaction:** Instead of syncing expert IDs back to the CPU to build a ragged schedule, a tiny Metal pass compacts the 64 `(token, expert)` pairs on-GPU into a tight **32-slot active run-list** grouping rows that hit the same expert.
3. **Direct Objective-C++ `mx::Primitive` dispatch (`bridge.cpp`):** Reads that 32-byte record directly inside MLX's Metal command encoder, launching fixed 32-slot `up`, `gate`, and `down` kernels with zero per-call Python graph construction.

Standalone, it passed **bit-exact parity** across all widths `1..8` and 24/24 generation pairs, trimming width-8 verification from `41.84 → 41.15 ms` on chat and `41.38 → 40.61 ms` on short code (**1.64%–2.47% saved**). That fell just shy of our 3% standalone merge bar — so we did not ship it by itself. Instead, we took that exact 32-slot GPU compaction and `mx::Primitive` command-encoder pattern straight into the next phase, fusing the *entire* MoE + SwiGLU + short-convolution pipeline around a single L2-resident scratch buffer.

## Scraping Past 100 TPS {#scrape-through desc="M3 Max roofline autopsy, MegaMoESConvOp, ONE-SYNC GPU sampled tree, k_proj precision, and the 1-ULP parenthesis bug"}

[The M3 Max theoretically advertises 400 GB/s (410 GB/s binned); clean sustained Metal DRAM reads on this machine top out at **329.1 GB/s**. Every latency claim below is anchored to that real ceiling.]{.aside}Getting past 100 tok/s cleanly was not a breakthrough — it was a relentless scrape-through. First, we stopped guessing and profiled every single millisecond of a width-8 verification forward (`41.25 ms` total) against the M3 Max's real **329.1 GB/s** Metal DRAM ceiling.

![Figure 4. M3 Max measured DRAM bandwidth utilization against the 329.1 GB/s hardware ceiling (left) and the 41.25 ms width-8 verification plus DFlash 2 drafter waterfall (right).](figures/fig4-roofline-anatomy.pdf){#fig-roofline alt="Two-panel hardware diagnostic: left shows lm_head hitting 316 GB/s (96%) while isolated bf16 attention projections stall at 156-177 GB/s (47-54%); right breaks down 41.25 ms verification latency across MoE (21.47 ms), attention (7.54 ms), lm_head (2.75 ms), glue (9.49 ms), and DFlash 2 drafter (4.41 to 3.98 ms)." layout="portrait" width="full" maxh="0.29"}

The roofline autopsy exposed the entire roadmap in five minutes:

- **`lm_head` (`200k` vocabulary)** was completely DRAM-bound at **`316 GB/s` (96% of hardware peak)** — no kernel trick could speed it up without moving fewer bytes.
- **Isolated `bf16` attention projections** (`q_proj`, `k_proj`, `o_proj`) were stalling at **`156–177 GB/s` (47–54% of peak)**, whereas concatenating them (`qkvg`) jumped straight to **`272 GB/s` (83%)**.
- **Big matrix ops** accounted for `31.76 ms` (`MoE 21.47 ms` + `Attn 7.54 ms` + `lm_head 2.75 ms`), leaving **`9.49 ms`** scattered across non-weight glue (loop controllers, short convolutions, norms, residuals, SDPA, and KV bookkeeping), plus **`4.41 ms`** in the DFlash 2 drafter.

So we attacked all four buckets systematically, keeping every piece gated behind the 4-tier quality suite:

### L2-Resident `MegaMoESConvOp` & Lossless Fusions

Taking the 32-slot compaction bridge from Experiment 03, we wrote a single native `mx::Primitive` (`MegaMoESConvOp`) in C++/Metal that encodes compact routing, `up_proj`, `gate_proj`, `softcapped_swiglu`, `down_proj`, and fused `combine + mlp_sconv + residual` inside one command buffer, reusing a single **726 KB L2-resident `MTL::Buffer`** across all 48 looped layer visits. On its own, that shaved `-1.01 ms` per verify pass while staying bit-exact (`max_abs = 0.0`).

Around it, we stacked six lossless Metal fusions targeting the `9.49 ms` glue and the `4.41 ms` drafter: `fused_kv_sconv_head_prep` (pre-transposed K/V), `fuse_qrsg` (merging `[q; r; sink; gate]` so attention projections stop stalling at 50% bandwidth), `batched_ctrl_norm_3` (fusing all three loop controllers + RMSNorms), `lazy_sink_kv`, lowering `PACKED_MIN_KEYS` from `1024 → 64` (so packed attention fires even on short prompts), and fusing DFlash 2's grouped convolution + single-pass K/V (`4.41 → 3.98 ms`). Fusions that starved M3 Max's 40 GPU cores (`mlp_ctrl_norm_1`, `fused_attn_res_norm`) or thrashed SLC (`concurrent_ug=True`) were measured and cut.

### ONE-SYNC GPU Sampled Tree for `T = 1.0`

At greedy `T = 0.0`, our kernels and DFlash 2 were already flying. At real-world **`T = 1.0`** sampling, however, linear speculative chains lagged behind (`80.7 tok/s` vs. `96.5` greedy). Why? Because at `T = 1.0`, multiple next tokens carry real probability. Putting all 7 draft slots on one straight chain bets the entire round on a single dice roll: one early rejection at position 2 throws away all 5 remaining guesses.

The fix is a **mathematically lossless ONE-SYNC GPU sampled tree**[At `T = 0.0`, greedy decoding has one winner per step. At `T = 1.0`, entropy opens up and a straight chain guesses wrong early and wastes its tail.]{.aside} (`N = 7` draft nodes, `max_branch = 3`) using Sequoia-style *without-replacement* tree rejection sampling:

- **Same 8-row verification pass, smarter geometry:** Instead of verifying one 7-token chain, we spend the exact same 8 rows on a small branched tree (say, trying both `"fast"` and `"M3"` as siblings after `"the"`).
- **Zero mid-round CPU sync:** The tree is sampled *on the GPU* inside `@mx.compile` and launched asynchronously with `mx.async_eval`, so Python builds the 48-visit target verification graph while the GPU is still drafting the tree.
- **512 bytes, not 6.4 MB:** Rather than copying `[8 × 200,000]` full-vocabulary probabilities back to the CPU (`6.4 MB` every round), we gather only `p_target` on the drafter's top-16 candidate lattice (`8 × 16` floats = **512 bytes**!). If the first child is rejected, we test its sibling against the exact without-replacement residual distribution `p_res = norm(max(0, p_target - p_draft))`.
- **Proven zero bias:** Verified by 20,000-draw Monte Carlo testing (`chi-squared = 32.36` on `df = 31`) and 12-rollout stock-NLL non-inferiority (`0.4343` tree vs. `0.4298` chain, `z = 0.054`). On untouched `bf16` (Candidate A), adding Turbo + GPU sampled tree lifted `T = 1.0` mean throughput from **`80.7 → 87.3 tok/s`** (`+6.6 tok/s`, and chat prose from `58.2 → 67.2 tok/s`).

![Figure 5. Fragile linear speculative chain at T=1.0 versus the ONE-SYNC GPU adaptive without-replacement tree testing siblings via exact residual rejection sampling in the same 8-row pass.](figures/fig5-sampled-tree.pdf){#fig-tree alt="Side-by-side diagram showing a linear chain discarding 5 guesses after one early rejection versus a 7-node branched GPU tree committing 4 tokens via sibling fallback with exact residual rejection sampling." layout="portrait" width="full"}

### Selective Precision: Quantize `lm_head` & `qvgo`, Protect `k_proj`

Via the roofline check, `lm_head` saturated 96% of DRAM bandwidth while isolated `bf16` attention projections stalled near 50%. Quantizing `lm_head` to affine 8-bit (`gs64`, keeping scales and biases in `fp32`) and sharing that single quantized head with DFlash 2 saved **521 MB** of unified memory, pushed greedy throughput over the psychological line (`100.1 tok/s`, Candidate B), and produced the *exact* same `token_force` mismatch rate (`4/576`, `0.090` max margin) as stock `bf16`. So, that works!

Doing the same affine 8-bit quantization (`gs32`) for `q_proj`, `v_proj`, `gate_proj`, and `o_proj` cut attention memory traffic further — pushing **Candidate C (`qvgo8`) to `106.0 tok/s` greedy and `92.5 tok/s` sampled** — provided **`k_proj` stayed in `bf16`**.

Why is `k_proj` uniquely fragile in Inkling-2-Mini? Two architectural quirks amplify key quantization error: first, `k_proj` outputs feed a 4-tap depthwise short convolution (`k_sconv`) and L2 clipping *before* computing every `Q·K^T` attention score; second, Inkling loops layers 6–17 three times per token, compounding any dot-product distortion across 48 visits. As Figure 3 proved directly, quantizing `k_proj` on top of Candidate C spikes Position-4 KL **15×** (`0.0045 → 0.0675`), doubles passage mean KL (`0.00317 → 0.00589`, failing Tier 2), and pushes the model right back toward the `0.63`-nat flip we rejected in Naive 8-bit. Leaving `k_proj` in `bf16` costs almost nothing in memory bandwidth (it is a narrow grouped-query projection with `n_kv < n_heads`) while keeping Candidate C at **0 large mismatches** across Tiers 2 and 3 and **`22/22` (100%)** on Tier 4.

### The 4-in-590,000 Parenthesis Bug

On the way to 48-visit bit-exactness, we ran into a fun (!!) bug. Our first build of `MegaMoESConvOp` looked clean, fast, and sane — except Tier 1's 48-visit parity test flagged a tiny output mismatch on a single layer.

Hunting it down led straight to line 135 of `turbo_softcapped_swiglu`. In Python, `mlx_vlm` evaluates the softcapped activation left-to-right: `(((tg * sig) * tanh(u / 25)) * 25)`. Our Metal shader had written `(tg * sig) * (tanh(u / 25) * 25)` — mathematically identical in real arithmetic, completely different in IEEE-754 floating point.

That single pair of parentheses shifted **4 out of 590,000 floats by 1 ULP** (one unit in the last place). Normally 1 ULP is harmless dust. In a 128-expert Mixture-of-Experts model, 1 ULP was enough to tip a near-zero router tie downstream, swapping which expert fired on a subsequent visit and causing the entire output to drift. Moving the parentheses to match left-to-right order dropped all 48 visits (`M = 1, 4, 8`, and `TREE`) to **`max_abs = 0.0` (`bit_eq = True`)**. So much fun.

![Figure 6. Side-by-side float32 evaluation order in turbo_softcapped_swiglu showing how right-grouped multiplication shifted 4 of 590,000 floats by 1 ULP and flipped an MoE router tie, whereas left-to-right parity restored bit-exact 48-visit execution.](figures/fig6-ulp-ghost.pdf){#fig-ulp alt="Two-row flowchart comparing right-grouped vs left-to-right float32 multiplication in turbo_softcapped_swiglu, showing 4/590,000 1-ULP shifts flipping an MoE router tie before the fix and 0 diffs (max_abs=0.0) after." layout="portrait" width="full"}

## Pareto Frontier & Unsloth `b12649` {#pareto-unsloth desc="Final Pareto frontier across Candidates A, B, C and quiet-host check of Unsloth llama.cpp b12649 on Metal"}

[Unsloth `b12649` also fixed the `f_rnn` AtomicChat drafter tensor-shape crash that failed on `b12629`, and trimmed 4,347-token prefill by 16% (`14.55 s → 12.21 s`).]{.aside}Combining all four pieces — `MegaMoESConvOp`, the lossless Metal fusions, the ONE-SYNC GPU sampled tree, and precision-gated `qvgo8` with `k_proj` kept in `bf16` — produced a clean three-point Pareto frontier, every arm passing all four quality tiers on a quiet host (also important: an earlier benchmark caught a stray `clang` build spiking load average to `200`, which dropped Candidate A by 15 tok/s until we added a host-load guard and re-measured cleanly).

| Candidate | Precision & Weights | `T=0` | `T=1` | `ms/r` | Tier 2 (`M=8` KL / PPL) | Tier 3 (flips / `z`) | Tier 4 |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| Installed baseline | Untouched `bf16`, chain | 96.5 | 80.7 | 45.9 | Ref | Ref (`0.69%`) | 20/22 |
| **Cand A: Turbo `bf16`** | 100% untouched `bf16` | 99.1 | 87.3 | 44.1 | `0.00186` / `+0.06%` | `0` / `z=0.05` | 21/22 |
| **Cand B: Turbo `head8`** | `lm_head` 8b `gs64` (-521 MB) | 100.1 | 88.2 | 43.1 | `0.00187` / `+0.06%` | `0` (`0.69%`) | 21/22 |
| **Cand C: Turbo `qvgo8`** | **+ `q/v/gate/o` 8b, `k_proj` bf16** | **106.0** | **92.5** | **40.4** | **`0.00239` / `-0.08%`** | **`0` / `z=0.04`** | **22/22** |

: Table 4. Final Pareto frontier on Apple M3 Max (256 tokens, quiet host) with 4-tier quality verification against unmodified stock `mlx-vlm`. {#tbl-pareto layout="full"}

Just as Candidate C went live on my local server (`local.inkling-mlx` on `:18129`), Unsloth shipped `llama.cpp` **`b12649-mix-c7059d6`** with a wave of Inkling-2 fusion PRs (`#400–#418`). Fair is fair — I downloaded the macOS arm64 binary, stopped my MLX servers so the M3 Max sat completely quiet, and benchmarked `b12649` on the exact same four prompts (Experiment 07).

The result was instructive. Unsloth `b12649` genuinely improved Metal prefill by **16%** on the 4.3k prompt (`14.55 s → 12.21 s`), loaded both DSpark drafter formats cleanly, and bumped short-code greedy decode up to **`41.0 tok/s`** (`38.4` mean greedy / `34.4` mean sampled with DSpark `n_max = 2`, vs. `28.3 / 27.8` with DSpark off). Why did it stall below 41 tok/s while MLX Turbo hit 106 tok/s? Because PRs `#400–#418` targeted **`ggml-cuda`**, not Metal — and on Metal, `llama.cpp` still hits the exact multi-row verification wall we saw in Experiment 01 (raising `n_max` from 2 to 7 actually slowed `b12649` *down* from `35.7 → 28.8 tok/s`).

## What Actually Mattered {#takeaway desc="Closing engineering takeaways from 26.5 to 106.0 tok/s on Apple Silicon"}

Looking back across ten isolated experiments, four lessons carried all the weight:

1. **Measure on one quiet-host ruler.** Switching between 192-token and 256-token runs, `T=0` and `T=1`, or ignoring background builds turns optimization into astrology. One fixed script and a host-load guard made every real gain obvious and exposed every fake one.
2. **Speculative decoding only pays off once verification is cheap.** On identical `bf16` weights, adding a drafter without fused Metal kernels barely moved the needle (`30.2 → 35.8 tok/s`) because verification ballooned to `84 ms`. Fusing the Metal kernels cut that in half (`41 ms`), letting DFlash 2 and the GPU sampled tree do their job.
3. **Never ship a speed win without a probability contract.** Without Tier 2 KL divergence and Tier 1 48-visit bit-exact checks, we would have shipped both a `0.63`-nat top-token flip in `k_proj` and a 4-in-590,000 ULP parenthesis bug in `turbo_softcapped_swiglu`. Both looked completely fine to the naked eye.
4. **Hardware beats intuition.** Wider MoE tiles, fused gate+up projections, adaptive draft caps, and wider `K=32` lattices all sounded smart on paper and lost on the M3 Max. Reading the real `329.1 GB/s` roofline — and surgically cutting bytes only where bandwidth was saturated while protecting `k_proj` — is what turned a 26 tok/s curiosity into a 106 tok/s daily driver that finally earned its spot on my MacBook.
