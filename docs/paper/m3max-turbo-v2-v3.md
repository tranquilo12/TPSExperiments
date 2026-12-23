---
title: "Turbo v2/v3, D-Cut, and 16k Scaling on Metal"
subtitle: "Speeding up the chat benchmark on one M3 Max, and what a reasoning-channel audit revealed"
eyebrow: "Apple Silicon Inference · Part II"
author: "Shriram Sunder"
date: "November 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Apple Silicon Inference · Part II"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "Turbo v2 vs v3, depth-scaled D-Cut, token-split replays, and 16k KV8 scaling."
---

::: {.pagebreak}
:::

Waiting roughly three seconds for 256 tokens of `Chat` benchmark decoding at 84.63 tok/s lags noticeably behind our 100+ tok/s code and math runs. Worse, we had not yet checked whether those 256 tokens even reached a visible answer. In [Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/), selective 8-bit attention pushed `Inkling-2-Mini` past 100 tok/s across code and math on a single M3 Max, leaving the roofline-explanation prompt (`Chat`) as the lone holdout. Could we speed up drafting and prune low-value side branches inside the [**Turbo**](https://shriramsunder.com/writing/glossary/#gloss-turbo) custom-kernel runtime without losing answer fidelity?

[**Timing.** Clock starts after prompt read. Output counts include token 1; see [decode speed](https://shriramsunder.com/writing/glossary/#gloss-tok-per-sec). A token is ~¾ of a word.]{.aside}On November 29, we ran a new paired benchmark comparing **Turbo v2** and **Turbo v3** atop Part I’s selective 8-bit Candidate C weights. Unlike Part I Experiment 02 (which rejected an 8-bit drafter *backbone* against the 4-bit model), the script here set a separate 8-bit projection flag without isolated re-timing. Qwen4 later re-tested an 8-bit drafter cleanly. Both versions already used [D-Cut](https://shriramsunder.com/writing/glossary/#gloss-d-cut) to skip low-scoring draft branches; v3 added a GPU tree builder, a smaller draft vocabulary, and depth-scaled pruning during sampling. Greedy mean speed climbed from **107.84 to 113.05 tok/s**, led by the largest greedy gain on `Chat`. A separate November 30 audit later showed 256-token runs stayed inside the [reasoning channel](https://shriramsunder.com/writing/glossary/#gloss-reasoning-channel) rather than visible prose.

## How much faster was v3? {#roadmap desc="Paired November 29 speed jump across greedy and sampled modes."}

Before comparing numbers, one protocol change separates this run from Part I. For long code, we expanded the input prompt from 4,528 tokens in [Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/) to 6,214 tokens, ruling out a direct speed subtraction against Candidate C. We timed both Turbo versions back-to-back in one session. The November 29 greedy gain (+4.83%) comes from two runs per arm with no confidence interval. Prior-day v2 alone averaged 112.17 tok/s (**4.0%** above the paired baseline), so pairing reduces session drift rather than holding it strictly constant.

At temperature zero (*T*~0~, **greedy**), the model picks the single most likely next token. At temperature one (*T*~1~, **sampled**), it draws randomly according to token probabilities. Table 1 summarizes four-prompt mean [decode speed](https://shriramsunder.com/writing/glossary/#gloss-tok-per-sec).

| Mode | v2 tok/s | v3 tok/s | Change |
| :--- | ---: | ---: | ---: |
| Greedy *T*~0~ | 107.84 | 113.05 | +4.83% |
| Sampled *T*~1~ | 101.38 | 105.60 | +4.16% |

: Table 1. Four-prompt mean decode speed on November 29 (256 output tokens per run, one request at a time). {#tbl-speed layout="full"}

On the paired `Chat` prompt specifically, greedy decode climbed from **85.57 to 93.82 tok/s**.

## Two ways to get faster {#veins-1-2 desc="Round time versus accepted tokens per round on each prompt."}

[**Short code.** In the first v3 run, 66 rounds supplied 255 of 256 tokens. Including the prompt-supplied token gives 256/66 (3.88); excluding it gives 255/66 (3.86).]{.aside}As Part I’s round-cost rule (total round time divided by emitted tokens) showed, [speculative decoding](https://shriramsunder.com/writing/glossary/#gloss-speculative-decoding) accelerates generation in two distinct ways: either return **more tokens per round**, or make **each round finish faster**. Separating both axes reveals why different prompts improved differently.

On short code’s first run, v3 averaged **3.88 tokens per round** versus 3.66 for v2; that extra accepted output outweighed a small uptick in round time. On long code, both versions kept the same **3.94 tokens per round**, while mean round time fell from 38.52 to 37.85 ms. The `Chat` benchmark improved on *both* axes simultaneously. Note that Table 2 pairs two-run mean round times with first-run token ratios, so those ratios explain the direction of each change approximately.

| Per round | v2 ms | v3 ms | v2 tokens | v3 tokens |
| :--- | ---: | ---: | ---: | ---: |
| Short code | 34.85 | 35.49 | 3.66 | 3.88 |
| Long code | 38.52 | 37.85 | 3.94 | 3.94 |
| Math | 36.22 | 35.30 | 5.02 | 5.12 |
| Chat | 33.61 | 33.27 | 2.88 | 3.12 |

: Table 2. Greedy round times average both November 29 runs. Token ratios use the first run and include the first prompt-supplied token. {#tbl-rounds layout="full"}

Under sampling (*T*~1~), Figure 1 plots speed change by workload: long code led at **+11.11%**, chat rose **+7.04%**, and sampled math was the lone slowdown (crimson).

![Figure 1. Percentage change in decode speed for Turbo v3 versus Turbo v2 on each workload. Sampled math was the only slowdown.](figures/part2-fig1-roadmap-spine.pdf){#fig-roadmap-spine alt="Change in decode speed · v3 vs v2 (%)" layout="portrait" width="full"}

## What changed between Turbo v2 and v3? {#changes desc="Draft vocabulary, GPU tree builder, and D-Cut thresholds."}

[**Trees and depth.** A row holds one token; a tree explores alternatives ([sampled tree](https://shriramsunder.com/writing/glossary/#gloss-sampled-tree)). Depth counts steps from the start.]{.aside}We kept the target model and its weights fixed in memory and changed three things around the [drafter](https://shriramsunder.com/writing/glossary/#gloss-dspark-dflash): a **compact 65,536-token draft vocabulary**, a custom [Metal](https://shriramsunder.com/writing/glossary/#gloss-metal) **GPU tree builder**, and depth-scaled **[D-Cut](https://shriramsunder.com/writing/glossary/#gloss-d-cut)** pruning during sampling. The shortlist combines tokenizer order with successor-codebook vector norm; Part III later replaces it with an empirical frequency list. At runtime, it appends up to 2,048 distinct prompt tokens and falls back to all 200,058 tokens whenever more than 5% of input tokens are non-ASCII.

Each Table 3 cutoff thresholds a score computed before target verification, and both greedy and sampled modes always exempt the root and first child from pruning. Under greedy decoding *T*~0~, D-Cut compares cumulative path probability along the drafted branch against 0.25 in v2 or 0.20 in v3. Under sampling *T*~1~, it compares a pre-draw score estimate: parent cumulative proposal probability times the largest remaining candidate probability. That estimate is independent of the slot’s random draw, checked against 0.12 in v2 or 0.08 multiplied by 1.35 per depth level in v3.

| Setting | v2 | v3 |
| :--- | :--- | :--- |
| Draft vocabulary | All 200,058 tokens | 65,536 plus up to 2,048 distinct prompt tokens |
| Tree builder | Standard path | Custom Metal GPU program |
| Greedy cutoff | 0.25 at every depth | 0.20 at every depth |
| Sampled cutoff | 0.12 at every depth | Start at 0.08, multiply by 1.35 per level |

: Table 3. Exact configuration differences between Turbo v2 and Turbo v3. Both versions already enabled D-Cut; only v3 scaled the sampled cutoff with depth. {#tbl-settings layout="full"}

Because three settings moved together, Table 1 cannot isolate any single lever. We timed the target model alone (no drafter) to see where extra checked rows cost GPU time. Figure 2 compares linear chains against branching trees across two to eight rows at 128 context tokens.

![Figure 2. Target verification time without the drafter at 128 input tokens. Each median uses seven checks after three warm-ups.](figures/part2-fig2-dcut-ladder.pdf){#fig-dcut-ladder alt="Target time at 128 context tokens · ms" layout="portrait" width="full"}

Table 4 splits that eight-row jump by component. Checking extra rows barely moves vocabulary scoring; nearly all added cost lands inside the [mixture-of-experts](https://shriramsunder.com/writing/glossary/#gloss-moe) layers, because each extra token wakes additional specialist networks from memory.

| Target operation | One row (ms) | Eight rows (ms) |
| :--- | ---: | ---: |
| Specialist networks (experts) | 7.506 | 21.334 |
| Output layer (score vocabulary) | 1.605 | 1.631 |

: Table 4. Isolated target costs at 128 input tokens. Extra rows cost most inside the experts; these separate timings do not sum to a full round. {#tbl-costs layout="full"}

## What could a cut save on chat? {#vein-3 desc="Masking low-scoring rows and early-stop round traces."}

[**How a cut ends a round.** If [D-Cut](https://shriramsunder.com/writing/glossary/#gloss-d-cut) hides the target’s chosen branch, the target emits that token and stops the round early.]{.aside}We timed the target alone on an eight-row tree, with 71 prompt tokens and 127 output tokens fixed at 198 total. For each active row count, we timed 11 checks after two warm-ups. Switching off four rows cut the median from **33.41 to 28.49 ms**. In a separate replay of the expert calculations, the median fell from 19.89 to 15.19 ms across nine replays per row count after two warm-ups.

Compare that isolated target timing with Table 2’s **33.27 ms** full v3 chat round (which includes the drafter). Because [active width](https://shriramsunder.com/writing/glossary/#gloss-dcut-inflation) (rows checked after D-Cut) fluctuates across rounds, isolated timings cannot pin down drafter cost alone. Yet they show how strongly pruning cuts expert work.

A separate v3 chat trace exposes the downside of aggressive pruning: **75 of 82** greedy rounds ended early. In **19** cases, D-Cut hid the very branch the target ended up choosing; the target still supplied the correct token, ending the round on the spot. Every one of those 19 replays without the cut emitted more tokens.

Because the November 29 archive saved aggregate timings and split positions without raw token IDs (`chat-diagnosis/runtime.json`), a separate **November 30 reproduction** checked which output channel those 256-token runs actually generated. All **28** reproduced baseline runs stayed entirely inside internal reasoning before emitting visible text. Longer 768-token runs across four chat prompts separated three greedy regimes: **131.70 tok/s** echoing the prompt, **72.83 tok/s** in steady reasoning, and **84.02 tok/s** pooled once visible prose began.

Separately, four direct visible-prose prompts ran **75.31–85.46 tok/s** greedy and averaged **80.77 tok/s**, with **85.46 tok/s** on `chat_prose` and **74.10 tok/s** across five sampled seeds. Do not equate 85.46 tok/s directly with Part I’s 84.63 tok/s: Part I did not save output text and the November 30 reproduction stayed inside the [reasoning channel](https://shriramsunder.com/writing/glossary/#gloss-reasoning-channel). Thus the **85.57 → 93.82 tok/s** jump applies to the `Chat` benchmark, while visible technical prose remained below 100 tok/s.

## Did the answers change? {#rejected desc="First-split replay positions and 22-task visible grading."}

[**Replay.** The unmodified reference model read inputs in chunks of up to 512 tokens, then scored the shared prefix’s next token.]{.aside}First, we checked mask math directly: switching half the rows off matched unmasked scores exactly across an eight-token and a twelve-token verification batch. Different candidate trees can change batch shapes and floating-point rounding order, so we logged where greedy outputs first diverged (without isolating rounding order as the sole cause).

| Prompt | Shared start | First split | v2 | v3 |
| :--- | ---: | ---: | :---: | :---: |
| Short code | 182 | 183 | mapping | key |
| Long code | 126 | 127 | They | And |
| Math | 256 | None | None | None |
| Chat | 256 | None | None | None |

: Table 5. First greedy split on November 29 (1-indexed; token text from the November 30 replay, leading spaces omitted). None means zero divergence across 256 tokens. {#tbl-match layout="full"}

Both code replays split at the exact positions seen live. On both splits, the unmodified reference agreed with v2, though earlier in each answer both Turbo versions had already drifted from the reference. One practical caveat applies to code grading. Even with reasoning effort set to `none`, all four replays spent all 256 tokens inside reasoning before printing Python. We could inspect token splits, but we could not run generated code. In a separate test of visible answers, v3 passed **22/22 tasks**.

::: {.pagebreak}
:::

## What happened at 16,384 tokens? {#vein-4 desc="KV8 cuts cache memory by 31% while staying near parity."}

[**Evidence limit.** The archived context table supplies these memory and latency figures; raw per-trial logs were unavailable.]{.aside}As prompts grow longer, the [KV cache](https://shriramsunder.com/writing/glossary/#gloss-kv-cache) stores past keys and values so attention avoids recomputing them. Most layers attend only to a sliding window of recent text, while a few global layers look all the way back to token 1. **KV8** stores those global histories in 8 bits instead of 16-bit [bf16](https://shriramsunder.com/writing/glossary/#gloss-bf16).

Figure 3 merges cache memory and eight-row check latency into one side-by-side comparison. At 16,384 tokens, KV8 trimmed cache storage by **31%** (from 800 MB down to 552 MB), a saving on the cache itself, not total GPU memory (weights and workspace stay fixed). Yet eight-row check time edged slightly *slower* under KV8 at 16,384 tokens, reversing the tiny lead seen at the shortest input. Because these tests used different setups than Figure 2 (128 tokens) and the chat diagnosis (198 tokens), they compare bf16 versus KV8 *within each row* rather than isolating context length alone.

![Figure 3. Side-by-side context scaling from 256 to 16,384 tokens: KV cache storage (MB) and 8-row check latency (ms). Compare bf16 versus KV8 within each row only; individual timing records were unavailable for this archived table.](figures/part2-fig3-context-scaling.pdf){#fig-context-scaling alt="Context scaling · KV cache size and 8-row check time" layout="portrait" width="full"}

## Methods, evidence, and what comes next {#methods desc="Test ordering, archive paths, and Part III ceiling preview."}

### Test order and run records

Greedy runs used counterbalanced order `v2, v3, v3, v2`; sampled runs alternated who went first across seeds 42, 137, 999, 2025, and 7777. We counted reasoning tokens and timed decode only.

- **Speed:** `m3max_turbo3_final.json` ([evidence index](https://shriramsunder.com/papers/metal-evidence.html#part-ii)) and `m3max_turbo2_final.json` (prior day).
- **Timings & chat:** `dcut_telemetry_0325.json` (128-tok target), `summary.json`, `denominator_audit.json`, `funnel_and_stages.json`, `chat-followup/summary.json`.
- **Context & splits:** `m3max_optimization_roadmap_graph.html` §3, `20261130T1740Z-code-replay.json.gz`, `20261130T1740Z-code-stock-scores.json`, `tier4-visible.json`. Table 5 adds 1 to 0-indexed splits (182→183, 126→127).

### Where this story goes next

Turbo v3 lifted greedy mean speed to **113.05 tok/s** and moved `Chat` from **85.57 to 93.82 tok/s**. Yet visible prose stayed below 100 tok/s: four direct prompts ran 75.31–85.46 tok/s greedy (mean 80.77, 85.46 on `chat_prose`, 74.10 sampled). Using that 65,536-token draft shortlist left two questions open: how small can the shortlist safely go, and could 4-bit experts, four-user batching, or drafter training beat the M3 Max ceiling? [Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/) tests all four bets with explicit stop gates: pooled perplexity, a four-user forecast, bootstrap training scores, and paired Student’s-*t* intervals. [Qwen4-35B-A3B on Metal](https://shriramsunder.com/writing/qwen4-35b-a3b-on-metal/) then checks which wins survive on a 43 GB hybrid architecture.

::: {.pagebreak}
:::

## Appendix A: Technical Glossary {#glossary .unnumbered desc="Plain-English definitions of Part II terms."}

### D-Cut {#gloss-d-cut}

A rule that skips draft branches whose cumulative path probability (greedy) or pre-draw score estimate (parent cumulative proposal probability times the largest remaining candidate probability, sampled) falls below a cutoff. Both modes always exempt the root and first child. The sampled cutoff can grow with branch depth; skipping work can also drop a useful proposal.

### Sampled tree {#gloss-sampled-tree}

A tree holds several possible continuations. When the target rejects a candidate, another branch can still supply a token.

### Active width {#gloss-dcut-inflation}

The number of positions the target checks after D-Cut. A change in draft scores can increase this number even if the maximum width stays fixed.

### Key and value cache (KV cache) {#gloss-kv-cache}

The model stores information from earlier tokens for later attention calculations. Global KV8 stores the global attention entries in eight bits.

### Speculative decoding {#gloss-speculative-decoding}

A small model proposes several tokens. The target checks them together. A useful proposal lets the target return more text in one round.

### Decode speed (tok/s) {#gloss-tok-per-sec}

Divide output tokens by the seconds spent on generation, excluding prompt processing. Series I headline rates include the prompt-supplied first token; Series II (Qwen4) excludes it. At temperature zero, the model selects the highest score; at temperature one, it samples from the distribution.

### Drafter {#gloss-dspark-dflash}

DSpark and DFlash 2 propose possible continuations. The main model checks their proposals.

### Metal {#gloss-metal}

Apple’s low-level GPU programming framework for Apple Silicon, used by MLX and our custom fused kernels.

### Turbo kernels {#gloss-turbo}

Custom Metal GPU programs engineered to keep active mixture-of-experts weights and routing closer to L2/system cache across multi-token verification rounds.

### Mixture of experts (MoE) {#gloss-moe}

A router selects a few small networks, or experts, for each token. Tokens in the same batch can use different experts.

### Bfloat16 (bf16) {#gloss-bf16}

Brain float 16: a 16-bit number format with wide range and coarse precision. Two nearly tied scores can round to the exact same value.

### Reasoning channel {#gloss-reasoning-channel}

Internal `<think>` tokens emitted before a model writes its visible answer. A 256- or 1,024-token timing cap can end before any visible prose begins.
