---
title: "Turbo v2/v3, D-Cut, and 16k Scaling on Metal"
subtitle: "Where did Turbo v3 save time?"
eyebrow: "Part II · Apple Silicon Inference"
author: "Shriram Sunder"
date: "November 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Apple Silicon Inference — Part II"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "Comparing Turbo v2 and v3, D-Cut pruning, token splits, and 16k KV8 scaling on an M3 Max."
---

::: {.pagebreak}
:::

[**Timing.** The clock starts after the model reads the prompt. The output count includes the first token. A token can be part of a word.]{.aside}Turbo combines specialized graphics programs with settings for the drafter, a small model that proposes tokens. In each round, the main model (target) checks a draft. On 29 November we timed two versions with Inkling-2-Mini on one Apple M3 Max. With one request at a time, the greedy mean rose from **107.84 to 113.05 tokens per second**. The largest greedy gain came on chat.

## How much faster was v3? {#roadmap}

For long code, we expanded the input from 4,528 tokens in [Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/) to 6,214. That change rules out a direct speed comparison with Candidate C. Both versions here used the same four prompts.

Greedy decoding (*T*~0~) takes the most likely token. Sampling (*T*~1~) draws from the token probabilities.

| Mode | v2 tok/s | v3 tok/s | Change |
| :--- | ---: | ---: | ---: |
| Greedy *T*~0~ | 107.84 | 113.05 | +4.83% |
| Sampled *T*~1~ | 101.38 | 105.60 | +4.16% |

: Table 1. Each prompt counts once in the mean. Each run allowed 256 output tokens. {#tbl-speed layout="full"}

Why use this v2 result? A day earlier, v2 averaged 112.17 tok/s. Only the 29 November session put both versions through the same test together.

## Two ways to get faster {#veins-1-2}

[**Short code.** In the first v3 run, 66 rounds supplied 255 of 256 tokens. The benchmark gives 256/66, or 3.88 per round. Excluding the first gives 255/66, or 3.86.]{.aside}On short code, v3 averaged **3.88 tokens per round** against 3.66 for v2 in the first run. Both counts include the first token from prompt processing. The extra output outweighed a small increase in mean round time. On long code, both versions averaged 3.94 tokens per round. The time dropped from 38.52 to 37.85 ms on average.

| Per round | v2 ms | v3 ms | v2 tokens | v3 tokens |
| :--- | ---: | ---: | ---: | ---: |
| Short code | 34.85 | 35.49 | 3.66 | 3.88 |
| Long code | 38.52 | 37.85 | 3.94 | 3.94 |
| Math | 36.22 | 35.30 | 5.02 | 5.12 |
| Chat | 33.61 | 33.27 | 2.88 | 3.12 |

: Table 2. Greedy times average both runs. Counts use the first run and include the first token. {#tbl-rounds layout="full"}

Chat gained on both measures. Mean round time fell and the first run returned more tokens per round. With sampling, the largest percentage gain came on long code (+11.11%), ahead of chat (+7.04%).

![Figure 1. Percentage change in decoding speed on each prompt. Sampled math was the only slowdown.](figures/part2-fig1-roadmap-spine.pdf){#fig-roadmap-spine alt="Change in decode speed · v3 vs v2 (%)" layout="portrait" width="full"}

## What did the speed test change? {#changes}

[**A row** holds one token. A chain offers one path. A **tree** offers alternatives. Its **depth** counts levels from the start.]{.aside}We loaded the target once and kept its programs fixed. We changed the draft vocabulary, the program that builds the tree and the [D-Cut](#gloss-d-cut) rule that skips low-scoring branches.

| Setting | v2 | v3 |
| :--- | :--- | :--- |
| Draft vocabulary | All 200,058 tokens | 65,536 plus up to 2,048 distinct prompt tokens outside the list |
| Build the tree of alternatives | Standard path | Metal program on the GPU |
| Greedy cutoff | 0.25 at every depth | 0.20 at every depth |
| Sampled cutoff | 0.12 at every depth | Start at 0.08, multiply by 1.35 per level |

: Table 3. The last two rows give the D-Cut rule for each mode. The v3 drafter uses the full list when more than 5% of prompt tokens are non-ASCII. {#tbl-settings layout="full"}

Only v3 sampling raised the cutoff with depth. We cannot assign the speed gain to any one change, but we can time the extra rows.

![Figure 2. Target without the drafter, 128 input tokens. Each median uses seven checks after three warm-ups.](figures/part2-fig2-dcut-ladder.pdf){#fig-dcut-ladder alt="Target time at 128 context tokens · ms" layout="portrait" width="full"}

| Target operation | One row (ms) | Eight rows (ms) |
| :--- | ---: | ---: |
| Run the small networks called experts | 7.506 | 21.334 |
| Score the vocabulary | 1.605 | 1.631 |

: Table 4. The extra rows cost most in the experts. These separate timings do not add up to a complete round. {#tbl-costs layout="full"}

## What could a cut save on chat? {#vein-3}

[**How a cut ends a round.** D-Cut can hide a branch. If the target chooses that token, it supplies the token and ends the round.]{.aside}We timed the target alone on an eight-row tree, with 71 prompt tokens and 127 output tokens fixed (198 in all). For each active row count, we timed 11 checks after two warm-ups. Switching off four rows cut the median from **33.41 to 28.49 ms**. In a separate replay of the expert calculations, the median fell from 19.89 to 15.19 ms. We timed nine replays per row count after two warm-ups.

Table 2 gives a mean of 33.27 ms for complete v3 chat rounds, including the drafter. The number of active rows can vary, so these timings cannot isolate the cost of the drafter.

In a separate v3 chat trace, 75 of 82 greedy rounds ended early. In 19 cases D-Cut hid the branch with the token the target chose. The target still returned that token in the same round. All 19 replays without the cut returned more tokens.

## Did the answers change? {#rejected}

We compared each tree with and without a mask to switch off rows. Scores matched on all active rows, four of eight and six of twelve. The two versions could still propose different trees.

| Prompt | Shared start | First split | v2 | v3 |
| :--- | ---: | ---: | :---: | :---: |
| Short code | 182 | 183 | mapping | key |
| Long code | 126 | 127 | They | And |
| Math | 256 | — | — | — |
| Chat | 256 | — | — | — |

: Table 5. On 29 November we recorded where the first greedy runs split. The 30 November replay supplied the token text. Positions start at one. A dash means no split in 256 tokens. We omit leading spaces. {#tbl-match layout="full"}

[**Replay.** The unmodified reference model read the input in blocks of up to 512 tokens. We gave it the common start of each answer and checked its next choice.]{.aside}Both code replays split at the same positions as the original runs. The reference chose the v2 token at both splits. Earlier in each answer, both versions differed from the reference.

Even with reasoning effort set to `none`, all four replays used the 256 tokens for reasoning before any Python appeared. We could compare tokens but could not grade the code. In a separate test of visible answers, v3 passed **22/22 tasks**.

## What happened at 16,384 tokens? {#vein-4}

[**Evidence limit.** The archived context table gives the memory and time figures here. The individual timing records were unavailable.]{.aside}The [KV cache](#gloss-kv-cache) stores information from earlier tokens. Most layers use only recent text, but some can look back to the first token. KV8 stores those longer histories in eight bits instead of sixteen.

![Figure 3. Cache storage at each input length. The standard cache uses the 16-bit bf16 format.](figures/part2-fig3-context-scaling.pdf){#fig-context-scaling alt="Cache size · MB at each context length" layout="portrait" width="full"}

At the longest input, KV8 cut cache storage by **31%**. That saving applies only to the cache because the model weights and work space still use memory.

| Input tokens | Standard (ms) | KV8 (ms) |
| ---: | ---: | ---: |
| 256 | 37.27 | 36.46 |
| 1,024 | 37.41 | 37.73 |
| 4,096 | 37.65 | 37.66 |
| 8,192 | 38.73 | 38.86 |
| 16,384 | 39.98 | 40.63 |

: Table 6. Time to check eight rows. Compare only the two formats in each row. Figure 2 and the chat test used different setups. {#tbl-cache-times layout="full"}

With 16,384 input tokens, the smaller cache took longer to check the same number of rows. At the shortest input, the order reversed. The three tests at 128, 198 and 256 tokens cannot isolate the effect of input length.

## Methods and evidence {#methods}

### Test order

The greedy order was v2, v3, v3, v2. For sampling we alternated the first version across seeds 42, 137, 999, 2025 and 7777. We counted reasoning tokens and timed only decoding.

### Where to check the results

**Speed.** Use `m3max_turbo3_final.json` for both versions on 29 November. Average the four prompt rates for each version and mode. The [evidence index](https://shriramsunder.com/papers/metal-evidence.html#part-ii) gives the greedy rates. The earlier v2 rate comes from `m3max_turbo2_final.json`.

**Time.** The 128-token test appears in `dcut_telemetry_0325.json`. The 30 November chat diagnosis gives mask timings in `summary.json` and the 198-token setup in `denominator_audit.json`. The file `funnel_and_stages.json` records each round. For early stops and matches, see `summary.json` in `chat-followup`.

**Cache.** Section 3 of the archived report gives the measurements for Figure 3 and Table 6. Look for `m3max_optimization_roadmap_graph.html` in the Experiment 11 runs folder.

**Output.** The benchmark in `m3max_turbo3_final.json` counts from zero. Table 5 adds one to each split index (182 to 183, 126 to 127). The reference model read up to 512 tokens per input block.

For token pairs, `20261130T1740Z-code-replay.json.gz` starts at zero. The reference file `20261130T1740Z-code-stock-scores.json` starts at one. For task grades, see `tier4-visible.json`.

[Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/) explains the baseline. [Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/) tests how a smaller draft vocabulary affects the output.

::: {.pagebreak}
:::

## Technical glossary {#glossary .unnumbered}

### D-Cut {#gloss-d-cut}

The drafter assigns scores to possible continuations. The cutoff determines which branches the target can check in this round.

### KV cache {#gloss-kv-cache}

The model saves keys and values from earlier positions. Attention uses them to select information from the preceding text.
