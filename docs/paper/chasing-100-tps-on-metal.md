---
title: "Chasing 100 TPS on Metal"
subtitle: "What took us past 100 tokens per second?"
eyebrow: "Part I · Apple Silicon Inference"
author: "Shriram Sunder"
date: "November 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Apple Silicon Inference — Part I"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "Single-stream Inkling-2-Mini speed, drafter swaps, precision gates, and quality checks on an M3 Max."
---

::: {.pagebreak}
:::

[**Test conditions.** Apple M3 Max, 128 GB, one request at a time. A token can be part of a word. A drafter proposes tokens.]{.aside}Candidate C, our fastest Inkling-2-Mini setup, averaged **105.98 tokens per second** on four greedy tests. With prompt processing, it averaged **81.57 tok/s**.

## Which prompts passed 100? {#unified-baseline}

With llama.cpp, the modified Uncensored model ran at 29.82 tok/s. Its drafter, ngram-mod, proposes tokens from repeated text. Apple’s MLX library ran the base model without a drafter at 30.20 tok/s.

[**Temperature.** Greedy decoding (*T*~0~) takes the most likely token. Sampling (*T*~1~) draws from the token probabilities.]{.aside}With C, math and long code cleared 100 tok/s, while chat reached **84.63 tok/s**. Short code averaged 100.09 (98.97 and 101.21). Sampling averaged 92.48 tok/s across all four prompts.

![Figure 1. Candidate C. The benchmark divides all 256 tokens by decode time. Prompt processing supplies the first token. Counting only the other 255 gives 99.70 tok/s on short code and 105.57 across all four greedy tests.](figures/part1-fig1-spine.pdf){#fig-spine alt="Candidate C · output tokens per second" layout="portrait" width="full"}

## What changed when we added a drafter? {#mechanism}

[**One round.** A small model, the drafter, proposes tokens. The main model, the target, checks those proposals together.]{.aside}Suppose the target accepts two proposed tokens and supplies a third. We get three tokens in one round. Whether that saves time depends on the cost of the check.

We kept the same model in memory and changed the programs that MLX ran on the graphics processor. We combined operations that normally run separately into one Metal program. Engineers call this [kernel fusion](#gloss-kernel-fusion). We timed each setup with and without a drafter called DSpark.

| MLX kernels | Alone | With DSpark | Gain |
| :--- | ---: | ---: | ---: |
| Stock | 30.20 | 35.79 | +5.59 |
| Fused Metal | 46.94 | 74.41 | +27.47 |

: Table 1. Greedy speed in tok/s. The last column gives the gain from adding DSpark. {#tbl-ablation layout="full"}

DSpark returned about three tokens per round in both cases. It added 50.89 ms to a stock round and only 19.74 ms after fusion.

![Figure 2. Mean time per round, including the work of the drafter where present.](figures/part1-fig2-ablation.pdf){#fig-ablation alt="Time per greedy round · ms" layout="portrait" width="full"}

[**So far.** With DSpark, mean round time fell from 84.02 to 41.06 ms. The clock includes both models.]{.aside}We then replaced DSpark with DFlash 2 and raised the draft limit from 5 tokens to 7. Speed rose to **96.52 tok/s**. The log calls this a “chain”, a single path, yet 304 of 486 greedy rounds offered alternatives.

## Which shortcuts failed? {#dead-ends}

[**A row** holds one token. An **expert** is a small network. A **tile** is a block of outputs. A **slot** is a place in the GPU schedule for work on a tile.]{.aside}We needed a 3% saving on eight-row checks. Experiment 03 let one slot handle several tokens and experts. Halving the slots per tile from 64 to 32 cut median chat time from 42.48 to 41.55 ms, a 2.2% saving.

In Experiment 05 two calculations shared one input. At eight rows, each prompt had to save at least 3% of median time in the same session. No session passed. On AC power, sharing was slower on all three prompts.

| Session | Chat | Short code | Water on a cold glass |
| :--- | ---: | ---: | ---: |
| Initial | +22.85% | −4.35% | −41.03% |
| Repeat | −11.46% | +11.03% | +16.97% |
| AC power | +8.09% | +9.98% | +14.75% |
| Control 2, repeat | −5.28% | −7.87% | +0.49% |
| Control 2, AC power | −0.73% | +2.03% | −0.29% |

: Table 2. Change in median time relative to Control 1 in each session. The first three rows show input sharing. Lower is better. {#tbl-shortcuts layout="full"}

We gave the unchanged program one control label, then two. We favor the AC run because its controls agreed more closely on each prompt.

### Could we use fewer bits?

[**Precision.** Attention selects information from earlier tokens. The reference model uses [bf16](#gloss-bf16), a 16-bit format, for this step.]{.aside}We switched to eight bits and cut the DFlash 2 limit from 7 to 3 tokens. Speed fell from 96.52 to 95.59 tok/s. We cannot separate the two effects.

We tested what follows “Looped transformers de” in a fixed passage.

![Figure 3. The endings “compose” and “coding” give “decompose” and “decoding”. C used eight bits for selected weights in each layer and for the output layer.](figures/part1-fig3-kl.pdf){#fig-kl alt="Next token · probability (%)" layout="portrait" width="full"}

Stock bf16 and C chose “compose”, while the broad conversion chose “coding”. All three missed the next token, “couple”.

## Which weights could we compress? {#scrape-through}

[**Draft limit.** A, B and C each allowed seven draft tokens. The output layer in B scores possible next tokens.]{.aside}Turbo combines specialized graphics programs with settings for the drafter. In setup A we used Turbo for the expert calculations and changed how the target checked a tree of sampled continuations. We lowered the threshold for packed attention from 1,024 to 64 keys. In packed attention, several rows share one pass over earlier tokens.

| Setup | Change from previous row | *T*~0~ | *T*~1~ | ms/round *T*~0~ |
| :--- | :--- | ---: | ---: | ---: |
| DFlash 2 | Fused baseline | 96.52 | 80.69 | 45.92 |
| A | Turbo, earlier packing and sampled tree | 99.08 | 87.25 | 44.08 |
| B | 8-bit output layer | 100.11 | 88.16 | 43.11 |
| C | Selected 8-bit attention weights | **105.98** | **92.48** | **40.39** |

: Table 3. Greedy and sampled speed in tok/s, followed by the mean time per greedy round. {#tbl-finalists layout="full"}

With the 8-bit output layer, B averaged 100.11 tok/s. Counting only the 255 tokens from rounds gives 99.72 for B and 105.57 for C. In C, the weights that produce attention keys stayed in bf16. We used eight bits for the query, value, gate and output weights. These help select, filter and combine information from earlier tokens.

::: {.pagebreak}
:::

![Figure 4. Each prompt has equal weight. We counted all 256 tokens per run. C averaged 4.27 tokens per round, or 4.25 without the first token. At each step, shorter rounds more than offset the loss in output per round.](figures/part1-fig4-roofline.pdf){#fig-roofline alt="Greedy output · tokens per round" layout="portrait" width="full"}

On A alone, switching from standard sampling to the sampled tree barely changed speed, from 87.18 to 87.25 tok/s.

## What we checked {#quality-contract}

[**So far.** C cleared the speed target on average. We still needed to check whether it chose the same tokens and could complete the tasks.]{.aside}We gave C and the unmodified base model the same text before each prediction. With eight rows per check, their first choices differed at **6 of 622 positions**.

How close were those choices? The base model supplied the scores for both choices. These scores are called logits before conversion to probabilities. To measure the gap, we subtracted the score for C’s choice from the score for the base model’s choice. The largest gap was 0.27, below our limit of 0.5.

| Check on C | Result | What it measures |
| :--- | ---: | :--- |
| Mean KL divergence (nats) | 0.002388 | Average difference between token distributions |
| Maximum KL divergence (nats) | 0.138711 | Largest difference at one position |
| Disagreements above 0.5 | 0 | Changes despite a clear lead in the reference scores |
| Task score | 22/22 | Code, math, structured answers and long inputs |

: Table 4. Experiment 06 tested output separately from speed. KL divergence compares the two probability distributions. Natural logarithms give the result in nats. {#tbl-tiers layout="full"}

### Limits

Long code shows why the clock matters. Candidate C wrote 105.22 tok/s after it read the prompt, but only 29.60 tok/s with that wait included.

In Experiment 02, we replayed long code on the reference model with input blocks of 256 and 512 tokens. At position 9, the same output token moved from rank 3 to rank 1.

We therefore need the block size when we reproduce a result. We would need to replay the six disagreements to learn whether it mattered here.

## Methods and evidence {#pareto-unsloth}

### Speed

Experiment 10 records the rates in `unified_m3max.json`. We timed decoding after input processing, with a limit of 256 tokens. We set reasoning effort to `none` to request no extra reasoning. Input lengths in tokens were short code 108, long code 4,528, math 57, and chat 71.

For each prompt, we averaged two greedy runs or three sampled runs with seeds 42, 137 and 999. We then averaged the four rates. With prompt time included (`e2e_tps`), Candidate C averaged 81.57 tok/s across the four greedy tests. Long code alone averaged 29.60 tok/s from two runs at 29.54 and 29.66 tok/s.

We used llama.cpp b12629 with ngram-mod and the AD-Q4_K GGUF file. We excluded the earlier b12649 run.

### Quality and control tests

Experiment 06 records the eight-row test in `turbo_quality_gates.json` and task grades in `turbo_tier4_results.json`. See `council_stock_oracle.json` for the Experiment 02 replay and `fixed_grid_m3max_confirm.json` for Experiment 03.

The [evidence index](https://shriramsunder.com/papers/metal-evidence.html#part-i) lists all three runs for Experiment 05. The first used 12 blocks per prompt (`fused_projections_m3max.json`). The repeat used 15 blocks (`fused_projections_m3max_confirm.json`). We used 10 blocks on AC power (`fused_projections_m3max_ac.json`).

[Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/) compares two later Turbo configurations. [Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/) tests a smaller draft vocabulary.

## Technical glossary {#glossary .unnumbered}

### GGUF weights

GGUF stores weights. AD-Q4_K identifies the file we used.

### Kernel fusion {#gloss-kernel-fusion}

One graphics program replaces several separate operations.

### bf16 {#gloss-bf16}

This format uses 16 bits per number. Two nearby scores can round to the same value.
