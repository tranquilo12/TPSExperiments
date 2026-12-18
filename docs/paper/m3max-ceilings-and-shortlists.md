---
title: "Finding the Ceiling on Metal"
subtitle: "What did the smaller vocabulary change?"
eyebrow: "Part III · Apple Silicon Inference"
author: "Shriram Sunder"
date: "December 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Apple Silicon Inference — Part III"
palette: riso
paper: letter
contents: false
tables: flow
---

::: {.callout title="Result"}
We shortened the draft list and changed how we chose its tokens. The mean speed gains were **+1.74%** and **+1.73%**. When we took the most likely token each time, the sequences differed in **9 of 24** comparisons.
:::

## What did we keep? {#roadmap}

[**Shortlist.** A token can be part of a word. A small model, the drafter, proposes tokens for the main model to check.]{.aside}We tested the base Inkling-2-Mini model and Uncensored, a modified version. Both check proposals against all 200,058 tokens. We cut the drafter’s initial list from 65,536 to 49,152. We reserved 1,688 places and filled the rest by weighted frequency across text samples.

| What we switched | Mean speed change | 95% interval |
| :--- | ---: | ---: |
| Lists in one process | +1.74% | +1.37% to +2.11% |
| Software versions | +1.73% | +1.17% to +2.30% |

: Table 1. Three blocks per test on an M3 Max, excluding prompt time. We switched lists in one process on the base model. We tested both software versions on both models. Version A used the old 65,536 entries. Version B used the 49,152-entry frequency list. {#tbl-exp12-15-ledger layout="full"}

[**Where to look.** Sections 2 to 4 cover three ideas we dropped. Section 5 returns to the list. Section 6 explains why we kept it.]{.aside}On the four Part II prompts, version B ran **0.55%** slower on the base model with greedy decoding, which selects the most likely token. With sampling, which draws from the token probabilities, the rate fell by **0.60%**. Both differences could reflect timing variation. [Appendix B](#appendix-b) gives the other prompt sets.

The new list failed our rule for identical greedy output. [Section 6](#losslessness-gate) shows what the model chose when we removed the list entirely.

::: {.pagebreak}
:::

## Why did four bits cost us speed? {#exp12-nvfp4-floor}

[**One round.** The drafter proposes tokens. The main model checks them and returns the tokens it can keep, plus one of its own.]{.aside}Before we changed the list, we tried to save memory in the main model. Each token uses only a few small networks called experts. In the last four expert layers, we changed the weight format from eight-bit MXFP8 to four-bit NVFP4. Active memory fell by **1.911 GB**.

| Weight format | ms/round | Tokens/round | tok/s |
| :--- | ---: | ---: | ---: |
| 8-bit MXFP8 | 35.74 | 3.89 | 108.94 |
| 4-bit NVFP4 | 34.53 | 3.53 | 102.26 |

: Table 2. Greedy decoding in Experiment 12. Both token ratios include the first token. Table 3 excludes it. We divided total tokens by decode time. The mean of the four prompt rates gives 111.81 tok/s for eight bits. {#tbl-nvfp4 layout="full"}

We saved **1.21 ms per round on average**. But a round also returned fewer tokens, and the lost output outweighed the time saving.

![Figure 1. The original prompts allow reasoning before the answer. Direct tests start at the answer. Of these four comparisons, only the single sampled chat favored four bits.](figures/part3-fig1-exp12-15-spine.pdf){#fig-exp12-15-spine alt="4-bit vs 8-bit experts · speed change (%)" layout="portrait" width="full"}

::: {.callout .verdict-fail title="Keep eight bits"}
Perplexity measures how hard the text is to predict. We used the unmodified model as our shared reference. At one position per check, perplexity rose by 0.262% with eight bits and [0.532%]{.loss} with four. The four-bit model exceeded our 0.50% limit there but passed at four and eight positions per check. We also graded visible answers. A syntax error left the four-bit model at 21/22 against 22/22 for eight bits.
:::

::: {.pagebreak}
:::

## Could four users share the work? {#exp13-batched-moe}

[**A layer visit** is one pass through a layer of the model. If several tokens use the same expert on a visit, we count it once.]{.aside}Two requests can share work when they need the same experts. We varied the mix of requests across eight token positions.

![Figure 2. One chat used all eight positions. Each request in a pair used four.](figures/part3-fig2-verify-and-union.pdf){#fig-verify-and-union alt="Distinct experts per layer visit · eight rows" layout="portrait" width="full"}

Pairing chat with short code used more experts than pairing two chats.

### How many tokens per user?

[**Token count.** Prompt processing supplies the first token. Count only later tokens within the limit.]{.aside}We wanted at least 50 tok/s per user. From the component timings in Experiment 13, we estimated **61.03 ms per round** for four users.

| Output limit | Tokens/round | Forecast tok/s per user |
| :--- | ---: | ---: |
| 128 tokens | 127/41 (3.09756) | 50.76 |
| 256 tokens | 255/96 (2.65625) | 43.53 |

: Table 3. We used one chat’s output for each user and 61.0279 ms per round. {#tbl-forecast layout="full"}

Both runs began with the same 128 tokens. The Experiment 13 review describes a visible answer, but the 256-token trace ends during reasoning.

The earlier estimate of 43.70 tok/s per user corresponds to 256/96 tokens per round. That count includes one token beyond the output limit.

::: {.callout .verdict-fail title="Stop at the forecast"}
The longer sample put us below 50 tok/s per user. The batched drafter also proposed a different sequence on one of four chats. We did not run a four-user service test.
:::

::: {.pagebreak}
:::

## Could the drafter learn from its own chats? {#exp14-distill}

[**So far.** Four bits cost us output per round. The four-user forecast also fell short when we revised that estimate. Could the drafter win back tokens?]{.aside}We trained the drafter on examples from the main models. Before another speed test, we wanted evidence that the main model would accept more proposals.

We gave equal weight to the expected number of accepted proposals in greedy and sampled runs. We left out the extra token that the main model supplies. To continue, a trained drafter had to beat the original score of **2.3200**.

We trained small sets of weights called adapters. One test also trained the layer that combines nearby inputs and the component that selects candidates.

| Training method | Checkpoints | Best step | Best score |
| :--- | ---: | ---: | ---: |
| Adapters plus two components | 8 | 100 | 2.3171 |
| Adapters only | 4 | 75 | 2.3067 |

: Table 4. Experiment 14, run 3. We scored each saved version on the same examples. The count excludes the starting model. {#tbl-training layout="full"}

::: {.callout .verdict-fail title="Stop before the speed test"}
None of the 12 checkpoints beat the original. We stopped before the paired speed test, so the actual speed of the best checkpoint remains unknown.
:::

The 95% interval for the best score minus the original ran from −0.0792 to +0.0748. It includes zero. We also used the same examples to select the best checkpoint and to estimate that interval.

::: {.pagebreak}
:::

## How small could the list be? {#exp15-shortlist}

[**Coverage** is the share of output tokens listed before and after we add up to 2,048 distinct input tokens absent from the list. **Fallback** applies if more than 5% of input tokens are non-ASCII. Only the second rate then counts every output token. We compare the **top 16 candidates**.]{.aside}We used the old 65,536-entry list as the baseline for the chat mix, multilingual prompts and a mixed set of code, math and fixed-format answers. Only coverage after input additions counted for multilingual prompts.

Before input additions, the old list covered 98.36% of 206,451 tokens from chat and structured tasks. The new list covered 99.32%.

::: {.callout .caveat title="When we changed the rule · After coverage and before the candidate test"}
All 24 native-language prompts had to trigger fallback. Only 14 did, so the three old and three frequency lists failed. Fallback depends only on the input, so we required the old list’s decision on each prompt. Chat, the mixed set and code alone had to match or beat both coverage rates and the top 16 rate.
:::

![Figure 3. A match requires the same 16 choices as the full vocabulary, in any order. Old list, 65,536 entries. Frequency list, 49,152. Chat includes structured tasks and both models. Other rows use the base model. Code covers 28 samples.](figures/part3-fig3-distill-vs-shortlist.pdf){#fig-distill-vs-shortlist alt="Draft positions with the same top 16 (%)" layout="portrait" width="full"}

[**Draft positions.** Each drafter row counts once. Two rounds can propose tokens at the same position. For our first choice of 32,768 entries, the top 16 matched on 53.90% of code positions with the old method and 81.63% with frequency ranking.]{.aside}Fallback gave 4,970 automatic matches in 9,957 multilingual positions. On the other 4,987, the old list matched 39.06% and the new list 45.86%.

At 49,152 entries, the old selection method matched 12,570 of 17,906 code positions (70.20%). Frequency ranking matched 15,886 (88.72%).

::: {.callout .verdict-pass title="Revised coverage and candidate tests · Only the 49,152-entry frequency list passed"}
Our first choice, the 32,768-entry frequency list, failed coverage. Before input additions it covered 19,400 of 19,648 mixed-set tokens against 19,427 for the old 65,536-entry list. We kept the smaller list only for comparison. Its top 16 match rates fell short on code (81.63% vs 83.46%) and the mixed set (81.85% vs 82.30%).
:::

::: {.pagebreak}
:::

## Did the output stay the same? {#losslessness-gate}

[**One step.** In the 16-bit bf16 format, a step is the gap between adjacent values near the score.]{.aside}For each model, we ran the same 12 prompts with both lists. When the greedy outputs differed, we replayed both runs at the first difference and compared the two token scores.

| Model | Prompts | Changed | Within one step | Beyond |
| :--- | ---: | ---: | ---: | ---: |
| Base | 12 | 4 | 4 | 0 |
| Uncensored | 12 | 5 | 3 | 2 |

: Table 5. Each prompt counts once per model. Both replays had to choose the highest score and put the other token within one step. {#tbl-ties layout="full"}

In 7 of 9 cases, including chat prose, both gaps fell within one [bf16 step](#gloss-ulp). In two Uncensored cases a gap exceeded one step (0.125).

| Prompt | Old gap | New gap | Full vocabulary |
| :--- | ---: | ---: | :---: |
| Memo | 0.235 | 0.013 | New list |
| TCP | 0.246 | 0.215 | Old list |

: Table 6. Each gap measures the difference between the two token scores in that replay. The final column identifies the list that matched the full vocabulary. {#tbl-gaps layout="full"}

On the memo, the old list gave “Higher” and the new list gave “Add”. Both tokens began with a space. On the TCP network question, the old token was a space and the new one was a space followed by “loss”.

[**Speed requirements.** In one process, the mean gain must reach 0.5% and the lower end of the 95% interval must stay above zero. Across versions, the mean gain must reach zero. No prompt set can lose more than 1%.]{.aside}The new list met both speed requirements, but the greedy outputs differed. The final test, F3, still reads [NOT MET]{.verdict-fail}.

::: {.callout .caveat title="Why we kept the change"}
We kept the list locally because it matched the full vocabulary at 7 of 9 first differences. Six of those seven passed the one-step test, with the memo as the exception. The old list matched on Uncensored chat prose and TCP.
:::

::: {.callout .caveat title="Two checks remain open"}
The full-vocabulary control shows which token the system returned without a list. It cannot tell us which answer was better.
:::

**Clean-cache replay.** The earlier tokens match, but cached values can differ. Replay the split with the same stored keys and values.

**Task grades.** Grade visible answers from both lists on the same tasks.

::: {.pagebreak}
:::

## Methods and evidence {#next}

**One process.** For each base model input, we ran the lists in the order old, new, new, old. Total tokens divided by decode time across three blocks gave 88.01 tok/s for the old list and 89.54 for the new list.

**Software versions.** We switched versions between passes in the same order. Two blocks used the base model and one used Uncensored.

![Figure 4. Each block compares the new list with the old one in the two tests from Table 1.](figures/part3-fig4-shortlist-paired-tps.pdf){#fig-shortlist-paired-tps alt="Speed change by timed block (%)" layout="portrait" width="full"}

We averaged three block gains per test and used Student’s t distribution for the 95% interval. Results apply to this machine and these prompts.

### Rules and output

[**Timing control.** Both builds used the same 65,536 entries. The 95% interval from four greedy prompts in the first block was −0.68% to −0.36%. Across greedy and sampled runs, two base blocks gave −4.12% to +4.00%. Adding one Uncensored block gave −0.92% to +1.09%.]{.aside}In the timing control, outputs matched but the interval from individual samples excluded zero. Samples in one pass shared timing variation.

During the second control block, before the candidate and speed tests, we amended `f1_f2_preregistration.json` in `f1_f2_f3_amendment.json`. We revised the fallback and code rules and chose blocks for timing.

We recalculated the interval for the two planned blocks. The report added a third block with Uncensored. Both block intervals include zero.

See `shortlist_paired_eval.json` for all 9 first differences and both gaps in each row of [Table 6](#tbl-gaps). [Appendix B](#appendix-b) lists the sources.

The full-vocabulary controls show only differences from the old list. See `fullhead-control-base.json` for the base model.

The file `fullhead-control-uncensored.json` lists the memo. It omits TCP because the old list matched the full vocabulary there.

See the [evidence index](https://shriramsunder.com/papers/metal-evidence.html#part-iii) for each block, [Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/) for the first speed tests and [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/) for the comparison of Turbo v2 and v3.

::: {.pagebreak}
:::

## Appendix A: Technical Glossary {#glossary .unnumbered}

### Drafter and target {#gloss-dspark-dflash}

The drafter proposes tokens. The target checks them.

### Decode speed

The clock starts after the model processes the input. The output count includes tokens the model uses for reasoning.

### Distinct experts per visit {#gloss-expert-union}

Count each expert once per layer visit, even when several tokens use it. The count helps estimate how many sets of weights the GPU must read.

### Shortlist {#gloss-frspec-empirical}

The old method grouped tokens by character type. For letter sequences it used token order and the length of each token’s weight vector. The new method uses weighted frequency after 1,688 fixed entries.

### List sizes and test inputs

The old 65,536-entry list set the pass marks. We used old lists of 32,768 and 49,152 for comparison. The plan made the 32,768-entry frequency list our first choice, with 49,152 next and 24,576 for reference only. Both smaller frequency lists failed coverage.

In Figure 3, 24 prompts in 12 languages gave 8,993 positions. Another 6 ASCII prompts requested non-ASCII answers and gave 964 positions.

### Coverage on code

Before we added input tokens, the old list covered 99.174% of 12,100 code tokens and the new list 99.413%. Afterward, the old list covered 99.372% and the new list 99.711%.

### One bf16 step {#gloss-ulp}

This is the gap between adjacent scores at a given value.

### KV cache {#gloss-kv-cache}

The model saves keys and values from earlier tokens. A shared clean cache gives both versions the same starting state for a replay.

::: {.pagebreak}
:::

## Appendix B: Measurement Ledger {#appendix-b .unnumbered}

| Test | Record | What to inspect |
| :--- | :--- | :--- |
| 12A | Format comparison | Pooled times, tokens and rounds |
| 13A | Expert counts | Distinct experts on each visit |
| 14 | Run 3 | Scores after step zero and the stop decision |
| 15F | Offline evaluation | Candidate sets and the rule change |
| 15F | Paired evaluation | Timing blocks, differences and F3 |

: Table B.1. Each numbered experiment has its own run directory. Table 3 uses output records from Experiments 13 and 11. {#tbl-sources layout="full"}

Each of the first three experiments has a `summary.json` file. For Figure 2 we used a second file from Experiment 13A, `expert_union_and_latency.json`. The code request in Figure 2 used short code. Other batches in that file used only the first 200 tokens of long code.

For Table 3, compare `short_width_acceptance.json` in Experiment 13 with the Experiment 11 record `sweeps_and_generalization.json`. We used greedy chat with four positions per check.

Experiment 15F records the candidate test in `shortlist_offline_eval.json`. See `shortlist_paired_eval.json` for timing blocks and the original decision.

### Which prompts gained speed?

*T*~0~ means greedy decoding and *T*~1~ means sampling. The final pair of rows combines the four original prompts, four direct requests and four external prompts. Direct requests start at the answer. External prompts are four everyday chat questions from Experiment 14. One asks why water collects on a cold glass.

| Prompt set | Base | Uncensored |
| :--- | ---: | ---: |
| Original *T*~0~ | −0.55% | +1.63% |
| Original *T*~1~ | −0.60% | +0.43% |
| Direct and external *T*~0~ | +2.97% | −0.17% |
| Direct and external *T*~1~ | +5.37% | +3.85% |
| All 12 prompts *T*~0~ | +1.93% | +0.35% |
| All 12 prompts *T*~1~ | +1.81% | +2.65% |

: Table B.2. Speed changes by prompt set in the software version test. Each row pools the passes for that set. {#tbl-suites layout="full"}

For sampling, the base model used seeds 42, 137 and 999 on the original four prompts. All other sampled runs used seed 137.
