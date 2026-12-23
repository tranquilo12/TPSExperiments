---
title: "Finding the Ceiling on Metal"
subtitle: "Four bets against the M3 Max wall: three dropped, one shortlist kept with an open caveat"
eyebrow: "Apple Silicon Inference · Part III"
author: "Shriram Sunder"
date: "December 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Apple Silicon Inference — Part III"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "NVFP4 experts, four-user batching, drafter training, and 49k shortlist evaluation."
---

::: {.pagebreak}
:::

Once a local model already clears 100 tok/s, every extra millisecond saved on one 128 GB M3 Max fights the memory-bandwidth wall and shaves felt wait time off long coding and reasoning replies. In [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/), Turbo v3 pushed `Inkling-2-Mini` to 113.05 tok/s greedy with a 65,536-token shortlist; here we test what real headroom remains once fused [Metal](https://shriramsunder.com/writing/glossary/#gloss-metal) kernels and a fast drafter are in place.

Building on Part I’s Experiment 05 drift controls, we tested four bets with explicit stop gates: 4-bit expert layers (pooled speed and perplexity), four-user batching (component forecast), drafter distillation (bootstrap selection score), and cutting the shortlist to 49,152 tokens (paired three-block Student’s-*t* intervals). Three stopped at the gate; only the shortlist passed speed checks.

::: {.callout title="Summary of results"}
Replacing the old 65,536-entry draft list with a 49,152-entry frequency shortlist raised mean decode speed by **+1.74%** in-process and **+1.73%** across software builds. Under greedy decoding, however, outputs diverged in **9 of 24** comparisons—leaving the strict losslessness gate F3, which requires paired speed gains plus exact greedy output identity, marked **NOT MET**.
:::

## What did we keep? {#roadmap desc="Paired speed gains and the F3 caveat."}

[**[Shortlist](https://shriramsunder.com/writing/glossary/#gloss-frspec-empirical).** A token is ~¾ of a word. The drafter scores only its shortlist; the target checks all 200,058 tokens.]{.aside}We evaluated two targets: the unmodified `Inkling-2-Mini` base model and a community-modified variant, with exact checkpoint IDs in Appendix B. Shrinking the drafter’s [frequency shortlist](https://shriramsunder.com/writing/glossary/#gloss-frspec-empirical) from 65,536 to 49,152 entries—reserving 1,688 fixed slots and filling the rest by weighted text frequency—aimed to trim drafter scoring time without losing likely guesses. Each Table 1 test ran three [counterbalanced `A, B, B, A` blocks](https://shriramsunder.com/writing/glossary/#gloss-counterbalanced-ab) and formed a 95% confidence interval across those three block gains using Student’s *t* distribution. To pass speed checks, in-process mean gain had to reach 0.5% with its 95% interval above zero; cross-build mean gain had to stay at or above zero, with no cross-build prompt set losing more than 1%.

| What we switched | Mean speed change | 95% interval |
| :--- | ---: | ---: |
| Lists in one process | +1.74% | +1.37% to +2.11% |
| Software versions | +1.73% | +1.17% to +2.30% |

: Table 1. Three counterbalanced blocks per test on an M3 Max, excluding prompt time. Lists switched inside one process on the base model; software versions switched across both models (A: old 65,536 list, B: new 49,152 frequency list). {#tbl-exp12-15-ledger layout="full"}

[**Where to look.** Sections 2–4: three dropped bets. Sections 5–6: shortlist and splits.]{.aside}On the four Part II prompts specifically, version B ran **0.55%** slower greedy and **0.60%** slower sampled across builds, and **0.90%** slower sampled in-process without continuous host telemetry, on the base model. The two cross-build cells passed the 1% cross-build suite limit (in-process checks only test the overall 0.5% mean and lower bound). Yet the effect remains **unresolved rather than a proven regression**. Across builds, the identical-work control shifted **−0.73%** greedy and **+0.42%** sampled on those same four prompts, while the pooled in-process stock A/A null averaged **−0.05%** with 95% CI −0.74% to +0.63% (see [Appendix B](#appendix-b) and Section 7). Because greedy outputs failed strict identity, [Section 6](#losslessness-gate) replays every divergence against the full 200,058-token vocabulary.

## Why did four bits cost us speed? {#exp12-nvfp4-floor desc="Exp 12: 4-bit experts lost tokens per round."}

[**One [round](https://shriramsunder.com/writing/glossary/#gloss-round-acceptance).** The drafter proposes tokens; the target checks them together and keeps the matching prefix plus one token.]{.aside}First we tried shrinking weights in the target itself. Each token uses only a few small networks called experts; in the last four expert layers, switching from 8-bit `MXFP8` to 4-bit [`NVFP4`](https://shriramsunder.com/writing/glossary/#gloss-fp4-fp8) trimmed active memory by **1.911 GB**.

| Weight format | ms/round | Tokens/round | tok/s |
| :--- | ---: | ---: | ---: |
| 8-bit MXFP8 | 35.74 | 3.89 | 108.94 |
| 4-bit NVFP4 | 34.53 | 3.53 | 102.26 |

: Table 2. Experiment 12 greedy decoding. Both token ratios include the first prompt-supplied token (Table 3 excludes it). Rates divide total tokens by decode time; averaging the four prompt rates gives 111.81 tok/s for 8-bit. {#tbl-nvfp4 layout="full"}

Four bits indeed shaved **1.21 ms off each round**. Yet rounding noise lowered how many drafted tokens survived verification, and lost tokens per round outweighed the faster round—slowing three of four comparisons in Figure 1 (crimson bars).

![Figure 1. Speed change from 4-bit versus 8-bit experts in Experiment 12. Original prompts allow reasoning before the answer; direct prompts start at the answer. Only sampled single chat favored 4 bits.](figures/part3-fig1-exp12-15-spine.pdf){#fig-exp12-15-spine alt="4-bit vs 8-bit experts · speed change (%)" layout="portrait" width="full"}

::: {.callout .verdict-fail title="Keep eight bits"}
[Perplexity](https://shriramsunder.com/writing/glossary/#gloss-perplexity) measures how hard text is to predict against the unmodified reference. At one token per check, perplexity rose 0.262% with 8 bits and [0.532%]{.loss} with 4 bits—exceeding our 0.50% limit (though passing when checking 4 or 8 tokens per round). A syntax error also dropped 4-bit visible answers to 21/22 versus 22/22 for 8-bit.
:::

## Could four users share the work? {#exp13-batched-moe desc="Exp 13: expert union and 4-user forecast."}

[**A layer visit** is one pass through a layer. When several tokens invoke the same expert during one visit, we count that expert once.]{.aside}With single-user speed near its bandwidth limit, could batching multiple users amortize weight reads? Two requests save memory traffic only when they pick overlapping experts. We varied request mixes across eight token positions and counted [distinct experts](https://shriramsunder.com/writing/glossary/#gloss-expert-union) per layer visit (Figure 2).

![Figure 2. Distinct experts activated per layer visit across eight token positions (one chat uses all eight; paired requests use four each). Pairing chat with short code pulled substantially more distinct experts from memory.](figures/part3-fig2-verify-and-union.pdf){#fig-verify-and-union alt="Distinct experts per layer visit · eight rows" layout="portrait" width="full"}

### How many tokens per user?

[**Token count.** Prompt processing supplies the first token. Count only later tokens within the limit.]{.aside}Our serving goal was at least 50 tok/s per user. Component timings from Experiment 13 forecast **61.03 ms per round** for four concurrent users.

| Output limit | Tokens/round | Forecast tok/s per user |
| :--- | ---: | ---: |
| 128 tokens | 127/41 (3.09756) | 50.76 |
| 256 tokens | 255/96 (2.65625) | 43.53 |

: Table 3. Four-user forecast using one chat’s output across all four slots at 61.0279 ms per round. {#tbl-forecast layout="full"}

Both runs started from the same 128 tokens. Although Experiment 13’s summary describes a visible reply, the 256-token trace stops mid-reasoning. An earlier estimate of 43.70 tok/s per user corresponds to 256/96 tokens/round, which inadvertently counted one token past the output limit.

::: {.callout .verdict-fail title="Stop at the forecast"}
At 256 tokens, forecast speed dropped below 50 tok/s per user. The batched drafter also drifted on one of four chats, so we stopped before running a live four-user service test.
:::

## Could the drafter learn from its own chats? {#exp14-distill desc="Exp 14: adapter distillation missed baseline."}

[**So far.** Four-bit experts lost acceptance; four-user batching missed 50 tok/s/user at 256 tokens. Next we tested training the drafter itself.]{.aside}If the target rejects too many guesses, why not train the [drafter](https://shriramsunder.com/writing/glossary/#gloss-dspark-dflash) on the target’s own answers? We scored each checkpoint by averaging expected accepted guesses across greedy and sampled runs (excluding the target’s free bonus token). To earn a speed test, a trained drafter had to clear the baseline score of **2.3200**.

We trained small add-on weights (**adapters**), comparing adapters alone against adapters plus the input-combining layer and candidate selector.

| Training method | Checkpoints | Best step | Best score |
| :--- | ---: | ---: | ---: |
| Adapters plus two components | 8 | 100 | 2.3171 |
| Adapters only | 4 | 75 | 2.3067 |

: Table 4. Experiment 14, run 3. Every saved checkpoint (excluding step 0) was scored on the same held-out examples. {#tbl-training layout="full"}

::: {.callout .verdict-fail title="Stop before the speed test"}
None of the 12 checkpoints beat the baseline score of 2.3200, so we stopped before running a paired speed test.
:::

The 95% confidence interval for the best checkpoint minus baseline ran from −0.0792 to +0.0748—spanning zero. Because the same examples selected the best step and estimated that interval, even this tie is optimistic. One informative control underscored that limit: simply multiplying stock drafter scores by 1.15 (no training at all) raised the selection score to **2.3496**—above 2.3200, though without a confidence interval—showing why a higher selection score alone would not establish better drafts.

## How small could the list be? {#exp15-shortlist desc="Exp 15F: 32k failed; 49k shortlist passed."}

[**Coverage** is the share of output tokens listed before and after we add up to 2,048 distinct input tokens absent from the list. **Fallback** applies if more than 5% of input tokens are non-ASCII. Only the second rate then counts every output token. We compare the **top 16 candidates**.]{.aside}With three target-and-training bets retired, we returned to the draft shortlist using three gates ([F1, F2, and F3](https://shriramsunder.com/writing/glossary/#gloss-f1-f2-f3)): **F1** (token coverage), **F2** (top-16 candidate match), and **F3** (paired speed and exact greedy identity). Using the old 65,536-entry list as our reference, we measured coverage across a chat mix, multilingual prompts (after input additions only), and a mixed set of code, math and fixed-format answers.

Before input additions, the old list covered 98.36% of 206,451 tokens from chat and structured tasks. The new 49,152-entry frequency list covered 99.32%.

::: {.callout .caveat title="When we changed the rule · After coverage and before the candidate test"}
Our initial rule required all 24 native-language prompts to trigger fallback. Only 14 did—causing every candidate list (including all three old lists) to fail. Because fallback depends purely on the input prompt, we amended the rule to require matching the old list’s decision per prompt, while chat, the mixed set, and code had to match or beat both coverage rates and top-16 accuracy.
:::

Figure 3 shows how often the 49,152-entry frequency list preserved the exact same top-16 candidates as the full 200,058-token vocabulary, versus the old 65,536-entry list.

![Figure 3. Draft positions whose top-16 candidates match the full vocabulary (any order). Old list: 65,536 entries; frequency list: 49,152. Chat covers structured tasks and both models; other rows use the base model (`code` spans 28 samples).](figures/part3-fig3-distill-vs-shortlist.pdf){#fig-distill-vs-shortlist alt="Draft positions with the same top 16 (%)" layout="portrait" width="full"}

[**Draft positions.** Each drafter row counts once. Two rounds can propose tokens at the same position. For our first choice of 32,768 entries, the top 16 matched on 53.90% of code positions with the old method and 81.63% with frequency ranking.]{.aside}Automatic fallback gave 4,970 matches across 9,957 multilingual positions. On the remaining 4,987, the old list matched 39.06% and the new list 45.86%.

At 49,152 entries, the old selection rule matched 12,570 of 17,906 code positions (70.20%); weighted frequency matched 15,886 (88.72%).

::: {.callout .verdict-pass title="Revised coverage and candidate tests · Only the 49,152-entry frequency list passed"}
Our first choice (32,768 entries) failed coverage: before input additions it covered 19,400 of 19,648 mixed-set tokens versus 19,427 for the old 65,536-entry list. Its top-16 match rates also trailed on code (81.63% vs 83.46%) and the mixed set (81.85% vs 82.30%).
:::

## Did the output stay the same? {#losslessness-gate desc="Greedy splits, bf16 ULP ties, and F3."}

[**One [step](https://shriramsunder.com/writing/glossary/#gloss-ulp).** In 16-bit bf16, a ULP is the gap between adjacent representable scores near that value.]{.aside}Clearing coverage and speed is only half the contract. For both models, we ran the same 12 prompts under both lists; whenever greedy outputs differed, we replayed the exact first split and compared both token scores against one [bf16 step](https://shriramsunder.com/writing/glossary/#gloss-ulp).

| Model | Prompts | Changed | Within one step | Beyond |
| :--- | ---: | ---: | ---: | ---: |
| Base | 12 | 4 | 4 | 0 |
| Modified variant | 12 | 5 | 3 | 2 |

: Table 5. Greedy split counts per model (12 prompts each). “Within one step” means both replays picked the top score and placed the other list’s chosen token within one bf16 step. {#tbl-ties layout="full"}

In **7 of 9** splits (including chat prose), both score gaps sat within one bf16 step. On the base model’s `short_code` prompt, the first split fell at 0-indexed position 182 (1-indexed 183), flipping “key” to “mapping”—the exact same position and token pair from Part II Table 5 in reverse order, where the new shortlist returned Turbo v2’s token. Only two splits on the modified variant exceeded one step (0.125).

| Prompt | Old gap | New gap | Full vocabulary |
| :--- | ---: | ---: | :---: |
| Memo | 0.235 | 0.013 | New list |
| TCP | 0.246 | 0.215 | Old list |

: Table 6. Score gaps (chosen token’s score minus the other list’s token score) on the two >1-ULP splits. The replay does not establish whether the other token ranked second overall. The last column shows which list matched the full 200,058-token vocabulary. {#tbl-gaps layout="full"}

On the memo prompt, the old list produced “Higher” and the new list produced “Add” (both with a leading space). On TCP networking, the old token was a space while the new token was a space followed by “loss.”

[**Speed requirements.** In one process: mean gain ≥ 0.5% and lower 95% bound above zero. Across versions: mean ≥ 0%. No prompt set can lose more than 1% across versions.]{.aside}Both speed criteria passed, yet greedy outputs diverged—so gate F3 stands at [NOT MET]{.verdict-fail}.

::: {.callout .caveat title="Why we kept the change locally"}
The 49,152-entry frequency list matched the full vocabulary at 7 of 9 first splits (six of those seven were within one bf16 step, with the memo as the exception). The old list matched on modified-variant chat prose and TCP.
:::

::: {.callout .caveat title="Two checks remain open"}
Matching the full vocabulary shows what the engine returned without a shortlist—not which reply was better. **Clean-cache replay.** The earlier tokens match, yet [stored cache histories](https://shriramsunder.com/writing/glossary/#gloss-bf16-kv-drift) can differ (even with the same [KV cache](https://shriramsunder.com/writing/glossary/#gloss-kv-cache) format); run a [replay from a shared cache](https://shriramsunder.com/writing/glossary/#gloss-shared-clean-kv-gate) at the first split. **Task grades.** Grade visible answers from both lists on the same tasks.
:::

## Methods, evidence, and what comes next {#next desc="Block design, controls, and Qwen4 bridge."}

**One process.** On the base model, each input ran in [counterbalanced](https://shriramsunder.com/writing/glossary/#gloss-counterbalanced-ab) order (`old, new, new, old`). Across three blocks, pooled decode reached 88.01 tok/s (old) and 89.54 tok/s (new).

**Software versions.** We alternated builds across passes (`old, new, new, old`), spanning two base-model blocks and one block on the modified variant.

::: {.pagebreak}
:::

![Figure 4. Per-block speed change comparing the 49,152-entry frequency list against the old 65,536-entry list across both Table 1 tests.](figures/part3-fig4-shortlist-paired-tps.pdf){#fig-shortlist-paired-tps alt="Speed change by timed block (%)" layout="portrait" width="full"}

Each test averaged three block gains and computed a 95% interval with Student’s *t* distribution. All numbers apply strictly to this M3 Max and these prompts.

### Rules and output

[**Timing control.** Both builds used the same 65,536 entries. 95% intervals: first block greedy (four prompts) −0.68% to −0.36%; two base blocks (greedy and sampled) −4.12% to +4.00%; plus one modified-variant block −0.92% to +1.09%.]{.aside}In the timing control, outputs matched exactly, yet the interval built from individual samples excluded zero because samples inside one pass share timing drift.

During the second control block—before any candidate or speed test ran—we amended `f1_f2_preregistration.json` via `f1_f2_f3_amendment.json`, revising the fallback and code rules and adopting whole-block timing.

We recalculated the interval for the two planned blocks. The report added a third block with the modified variant. Both block intervals include zero.

Inspect all 9 first splits and Table 6 gaps in `shortlist_paired_eval.json` (plus full-vocabulary controls in `fullhead-control-base.json` and `fullhead-control-uncensored.json`, which omits TCP because the old list already matched there). Browse every block in the [evidence index](https://shriramsunder.com/papers/metal-evidence.html#part-iii) or open [Appendix B](#appendix-b).

### Series bridge

Series I started at 30.20 tok/s on a 21 GB model in [Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/), lifted the four-prompt greedy mean to 113.05 tok/s in [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/), and ended here with a frequency shortlist and strict drift controls. Part II also showed 256-token chat runs stayed inside the [reasoning channel](https://shriramsunder.com/writing/glossary/#gloss-reasoning-channel), leaving direct visible prose below 100 tok/s at 75.31–85.46 tok/s (mean 80.77 greedy; 85.46 on `chat_prose`, 74.10 sampled). Next, **[Qwen4-35B-A3B on Metal](https://shriramsunder.com/writing/qwen4-35b-a3b-on-metal/)** carries those three winning levers (fused Metal kernels, DFlash 2 block drafting, and draft-vocabulary shortlisting) onto a 43 GB hybrid model, showing which Inkling wins transfer and which flip under a different architecture.

## Appendix A: Technical Glossary {#glossary .unnumbered desc="Plain-English terms for Part III."}

### Drafter {#gloss-dspark-dflash}

DSpark and DFlash 2 propose possible continuations. The main model checks their proposals.

### Distinct experts {#gloss-expert-union}

Count each expert once per layer visit across all active rows. More distinct experts can require more weight reads.

### Frequency shortlist {#gloss-frspec-empirical}

A list of tokens the drafter can score, chosen by frequency in a sample of text. The target retains its full vocabulary.

### Unit in the last place (ULP) {#gloss-ulp}

The distance to a neighboring number at a given precision and scale. Two scores within one step can still select different tokens.

### MXFP8 and NVFP4 {#gloss-fp4-fp8}

These formats store groups of weights with a scale. MXFP8 uses eight bits per weight and NVFP4 uses four, apart from the scales.

### Perplexity {#gloss-perplexity}

A measure of how difficult a text is for the model to predict. It rises as the model assigns lower probability to the observed tokens.

### Paired runs (A, B, B, A) {#gloss-counterbalanced-ab}

Run the baseline first and last. Run the alternative twice between them. This order reduces the effect of a steady change in speed during the test.

### Metal {#gloss-metal}

Apple’s low-level GPU programming framework for Apple Silicon, used by MLX and our custom fused kernels.

### Key and value cache (KV cache) {#gloss-kv-cache}

The model stores information from earlier tokens for later attention calculations. Global KV8 stores the global attention entries in eight bits.

### Differences in cache history {#gloss-bf16-kv-drift}

Two runs can store slightly different values for the same preceding text. A replay from a common cache can help isolate this effect.

### Replay from a shared cache {#gloss-shared-clean-kv-gate}

Prepare one cache for the common prefix. Give a copy to each version. Compare the next scores at the first position where the outputs differed.

### Shortlist gates (F1, F2, F3) {#gloss-f1-f2-f3}

Part III’s three-stage shortlist check: F1 verifies token coverage, F2 checks top-16 candidate agreement with the full vocabulary, and F3 requires paired speed gains plus exact greedy output identity.

### Reasoning channel {#gloss-reasoning-channel}

Internal `<think>` tokens emitted before a model writes its visible answer. A 256- or 1,024-token timing cap can end before any visible prose begins.

### Round and acceptance {#gloss-round-acceptance}

The target can accept part of a proposal and add a token of its own. Tokens per round counts the complete output of that round.

## Appendix B: Measurement Ledger {#appendix-b .unnumbered desc="Checkpoint IDs, run directories, and prompt-set table."}

Checkpoints evaluated in Experiment 15F (`exp15f_common.py`): base target `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`), community-modified target `OpenUncensored/Inkling-2-Mini-Uncensored` (`4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487`), and drafter `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea66c21f2b99ed657d1941c306b03e84d2`).

### List sizes and test inputs

The old 65,536-entry list set the pass marks. We kept old lists of 32,768 and 49,152 for comparison; the 32,768-entry frequency list was our first choice (followed by 49,152 and reference-only 24,576), and both smaller frequency lists failed coverage. In Figure 3, 24 prompts in 12 languages produced 8,993 positions; another 6 ASCII prompts requesting non-ASCII answers produced 964 positions. Before input additions, code coverage was 99.174% (old) versus 99.413% (new) out of 12,100 tokens; afterward, 99.372% versus 99.711%.

| Test | Record | What to inspect |
| :--- | :--- | :--- |
| 12A | Format comparison | Pooled times, tokens and rounds |
| 13A | Expert counts | Distinct experts on each visit |
| 14 | Run 3 | Scores after step zero and the stop decision |
| 15F | Offline evaluation | Candidate sets and the rule change |
| 15F | Paired evaluation | Timing blocks, differences and F3 |

: Table B.1. Run directories for Experiments 12–15F. Table 3 draws output records from Experiments 13 and 11. {#tbl-sources layout="full"}

Each of Experiments 12–14 stores a `summary.json`. Figure 2 also reads `expert_union_and_latency.json` (Experiment 13A; short code, with other batches capped at 200 tokens of long code). Table 3 compares `short_width_acceptance.json` (Experiment 13) with `sweeps_and_generalization.json` (Experiment 11, greedy chat at width 4). Experiment 15F logs candidate checks in `shortlist_offline_eval.json` and timing/F3 results in `shortlist_paired_eval.json`.

### Which prompts gained speed?

*T*~0~ means greedy decoding and *T*~1~ means sampling. Direct requests start directly at the answer; external prompts are four everyday chat questions from Experiment 14 (including why water collects on a cold glass).

| Prompt set | Base | Modified variant |
| :--- | ---: | ---: |
| Original *T*~0~ | −0.55% | +1.63% |
| Original *T*~1~ | −0.60% | +0.43% |
| Direct and external *T*~0~ | +2.97% | −0.17% |
| Direct and external *T*~1~ | +5.37% | +3.85% |
| All 12 prompts *T*~0~ | +1.93% | +0.35% |
| All 12 prompts *T*~1~ | +1.81% | +2.65% |

: Table B.2. Speed changes by prompt set in the software-version test (pooled across passes). {#tbl-suites layout="full"}

On sampling, the base model used seeds 42, 137, and 999 on the original four prompts; every other sampled run used seed 137.

### Identical-work timing controls

When both builds ran the identical 65,536-entry list across the four Part II prompts (`g1-8pass-analysis.json`), the base model shifted **−0.73%** greedy and **+0.42%** sampled, and two base-only blocks across greedy and sampled runs gave −4.12% to +4.00%. In the separate single-process test (`shortlist_paired_eval.json`), the pooled stock A/A null averaged **−0.05%** (95% CI −0.74% to +0.63%; combined across greedy and sampled runs).
