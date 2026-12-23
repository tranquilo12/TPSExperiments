---
title: "Chasing 100 TPS on Metal"
subtitle: "From 30.20 to 105.98 tok/s on one M3 Max—and why four shortcuts failed first"
eyebrow: "Apple Silicon Inference · Part I"
author: "Shriram Sunder"
date: "November 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Apple Silicon Inference — Part I"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "A 21 GB model on one M3 Max: from 30.20 to 105.98 tok/s, including dead ends."
---

::: {.pagebreak}
:::

Running a language model on your laptop keeps prompts private and removes network lag, yet speed decides whether it feels responsive during a coding session. At **30.20 tokens per second**, generating a 256-token reply takes about **8.5 seconds**—long enough to break your train of thought. At **105.98 tok/s**, decoding those same 256 tokens averages **2.48 seconds**, excluding prompt reading. On our 4,528-token code test in Section 5, total wait reaches **8.65 seconds**. Our goal was to run `Inkling-2-Mini`—a 21 GB [looped](https://shriramsunder.com/writing/glossary/#gloss-looped-transformer) [mixture-of-experts](https://shriramsunder.com/writing/glossary/#gloss-moe) model with 6 outer layers run once, 12 middle layers run three times, and 6 final layers run once—past 100 tok/s on one MacBook Pro using Apple’s [Metal](https://shriramsunder.com/writing/glossary/#gloss-metal) GPU framework without hurting answer quality.

[**Test conditions.** Single Apple M3 Max, 128 GB [unified memory](https://shriramsunder.com/writing/glossary/#gloss-unified-memory), one request at a time. A token is roughly three-quarters of a word.]{.aside}Why does a standard local run stall near 30 tok/s? Every generated token forces the GPU to stream gigabytes of active weights from memory just to perform a small slice of arithmetic—the [memory-bandwidth wall](https://shriramsunder.com/writing/glossary/#gloss-unified-memory). To get past it, we combined [kernel fusion](https://shriramsunder.com/writing/glossary/#gloss-kernel-fusion) with [speculative decoding](https://shriramsunder.com/writing/glossary/#gloss-speculative-decoding). Fusion packs separate GPU steps into fewer memory trips; speculative decoding lets a tiny helper model guess several tokens ahead so the main model checks them in one pass.

By the end of this climb, **Candidate C** averages **105.98 tok/s** greedy and **81.57 tok/s** end-to-end. Elapsed wait across eight greedy runs averages **4.17 s**, ranging from 2.05 to 8.67 s. **Experiment 10** later re-timed every milestone under one protocol; earlier experiments supplied dead ends, quality gates, and replay checks. Next: [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/) tackles the `Chat` benchmark and audits its [reasoning channel](https://shriramsunder.com/writing/glossary/#gloss-reasoning-channel), [Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/) tests the ceiling, and [Qwen4-35B-A3B on Metal](https://shriramsunder.com/writing/qwen4-35b-a3b-on-metal/) moves these levers to a 43 GB hybrid model.

## The starting line and the 100 tok/s scoreboard {#unified-baseline desc="Two ~30 tok/s baselines and four workloads."}

[**Temperature.** *T*~0~ (greedy) picks the single likeliest token; *T*~1~ (sampled) draws by probability. See [decode speed](https://shriramsunder.com/writing/glossary/#gloss-tok-per-sec).]{.aside}Before tuning, we built a four-workload [benchmark](https://shriramsunder.com/writing/glossary/#gloss-evaluation-harness) matching everyday laptop tasks: short code, long code, math reasoning, and a roofline-explanation prompt labeled `Chat` in the logs. For each prompt we measured [decode speed](https://shriramsunder.com/writing/glossary/#gloss-tok-per-sec) after prompt reading at temperature zero, or **greedy** *T*~0~, and temperature one, or **sampled** *T*~1~. Sampling typically trails greedy under speculative drafting: proposals pass with probability `min(1, p/q)`, target over drafter probability, and rejections resample from the residual distribution. Individual baseline arms can occasionally accept slightly more under sampling, while tuned setups averaged lower.

On the starting line, two standard tools sat near 30 tok/s from different weight formats. Running a community-modified variant in `llama.cpp` with **4-bit [GGUF](https://shriramsunder.com/writing/glossary/#gloss-gguf)** weights and `ngram-mod`, a lightweight drafter that copies repeated text, averaged **29.82 tok/s** greedy. Apple’s MLX library, running the unmodified model with no drafter, averaged **30.20 tok/s** greedy. `Inkling-2-Mini` already ships its routed experts in compact 4-bit [`NVFP4`](https://shriramsunder.com/writing/glossary/#gloss-fp4-fp8) across layers 0–19 and 8-bit [`MXFP8`](https://shriramsunder.com/writing/glossary/#gloss-fp4-fp8) across layers 20–23; only its dense attention projections and output layer start in 16-bit [bf16](https://shriramsunder.com/writing/glossary/#gloss-bf16).

Figure 1 previews where our climb finishes. With **Candidate C**, assembled step by step in Sections 2–4, math and long code cleared 100 tok/s. Short code averaged **100.09 tok/s** across two greedy runs, 98.97 and 101.21 tok/s. Across all four prompts, Candidate C averaged **105.98 tok/s** greedy and **92.48 tok/s** sampled. Only `Chat` stayed below target at **84.63 tok/s**; Experiment 10 did not save output text, and Part II’s November 30 audit later showed 256-token runs stayed inside internal reasoning, leaving visible prose below 100 tok/s across Series I.

![Figure 1. Candidate C output speed versus the 100 tok/s target (256 tokens / decode time). Prompt processing supplies token 1; counting only the 255 round-emitted tokens yields 99.70 tok/s on short code and 105.57 tok/s across all four greedy prompts.](figures/part1-fig1-spine.pdf){#fig-spine alt="Candidate C · output tokens per second" layout="portrait" width="full"}

## Why fused kernels unlock speculative drafting {#mechanism desc="A 2×2 test of kernel fusion vs DSpark, then DFlash 2."}

[**One [round](https://shriramsunder.com/writing/glossary/#gloss-round-acceptance).** A drafter guesses upcoming tokens; the target checks them together and keeps the matching prefix plus one token.]{.aside}How do you generate more than one token per sweep through memory? Picture an editor working with a fast intern. Rather than writing one word per pass, the intern—the **drafter**—proposes a short run of upcoming words. The editor—the **target** model—reads its weights once, checks the run in parallel, keeps the **matching prefix up to the first mismatch**, and adds one correction or next word of its own. That is speculative decoding (Leviathan et al., 2023; Chen et al., 2023). Two accepted prefix guesses plus that extra token yield three tokens from one target weight read.

A speculative round does *not* need to finish faster than a solo token. It speeds you up whenever **total round time divided by emitted tokens** beats solo time per token, including both drafter work and target checking. To see how engine overhead shapes that ratio, we ran a 2×2 test on identical weights in memory: stock MLX operations versus [kernel fusion](https://shriramsunder.com/writing/glossary/#gloss-kernel-fusion) on one axis, and running alone versus adding [DSpark](https://shriramsunder.com/writing/glossary/#gloss-dspark-dflash)—a drafter capped at 5 guesses—on the other.

![Figure 2. Side-by-side 2×2 ablation on identical weights: greedy speed and total time per round, including drafter work. The two panels show why fusion makes speculation pay off.](figures/part1-fig2-ablation.pdf){#fig-ablation alt="2×2 ablation · MLX kernels vs DSpark drafter" layout="portrait" width="full"}

Figure 2 explains why naive speculative decoding often disappoints on Apple Silicon. On stock MLX, DSpark returned **3.01 tokens per round** and stretched total round time from 33.13 ms to **84.02 ms**, adding 50.89 ms. Pooled across all eight greedy runs—58.76 s for 2,048 tokens—effective time per token fell from 33.13 ms to **28.69 ms**. Note that the **+5.59 tok/s** gain averages each prompt’s individual rate rather than inverting the pooled average.

After kernel fusion trimmed solo time to 21.32 ms, DSpark returned almost the same batch of **3.05 tokens** while adding only **19.74 ms** for a 41.06 ms total. Pooled effective time per token fell to **13.93 ms** across 28.53 s for 2,048 tokens, while mean greedy prompt speed rose from 46.94 to **74.41 tok/s**, a **+27.47 tok/s** gain. Fusion did not merely accelerate the target; it made drafting and checking batches cheap.

[**So far.** Greedy speed moved from 30.20 tok/s (stock) to 46.94 (fused), 74.41 (+DSpark), and 96.52 tok/s with DFlash 2.]{.aside}Once batch checks became cheap, the drafter became the bottleneck. We replaced DSpark with **DFlash 2**, a [block-diffusion drafter](https://shriramsunder.com/writing/glossary/#gloss-block-diffusion) that predicts an entire block of up to **7 candidate tokens** in one parallel forward pass and rescores top candidates, rather than guessing one token at a time. Greedy speed rose from 74.41 to **96.52 tok/s**. Although the log labels this run a single-path “chain,” **304 of 486** greedy [verification rounds](https://shriramsunder.com/writing/glossary/#gloss-round-acceptance) actually offered branching alternatives—confirming why we trust measured counters over config labels.

At 96.52 tok/s, we were just shy of 100 tok/s. Before finalizing selective 8-bit compression, we tested broad 8-bit weights, two GPU scheduling tweaks, and a wider draft selector.

## Shortcuts that sounded clever and failed {#dead-ends desc="Broad 8-bit compression, two GPU tweaks, and a wider selector."}

### Broad 8-bit compression came first and failed

[**Why keys are delicate.** Inkling’s target convolves keys and values, scoring queries with relative-position logits (`rel_proj`).]{.aside}First on November 25, we tested broad [quantization](https://shriramsunder.com/writing/glossary/#gloss-quantization), shrinking dense bf16 attention projections and the output layer to 8 bits while trimming DFlash 2’s draft cap from 7 to 3 tokens. Routed experts stayed in their shipped NVFP4/MXFP8 formats. In that initial **192-token** Experiment 01 run—under a shorter token limit and separate session—bf16 DFlash 2 averaged 102.44 tok/s versus 88.97 tok/s with broad 8-bit. When **Experiment 10** re-timed both setups at 256 tokens on November 27, greedy speed dipped from 96.52 to 95.59 tok/s. Because precision and draft cap changed together, timing alone could not separate their effects.

To compare precision cleanly before reading Figure 3, we use two yardsticks explained further in Section 5. **[KL divergence](https://shriramsunder.com/writing/glossary/#gloss-kl-divergence)** measures average shift across next-token probabilities in **nats** via natural logarithms, where 0 means identical. The **[logit score gap](https://shriramsunder.com/writing/glossary/#gloss-logit)** measures how far ahead the reference’s top raw score sat above a candidate’s different pick, flagging gaps above **0.5**. When we finalized selective 8-bit in **Experiment 06** on November 25, we kept attention keys `k_proj` in bf16 to preserve attention-score precision; Rotary Position Embeddings run only inside the separate drafter. Two days later, **Experiment 10** ran a retrospective **127-position** teacher-forced check feeding identical prefixes to unmodified dense weights, selective 8-bit **Candidate C** from Section 4, a `C + 8-bit keys` variant, and broad 8-bit.

Broad 8-bit failed our 0.5 margin limit: **3** top choices flipped, including 1 confident reversal with score gap 0.629 and mean KL 0.00725 nats. Figure 3 zooms into position 4 (“Looped transformers de…”), where broad 8-bit flipped “compose” to “coding” at KL 0.19289 nats. By comparison, `C + 8-bit keys` passed the 0.5 gate across all 127 positions with 1 flip, 0 large flips, and max gap 0.012 versus Candidate C’s 0.031, yet raised full-passage mean KL **1.9×** from 0.00317 to 0.00589 nats and lifted position 4 **15×** from 0.00452 to 0.06747 nats. Because `C + 8-bit keys` was never timed as a throughput arm, keeping keys in bf16 rests on tighter KL fidelity rather than a measured speed-parity claim. Earlier in Experiment 02, we also screened and rejected an 8-bit drafter backbone against the retained 4-bit DFlash 2 backbone (revisited in Series II).

::: {.pagebreak}
:::

![Figure 3. Top-2 next-token probabilities and KL divergence (nats) at position 4 after “Looped transformers de” on a fixed passage whose actual text continued with “couple,” missed by all four models. Full-passage mean KL stayed 0.00317 nats for Candidate C versus 0.00589 with 8-bit keys and 0.00725 for broad 8-bit.](figures/part1-fig3-kl.pdf){#fig-kl alt="Next-token probability and KL shift · “Looped transformers de”" layout="portrait" width="full"}

### Scheduling and selector shortcuts (Experiments 03–05)

[**Reading GPU words.** A tile is a block of outputs; a slot schedules work on it; an [expert](https://shriramsunder.com/writing/glossary/#gloss-moe) is one small specialist network inside a layer.]{.aside}Most of each round now ran inside the mixture-of-experts layers. Each token wakes only a few experts, so an **eight-row check**—the 1 current token plus 7 draft guesses—pulls many distinct experts from memory. We tested two GPU scheduling tweaks and a wider draft selector, requiring **at least a 3% saving** in median eight-row time on scheduling changes so we would not chase noise.

**Experiment 03: fewer schedule slots.** We let one schedule slot handle several tokens and experts, halving slots per output tile from 64 to 32. Median chat time moved from 42.48 to **41.55 ms**, a **2.2%** saving. Consistent across two sessions, yet short of our 3% bar—so we dropped it rather than complicate the runtime.

**Experiment 04: wider candidate selector.** We tested widening the draft selector from `K=16` to `K=32` candidates across five short-cap prompts (four held-out chat prompts plus one roofline control). Neither width approached 100 tok/s: on the short-cap grid, `K=16` ran 48.9–70.6 tok/s and `K=32` ran 47.1–72.3 tok/s. On the two prompts with visible-answer runs (`cold_glass` and `neighbour`), visible-only decode ran 48.8–78.1 tok/s (`K=16`) and 45.1–72.5 tok/s (`K=32`), while whole-run decode including reasoning ran 48.4–65.5 and 44.8–66.4 tok/s. Overlap barely moved on **draft slot 1** (71.0% → 71.2%), while draft slots 2–7 gained +1.0 to +3.3 percentage points. Worse, a four-seed diagnostic bootstrap against the unmodified model showed `K=32` raised sampled **negative log-likelihood**—how surprised the reference model is, in nats—by +0.05816 nats, with a 95% upper bound of **+0.0807 nats** past our +0.05-nat limit. Full release checks use 16 seeds.

**Experiment 05: sharing one input read.** Two matrix multiplies inside each expert read the same input vector, so reading it once looked promising. Across three prompts—`Chat`, short code, and why water collects on a cold glass—we compared the shared-input kernel against the unchanged baseline, **Control 1**, demanding at least 3% faster median time on *every* prompt in the same session. Our first session swung from +22.85% to −41.03%. Adding a duplicate **Control 2** exposed the trap: in the repeat session, unchanged Control 2 cut median short-code time by **7.87%**—a phantom win from session drift. Moving to AC power with 10 paired timing trials per prompt brought the two identical controls within **2.03%**, revealing that input sharing actually ran **8.09% to 14.75% slower** across all three prompts.

| Session | Chat | Short code | Water on a cold glass |
| :--- | ---: | ---: | ---: |
| Initial (12 trials, 1 control) | +22.85% | −4.35% | −41.03% |
| Repeat (15 trials, 2 controls) | −11.46% | +11.03% | +16.97% |
| AC power (10 trials, 2 controls) | +8.09% | +9.98% | +14.75% |
| Control 2, repeat (unchanged) | −5.28% | −7.87% | +0.49% |
| Control 2, AC power (unchanged) | −0.73% | +2.03% | −0.29% |

: Table 1. Change in median eight-row time relative to Control 1 in each Experiment 05 session. Lower is better. Only the AC-power session is trusted because its two identical controls stayed within 2.03%. {#tbl-shortcuts layout="full"}

## Building Candidate C: from runtime tuning to selective 8-bit {#building-candidate-c desc="Runtime bundle (A), 8-bit head (B), selective attention (C)."}

[**Same cap across A, B, and C.** Every candidate allowed 7 draft tokens. Experiment 10 re-timed all four rows under one protocol.]{.aside}Separating runtime tuning from weight precision, we built three named candidates atop our 96.52 tok/s fused DFlash 2 baseline:

- **Candidate A, runtime bundle with bf16 dense weights:** Combines three runtime upgrades before touching precision: **[Turbo](https://shriramsunder.com/writing/glossary/#gloss-turbo)**’s L2-resident Metal expert kernels keeping active expert data in fast [L2 and system-level cache](https://shriramsunder.com/writing/glossary/#gloss-l2-slc), earlier **packed attention** lowering the threshold from 1,024 to 64 cached keys so multiple rows share one sweep over past text, and a **[sampled tree](https://shriramsunder.com/writing/glossary/#gloss-sampled-tree)** check (Miao et al., 2024) verifying branching guesses together so backup branches survive if the primary path misses. On Candidate A alone, switching sampled decoding from a linear chain at 87.18 tok/s to a tree yielded similar observed *T*~1~ speed at **87.25 tok/s**, with no confidence interval measured.
- **Candidate B, plus 8-bit output layer:** Compresses only the [output layer](https://shriramsunder.com/writing/glossary/#gloss-lm-head), the large final matrix that scores candidate next tokens every round.
- **Candidate C, plus selective 8-bit attention:** Compresses attention’s query, value, gate, and output projections (`q_proj`, `v_proj`, `gate_proj`, and `o_proj`) to 8 bits while keeping keys `k_proj` in bf16.

| Candidate | Step added | Greedy tok/s | Sampled tok/s | Greedy ms/round | Tok/round |
| :--- | :--- | ---: | ---: | ---: | ---: |
| DFlash 2 | Fused Metal baseline | 96.52 | 80.69 | 45.92 | 4.43 |
| Candidate A | Turbo, packing, sampled tree | 99.08 | 87.25 | 44.08 | 4.35 |
| Candidate B | + 8-bit output layer | 100.11 | 88.16 | 43.11 | 4.31 |
| Candidate C | + Selective 8-bit attention | **105.98** | **92.48** | **40.39** | **4.27** |

: Table 2. Step-by-step build from the fused DFlash 2 baseline to Candidate C (Experiment 10). `Tok/round` includes the first token supplied by prompt processing; excluding it gives 4.25 for Candidate C. {#tbl-finalists layout="full"}

Candidate B reached **100.11 tok/s** greedy (99.72 tok/s counting only the 255 round-emitted tokens), sitting right on the 100 tok/s mark within run-to-run variation. **Candidate C** added **+5.87 tok/s** to hit **105.98 tok/s** greedy (105.57 round-only) and **92.48 tok/s** sampled. Because Experiment 10 averages two warmed greedy runs per prompt without formal confidence intervals (short code varied by 2.2%), formal paired intervals arrive in [Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/).

To see *how* Candidate C cleared 100 tok/s cleanly, Figure 4 plots **mean greedy speed** directly against **mean round time**, avoiding any ratio-of-means mismatch near the 100 tok/s threshold line. Moving from DFlash 2 to Candidate C trimmed tokens per round slightly (4.43 to 4.27, or 4.25 without the first prompt-supplied token), yet cut each round by **5.53 ms** (45.92 down to 40.39 ms), lifting Candidate B onto the 100 tok/s line and Candidate C decisively past it.

![Figure 4. Experiment 10 greedy speed and mean round time across all eight milestones relative to the 100 tok/s target. Each milestone uses its exact published mean speed (tok/s) and mean round time (ms), so setups above 100 tok/s genuinely clear the target.](figures/part1-fig4-roofline.pdf){#fig-roofline alt="Greedy speed vs time per round · full climb and 100 tok/s crossing" layout="portrait" width="full"}

## Testing whether speed preserved answer quality {#quality-contract desc="Margin checks, 22/22 tasks, and two limits."}

[**So far.** Opening goal: 100 tok/s without hurting quality. Section 3 caught broad 8-bit crossing the 0.5 score-gap bar.]{.aside}Throughput alone never earns a promotion. In **Experiment 06**, we tested Candidate C against the unmodified bf16 reference model on identical prefixes—like grading two students on the exact same exam—across 622 eight-row positions using three checks:

1. **Top-choice match:** How often did both models pick the exact same #1 next token?
2. **Score margin (logits):** When they disagreed, we subtracted the reference’s raw logit for C’s pick from its own top pick and flagged any gap above **0.5**.
3. **Full distribution ([KL divergence](https://shriramsunder.com/writing/glossary/#gloss-kl-divergence)) and real tasks:** Shift across the entire vocabulary in nats (natural logarithms), plus a 22-task capability suite covering code, math, structured answers, and long inputs.

| Check on Candidate C | Result | Interpretation |
| :--- | ---: | :--- |
| Top-choice disagreements | 6 / 622 | 99.04% agreement (unmodified 16-bit A had 5) |
| Largest logit gap | 0.27 | Below the 0.5 ceiling; no confident pick flipped |
| Disagreements above 0.5 | 0 | Zero high-confidence reversals |
| Mean / Max KL divergence | 0.002388 / 0.138711 nats | [Relative perplexity](https://shriramsunder.com/writing/glossary/#gloss-perplexity) shifted −0.08% |
| Real-world task score | 22/22 | Passed every check (bf16 scored 20/22; A and B scored 21/22) |

: Table 3. Experiment 06 quality contract on Candidate C (eight-row verification), tested separately from the Experiment 10 timing benchmark. {#tbl-tiers layout="full"}

On Experiment 06’s separate **token-force check** (Tier 3a, comparing committed greedy tokens across 576 forced positions), Candidate C recorded **7/576** mismatches versus **4/576** for the reference (**+0.52 pp** against a 0.50 pp tolerance). It passed the recorded statistical rule on the one-sided 95% lower bound (−0.42 pp) with 0 large-margin events and a max gap of 0.389. That lower-bound rule rejects only statistically demonstrated harm rather than proving strict non-inferiority.

Separately, a small **sampled-tree sanity check** (Tier 3b) compared the sampled linear chain against the sampled tree using **negative log-likelihood** (how surprised the reference model is by the generated text—lower is better) across **12 paired 128-token generations**, finding a difference of **0.0045** with **standard error** (uncertainty around that mean) **0.0823**. Two limits apply: 12 paired generations are too few to rule out small shifts, and this check ran on restored bf16 dense weights rather than Candidate C’s 8-bit projections.

### Two practical limits to keep in mind

First, **decode speed is not the whole wait.** Earlier we noted Candidate C’s 81.57 tok/s four-prompt end-to-end mean, averaging **4.17 s** elapsed time across eight greedy runs. On long code of 4,528 input tokens, Candidate C decoded at **105.22 tok/s** once it began replying, yet reading the prompt first dropped end-to-end throughput to **29.60 tok/s**—averaging 29.54 and 29.66 tok/s, or **8.65 s** total. For large inputs, prompt reading dominates.

Second, **floating-point rounding shifts with [prefill chunk](https://shriramsunder.com/writing/glossary/#gloss-prefill) size.** In Experiment 02, replaying the long-code prompt on the unmodified reference model with 256-token versus 512-token input chunks moved the same output token at position 9 from rank **3** to rank **1**. That shift is consistent with changing **accumulation order**—the order in which floating-point partial sums are added across chunks—though matched-chunk replay would be needed to test whether rounding order caused any of Table 3’s 6 disagreements.

## Methods, evidence, and what comes next {#methods-and-next desc="Run files, checkpoint IDs, and Part II preview."}

### Speed and baseline protocol

Experiment 10 records Figures 1–4 and Table 2 in `unified_m3max.json`, including the 127-position `kl_visual` check used in Figure 3. Each prompt decoded up to 256 tokens with reasoning effort set to `none`; Experiment 10 recorded counts and times without saving text, and Part II’s November 30 audit later found the same template stayed inside reasoning before visible prose. Prompt lengths were 108 tokens (short code), 4,528 tokens (long code), 57 tokens (math), and 71 tokens (chat). Every prompt averaged two warmed greedy runs or three sampled runs—seeds 42, 137, and 999—weighted equally across the four workloads. End-to-end throughput `e2e_tps` includes prompt reading, and elapsed wait times average `tokens / e2e_tps` per run, or `tokens / tps` for decode-only, rather than dividing 256 by a mean rate.

For reproducibility, the `llama.cpp` baseline used build `b12629` with `ngram-mod` and the `AD-Q4_K` [GGUF](https://shriramsunder.com/writing/glossary/#gloss-gguf) conversion `AtomicChat/Inkling-2-Mini-Uncensored-GGUF` (revision `8da1bfa3bfd1a7c5f2533f4b758f2400047d980c`, derived from `OpenUncensored/Inkling-2-Mini-Uncensored`; excluding a separate Experiment 07 `b12649` run whose drafter settings differed). The MLX target used `thinkingmachines/Inkling-2-Mini`. Early Experiment 01 broad 8-bit timing (192 tokens) lives in `bench_bf16_dflash2_t0.json` and `bench_tb8_dflash2_t0.json`. Experiment 02 also screened and rejected an 8-bit drafter backbone against the retained 4-bit DFlash 2 backbone (`experiments/02-council-adaptive-cap-and-tiles/README.md`).

### Quality and control records

Experiment 06 logs eight-row quality gates, Tier 3a token-force, and Tier 3b NLL checks in `turbo_quality_gates.json`, plus task scores in `turbo_tier4_results.json`. The prefill-chunk replay lives in `council_stock_oracle.json` from Experiment 02, halved slots in `fixed_grid_m3max_confirm.json` from Experiment 03, and the `K=16` vs `K=32` selector screen in `selector_width_summary.json` from Experiment 04. All three Experiment 05 sessions appear in the [evidence index](https://shriramsunder.com/papers/metal-evidence.html#part-i): initial 12-trial `fused_projections_m3max.json`, repeat 15-trial `fused_projections_m3max_confirm.json`, and AC-power 10-trial `fused_projections_m3max_ac.json`.

### Related work

Speculative decoding: [Leviathan et al. (2023)](https://arxiv.org/abs/2211.17192) and [Chen et al. (2023)](https://arxiv.org/abs/2302.01318). Tree verification: [Miao et al. (2024)](https://arxiv.org/abs/2305.09781). Block-diffusion drafting: DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)), extended in the DFlash 2 drafter release (Inco AI) and preceded here by DSpark (our earlier MLX reference drafter). Roofline framing for the `Chat` prompt follows [Williams et al. (2009)](https://doi.org/10.1145/1498765.1498785).

### Where this story goes next

Candidate C pushed single-laptop greedy decode past 100 tok/s while passing Experiment 06’s recorded checks—leaving the **84.63 tok/s** `Chat` holdout from Figure 1. In **[Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/)**, a separate November 29 paired benchmark tests dynamic branch pruning (**D-Cut**) and a smaller draft shortlist: Turbo v3 lifts that `Chat` benchmark from **85.57 tok/s** (Turbo v2, also with D-Cut) to **93.82 tok/s** and the four-prompt greedy mean to **113.05 tok/s**. Separate November 30 tests stayed inside reasoning on 256-token runs, while four direct visible-prose prompts ran 75.31–85.46 tok/s greedy (mean 80.77; 85.46 on `chat_prose`, 74.10 sampled). Next, **[Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/)** applies Experiment 05’s AC-power control lesson—adding formal 95% intervals—to test four bets against the hardware ceiling, before **[Qwen4-35B-A3B on Metal](https://shriramsunder.com/writing/qwen4-35b-a3b-on-metal/)** carries fused Metal kernels, DFlash 2 block drafting, and draft-vocabulary shortlisting onto a 43 GB hybrid model.

## Appendix A: Technical Glossary {#glossary .unnumbered desc="Plain-English terms introduced in this paper."}

### Speculative decoding {#gloss-speculative-decoding}

A small model proposes several tokens. The target checks them together. A useful proposal lets the target return more text in one round.

### Drafter {#gloss-dspark-dflash}

DSpark and DFlash 2 propose possible continuations. The main model checks their proposals.

### Block-diffusion drafter {#gloss-block-diffusion}

A helper model that predicts an entire block of candidate next tokens in a single parallel forward pass (then rescores top candidates), rather than generating one guessed token at a time.

### Round and acceptance {#gloss-round-acceptance}

The target can accept part of a proposal and add a token of its own. Tokens per round counts the complete output of that round.

### Decode speed (tok/s) {#gloss-tok-per-sec}

Divide output tokens by the seconds spent on generation, excluding prompt processing. Series I headline rates include the prompt-supplied first token; Series II (Qwen4) excludes it. At temperature zero, the model selects the highest score; at temperature one, it samples from the distribution.

### Sampled tree {#gloss-sampled-tree}

A tree holds several possible continuations. When the target rejects a candidate, another branch can still supply a token.

### Mixture of experts (MoE) {#gloss-moe}

A router selects a few small networks, or experts, for each token. Tokens in the same batch can use different experts.

### Looped transformer {#gloss-looped-transformer}

The model applies some layers more than once (for example, Inkling-2-Mini runs 6 outer layers once, 12 middle layers three times, and 6 final layers once, yielding 48 layer visits from 24 distinct layers). A count of layer visits includes these repeats.

### L2 and system-level cache {#gloss-l2-slc}

Fast memory near the processors can hold recently used data. A cache hit avoids another trip to main memory.

### Evaluation harness {#gloss-evaluation-harness}

The test software runs prompts, records timing and checks answers. Its prompt format, input block size and token limits affect the comparison.

### Metal {#gloss-metal}

Apple’s low-level GPU programming framework for Apple Silicon, used by MLX and our custom fused kernels.

### Unified memory and bandwidth wall {#gloss-unified-memory}

The CPU and GPU share one memory pool. When single-request decode speed is limited by how fast weights stream from memory rather than by GPU arithmetic, it hits the memory-bandwidth wall.

### Kernel fusion {#gloss-kernel-fusion}

Combining several separate GPU steps into one Metal program so intermediate results stay near the compute cores instead of bouncing through memory.

### Turbo kernels {#gloss-turbo}

Custom Metal GPU programs engineered to keep active mixture-of-experts weights and routing closer to L2/system cache across multi-token verification rounds.

### Prefill and prefill chunk {#gloss-prefill}

Prefill reads the input prompt before decoding starts. Large prompts are split into fixed-size prefill chunks (such as 256 or 512 tokens) to control memory use and improve GPU efficiency.

### Output layer and attention weights {#gloss-lm-head}

The output layer scores possible next tokens. Candidate C (the selective 8-bit `qvgo8` setup) also compresses the query, value, gate, and output weights in attention while keeping keys in bf16 precision.

### Bfloat16 (bf16) {#gloss-bf16}

Brain float 16: a 16-bit number format with wide range and coarse precision. Two nearly tied scores can round to the exact same value.

### MXFP8 and NVFP4 {#gloss-fp4-fp8}

These formats store groups of weights with a scale. MXFP8 uses eight bits per weight and NVFP4 uses four, apart from the scales.

### Quantization {#gloss-quantization}

Represent weights with fewer possible values. This saves space and can change a token score.

### Kullback–Leibler divergence (KL) {#gloss-kl-divergence}

A measure of the shift between two next-token probability distributions, reported in nats (computed using natural logarithms). Zero means identical distributions; a small average can hide a large shift at one position.

### Logit and score margin {#gloss-logit}

A logit is a model’s raw score for a token before converting scores to probabilities. The score margin (gap) subtracts the reference model’s logit for a candidate’s pick from the reference’s own top pick.

### Perplexity {#gloss-perplexity}

A measure of how difficult a text is for the model to predict. It rises as the model assigns lower probability to the observed tokens.

### GGUF weights {#gloss-gguf}

A single-file model format commonly used by `llama.cpp`. `AD-Q4_K` identifies the 4-bit quantized file used for our baseline comparison.

### Reasoning channel {#gloss-reasoning-channel}

Internal `<think>` tokens emitted before a model writes its visible answer. A 256- or 1,024-token timing cap can end before any visible prose begins.
