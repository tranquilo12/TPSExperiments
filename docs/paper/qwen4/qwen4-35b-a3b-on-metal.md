---
title: "Qwen4-35B-A3B on Metal"
subtitle: "Carrying Inkling’s fused Metal kernels, DFlash 2 drafting, and shortlisting to a 43 GB hybrid model"
eyebrow: "Apple Silicon Inference · Series II"
author: "Shriram Sunder"
date: "December 2026"
contact: "shriramsunder.com · github.com/tranquilo12/mlx-dspark"
footer: "Qwen4-35B-A3B on Metal · Experiments 16–19"
palette: riso
edition: reader
paper: letter
tables: flow
contentsintro: "A 43 GB hybrid model on one M3 Max: audit, width sweep, Metal fusion, 32K flat memory, and QA."
---

::: {.pagebreak}
:::

On a MacBook Pro M3 Max running a **43.02 GB** hybrid model, fused Metal kernels and block drafting cut observed 256-token code decode from **6.16 to 3.21 seconds**. Across the broader benchmark mean, lifting decode from **42.61** to **98.34 tok/s** projects a 256-token reply dropping from about 6.0 to **2.6 seconds** (excluding prompt reading). Longer 1,024-token math traces fell from 23.1 to **7.2 seconds**, turning a focus-breaking pause into a brief wait.

In Series I ([Part I](https://shriramsunder.com/writing/chasing-100-tps-on-metal/), [Part II](https://shriramsunder.com/writing/m3max-turbo-v2-v3/), and [Part III](https://shriramsunder.com/writing/m3max-ceilings-and-shortlists/)), we pushed `Inkling-2-Mini`, a 21 GB [looped](https://shriramsunder.com/writing/glossary/#gloss-looped-transformer) model, past 100 tok/s on one M3 Max. Visible technical prose stayed below that mark. Here weights double to **43.02 GB** decimal (40.07 [GiB](https://shriramsunder.com/writing/glossary/#gloss-gib-gb) binary), and sliding-window attention becomes a 3:1 hybrid stack. This paper tests whether fused [Metal](https://shriramsunder.com/writing/glossary/#gloss-metal) kernels, [DFlash 2](https://shriramsunder.com/writing/glossary/#gloss-block-diffusion) block drafting, and [draft-vocabulary shortlisting](https://shriramsunder.com/writing/glossary/#gloss-frspec) still pay off on a community-modified MLX conversion of **Qwen4-35B-A3B**. Exact checkpoint IDs appear in Appendix B.

Think of Qwen4’s **3:1 hybrid stack** as four parts:

- **30 fast-memory layers ([Gated DeltaNet](https://shriramsunder.com/writing/glossary/#gloss-gdn), `GDN`):** Recurrent linear-attention layers that summarize earlier text into a *fixed-size state*, keeping memory nearly flat even at 32,768 tokens.
- **10 selective-lookup layers ([Sparse Attention](https://shriramsunder.com/writing/glossary/#gloss-qsa), `QSA`):** Placed every fourth layer to jump back to specific spans of distant text.
- **4-lane residual highway ([Hyper-Connections](https://shriramsunder.com/writing/glossary/#gloss-hc), `HC=4`):** Four parallel data streams mixed and normalized around each layer.
- **Layer-2 n-gram memory ([Per-Layer Embeddings](https://shriramsunder.com/writing/glossary/#gloss-ple), `PLE`):** An extra lookup table that must rewind cleanly whenever a speculative guess is rejected.

Two measurement conventions separate Series II from Series I before reading the headlines. First, [decode speed](https://shriramsunder.com/writing/glossary/#gloss-tok-per-sec) here **excludes** the prompt-supplied first token, whereas Series I headline rates include it. GPU memory telemetry uses binary **[gibibytes (`GiB`)](https://shriramsunder.com/writing/glossary/#gloss-gib-gb)** of 1,073,741,824 bytes each, so 43.02 GB of weights equal 40.07 GiB. Second, all 20/20 primary timed math runs spent their 1,024-token budget inside the [reasoning channel](https://shriramsunder.com/writing/glossary/#gloss-reasoning-channel) without closing `</think>` to emit a visible answer.

::: {.callout title="Summary of results: Speed and memory"}
We combined a 16-bit [bf16](https://shriramsunder.com/writing/glossary/#gloss-bf16) block drafter, a smaller draft shortlist, and fused Metal kernels on Qwen4-35B-A3B. Primary sampled mean decode rose from **42.61 to 98.34 tok/s** (**2.31×** arithmetic ratio; **2.233×** geometric mean of paired block ratios, 95% confidence interval (CI) [2.038, 2.468]). Timed math stayed inside reasoning. Peak GPU memory stayed nearly flat within roughly 2 GiB up to 32,768 tokens. Experiment 19 breaks down exact per-workload gains, pooled token-weighted rates, and memory noise.
:::

::: {.callout .caveat title="Summary of results: Quality contract"}
Low-level GPU parity, float32 reference scoring, and primary sampled likelihood all passed. On 36 paired question-answering (QA) items, the champion slipped by one item (29 to 28); the small sample passed [McNemar’s test](https://shriramsunder.com/writing/glossary/#gloss-mcnemar) yet could not rule out an unacceptable −2 percentage-point drop ([non-inferiority](https://shriramsunder.com/writing/glossary/#gloss-mcnemar)). Most importantly, **the locked quality contract failed its unrestricted sampling gate**. Over five unrestricted pairs, even the lower confidence bound (+0.0540 nats; 95% CI [+0.0540, +0.6568], where nats measure surprise via natural logarithms) exceeded our +0.05-nat ceiling. A 25-pair follow-up probe spanned zero yet still could not rule out a +0.05-nat drop, and greedy output differed from stock on all five workloads.
:::

## Experiment 16: Where does time go, and which tap wins? {#exp16 desc="Protocol, weight audit, component roofline, and Tap A."}

[**Test machine.** M3 Max, 128 GB [unified memory](https://shriramsunder.com/writing/glossary/#gloss-unified-memory), 329.1 GB/s DRAM, 1 stream. 40 layers, 256 experts, 8 active/token, 248,320-token vocab.]{.aside}**Benchmark protocol.** Primary sampled results *T*~1~ use temperature 1.0 with [nucleus and top-*k* filtering](https://shriramsunder.com/writing/glossary/#gloss-top-p-top-k), keeping 95% probability mass (`top_p = 0.95`) and at most 20 choices (`top_k = 20`). Standard replies stop at 256 tokens, while math runs stop at 1,024 tokens. Prompt lengths appear in Appendix B, and labels name target buckets.

Counterbalanced [`A/B/B/A`](https://shriramsunder.com/writing/glossary/#gloss-counterbalanced-ab) stages run 7 blocks per workload across five workloads: 1 greedy, 5 primary sampled, and 1 unrestricted `raw` block (35 blocks total). Excluding chat leaves 28 blocks. Primary speed also drops the 4 greedy and 4 unrestricted blocks to keep **20 primary sampled blocks**. Those 20 blocks combine by [geometric mean](https://shriramsunder.com/writing/glossary/#gloss-geomean) (the unweighted primary mean weights the four non-chat workloads equally). Tier 3 primary sampled likelihood evaluates all **25 primary sampled pairs** across all five workloads. Across the 12 non-chat primary code blocks where all four runs emitted exactly 256 tokens, we also tracked observed decode seconds directly.

Experiment 17 ran those comparison blocks without separate baseline checks. Experiment 19’s 18-block ablations used symmetric 2.00% **drift retries** without separate A/A controls. A drift retry re-runs any block whose two repeats of one compared setup (or **arm**) drift past 2.00%. The two 35-block Experiment 18 stages and the 35-block Experiment 19 champion stage added five repeated [A/A controls](https://shriramsunder.com/writing/glossary/#gloss-aa-control) per stage alongside drift retries. Each control times one setup against itself to measure baseline variation. Every promoted setup must also clear the four-tier quality contract in [Section 5](#champion-qa). It covers GPU parity and rollback (Tier 1), float32 oracle scoring through 16K (Tier 2), paired excess negative log-likelihood ≤ +0.05 nats (Tier 3), and visible math plus 36-item QA (Tier 4).

Before timing a single token, Experiment 16 checked every weight shard and rollback hook. All 9 shards and 2,191 indexed keys matched shard headers. Some checkpoints store residual norm weights as an offset `w` near zero and add 1 at load time. This checkpoint already stores effective `1+w` values near 1.0 (median 0.996 across 81 tensors), so our loader leaves them unchanged. Both DFlash 2 drafters matched their byte budgets (790.3 MB bf16 and 539.2 MB 8-bit, saving 251.2 MB). All 34 Tier 1 GPU rollback checks passed.

### Where does a single step spend time?

[**Emitted vs accepted.** Width `m` checks 1 token plus `m − 1` guesses; emitted equals accepted plus 1.]{.aside}Five workloads spanned 23.08–25.06 ms at width 1 with no drafting. Table 1 breaks down `chat_prose-512` across widths 1, 6, and 16 to separate fixed layer costs from [mixture-of-experts](https://shriramsunder.com/writing/glossary/#gloss-moe) routing growth.

| Component (`chat_prose-512`) | m = 1 | m = 6 | m = 16 |
| :--- | ---: | ---: | ---: |
| Mean distinct experts/layer (count) | 8.0 | 28.1 | 48.7 |
| Routed experts (`routed_moe`, ms) | 3.34 | 11.95 | 25.50 |
| Gated DeltaNet (`gdn`, ms) | 5.47 | 6.01 | 8.05 |
| Hyper-connections (`hc`, ms) | 5.44 | 7.04 | 8.54 |
| Sparse attention (`qsa`, ms) | 1.77 | 1.93 | 2.57 |
| Output layer (`lm_head`, ms) | 0.96 | 1.13 | 1.60 |
| Per-layer embeddings (`ple`, ms) | 1.18 | 1.38 | 1.08 |
| Router, shared MoE, embedding, glue (ms) | 4.82 | 5.52 | 5.32 |
| **Measured step total (ms)** | **23.29** | **35.54** | **52.08** |
| Routed experts bandwidth floor (ms, ref.) | 2.49 | 8.70 | 15.22 |

: Table 1. Experiment 16 component timings (`exp16_summary.json`). Measured step totals minus component sums equal +0.32 ms (m=1), +0.57 ms (m=6), and −0.58 ms (m=16), within 1.6% unaccounted time. At width 6, `routed_moe` grows 3.58× as distinct experts climb from 8.0 to 28.1. The final bandwidth-floor row is a hardware reference excluded from component sums. {#tbl-p0 layout="full"}

That [roofline](https://shriramsunder.com/writing/glossary/#gloss-roofline) compares measured step times against Apple Silicon’s hardware ceilings, where memory bandwidth dominates single-stream decode. At `m = 1`, `gdn` and `hc` take nearly half the step (Table 1), so tuning attention or the output head alone misses the bottleneck. At `m = 6`, routed experts take 11.95 ms against an **8.70 ms** bandwidth floor on 329.1 GB/s DRAM (1.37× that limit, a 3.25 ms measured gap above the floor). By `m = 16`, distinct experts climb steeply and routed MoE hits 25.50 ms (1.68× its 15.22 ms floor), warning us to keep draft chains narrow.

### Picking the right drafter tap (and testing a bad one)

[**Tap control.** `A`–`E` compare five feature sets; `wrong` reverses those inputs.]{.aside}[Speculative decoding](https://shriramsunder.com/writing/glossary/#gloss-speculative-decoding) only works when the drafter reads informative hidden states from the target. At width 8, we ran 8 fixed-prefix greedy rounds per workload (unlike Experiment 17’s sampled sweep). We compared five feature-capture schemes plus the reversed `wrong` control. **[Tap A](https://shriramsunder.com/writing/glossary/#gloss-tapa)** pulled attention hyper-connection outputs from layers 20, 24, 28, 32, and 36. It led at **4.92** emitted tokens per round (6.50 math, 3.33 code), a **19.8%** relative lead over E (4.10). Schemes D (3.52), B (2.96), C (2.40), and `wrong` (1.35) trailed behind.

::: {.callout .verdict-pass title="Experiment 16 decision"}
The checkpoint audit, component roofline, and negative-control tap screen all passed. **Tap A** unlocked Experiment 17, focusing fusion on routed experts, hyper-connections, and Gated DeltaNet.
:::

## Experiment 17: How wide should drafting be? {#exp17 desc="Width sweep, 8-bit drafter, FR-Spec, oracle."}

[**MoE union tax.** Extra unaccepted guesses pull extra [experts](https://shriramsunder.com/writing/glossary/#gloss-moe) from memory, slowing every token that *did* match.]{.aside}With Tap A locked, Experiment 17 answered three questions before we wrote custom Metal kernels. How many draft tokens should we check per round? Does an 8-bit drafter match bf16? And does `FR-Spec` shortlisting help on Qwen4’s 248,320-token vocabulary?

Sweeping widths `m = 2, 4, 6, 8` on one sampled seed (`seed 42`) exposed a classic sparse-MoE tradeoff, plotted in Figure 1. Raising width lifted math emitted tokens per round from 1.93 to 5.25. Verification and draft time rose steeply alongside it. On chat prose, emitted tokens peaked at width 6 (2.61) and slipped at width 8 (2.34), pulling chat down to the crimson bar. Primary mean speed peaked at **`m = 6` (75.14 tok/s)**, ahead of both neighbors.

![Figure 1. Primary mean throughput (four non-chat workloads, *T*~1~) versus chat prose across draft widths in Experiment 17. Width 6 peaks before the MoE union tax pulls width 8 down on chat.](figures/qwen4-fig2-moe-and-width.pdf){#fig-qwen4-fig2-moe-and-width alt="DFlash 2 width sweep · Experiment 17 (tok/s)" layout="portrait" width="full"}

Two isolated paired A/B tests then separated drafter precision from shortlisting. The drafter speed rule required geo-mean ≥ 0.99× and minimum ratio ≥ 0.97×. The 8-bit drafter **passed** the geometric-mean threshold at 0.995× (95% CI [0.943, 1.049]; 73.70 → 73.60 tok/s). It **failed** the 0.97× minimum ratio (0.788×). It also independently failed its stock-referenced Tier 3 quality check: primary excess [negative log-likelihood (NLL)](https://shriramsunder.com/writing/glossary/#gloss-nll) hit +0.0449 (95% CI [−0.0107, +0.1069], past +0.05 nats), keeping bf16 locked.

Enabling [`FR-Spec`](https://shriramsunder.com/writing/glossary/#gloss-frspec) shortlisting shrinks the drafter’s scoring table to **65,536 tokens**, just 26.4% of Qwen4’s 248,320 vocabulary. Unlike Part III’s empirical corpus frequency list, Qwen4 sums tokenizer merge rank and descending codebook-norm rank (sorting tokens by embedding-vector magnitude). It also reserves fixed anchors such as special tokens, punctuation, digits, and keywords like `def` and `return`. Shortlisting used a separate primary-mean promotion rule rather than the 0.97× floor. Primary mean rose to 76.39 tok/s, a **+3.47%** geometric-mean gain (1.035×, 95% CI [1.004, 1.066]; token-weighted pooled +3.53%). Gains were uneven: `chat_prose-512` (0.997×) and `long_code-16384` (0.995×) stayed flat. Across all 25 blocks, the interval included no change (1.027×, 95% CI [0.998, 1.056]). Aggregate shortlist gains, minimum ratio, and legacy drift exceptions appear in Appendix B (per-block rows live in `exp17_summary.json`).

### Calibrating the clean-room oracle baseline

[**Why calibrate?** Stock width-6 isolates real bugs from bf16 rounding.]{.aside}Before writing fused kernels, we measured unmodified stock width-6 against an independent float32 [clean-room oracle](https://shriramsunder.com/writing/glossary/#gloss-oracle). Across 5,632 positions, mean [KL divergence](https://shriramsunder.com/writing/glossary/#gloss-kl-divergence) was **0.01189**, high-confidence flip rate (margin > 0.50: candidate pick > 0.50 reference logit points below top-1) **0.515%**, and greedy mismatch **5.10%**. Later excess KL and flip checks in Experiment 19 subtract this baseline rather than zero.

::: {.callout .verdict-pass title="Experiment 17 decision"}
All 35 direct comparison blocks against stock `m = 1` tested **width-6 bf16 without shortlisting** (41.71 → 73.83 tok/s, 1.714×). Separately, the shortlist A/B timed **width-6 bf16 plus shortlist against width-6 bf16** (+3.47% geo-mean, 1.035×). Experiment 17 therefore picked **width 6 + bf16 drafter + shortlist**. Experiment 18 supplied the missing direct comparison against stock `m = 1`.
:::

## Experiment 18: Do drafting and fusion each pay off? {#exp18 desc="Stock confirmation vs fused Metal and O(1) rollback."}

[**ABBA controls.** Each 35-block stage runs [A/B/B/A](https://shriramsunder.com/writing/glossary/#gloss-counterbalanced-ab) plus five A/A controls to measure repeat variation and reduce steady thermal drift.]{.aside}Experiment 18 carried forward Part III’s [counterbalanced block discipline](https://shriramsunder.com/writing/glossary/#gloss-counterbalanced-ab). Two separate 35-block stages kept drafting gains and custom GPU kernel gains decoupled. Exact logged configuration IDs appear in Appendix B.

### Confirming width 6 + shortlist on the stock path

On the unmodified MLX path, all 38 parity checks passed. **Width-6 + shortlist** raised primary mean decode from **43.43 to 76.95 tok/s** (**1.704×**). The retry gate checks *within-arm* drift (`A1` vs `A2` and `B1` vs `B2` ≤ 2.00%) and discarded 11 of 51 attempts. Separately, Table 2 reports **max A/A offset**, the largest *between-arm* mean gap across the five retained controls (1.03%).

::: {.pagebreak}
:::

### Direct fused Metal kernels and constant-time rollback

[**O(1) rollback.** Rewinds `GDN`, `QSA`, `PLE` state in place without KV copies.]{.aside}Python hook dispatch and separate layer launches left M3 Max bandwidth unused. Our fused runtime replaced hooked execution with direct [kernel fusion](https://shriramsunder.com/writing/glossary/#gloss-kernel-fusion) primitives. These fuse hyper-connections, Gated DeltaNet norms and recurrence, sparse MoE routing, concatenated 8-bit projections, and the sparse attention selector. They pair with constant-time rollback across all three stateful subsystems.

Before timing, all **42** GPU parity and rollback tests passed. Forty-layer checks at widths 6 and 8 cleared tolerances (relative L2 error, root-mean-square error over reference root-mean-square, ≤ 0.015; max absolute error ≤ 0.4; per-layer logs absent from `parity.log`). Negative controls confirmed that deliberate offset corruption and skipped rewinds trigger immediate failures. Holding `FR-Spec` off on both arms isolated kernel speed alone. Fusion lifted **width-6 without shortlisting** from **76.03 to 99.32 tok/s** (**1.295×**). Its retry loop discarded 15 of 55 attempts. Max between-arm A/A offset reached **3.24%** after one width-6 chat control passed the 2.00% within-arm gate yet drifted between arms, motivating explicit cooldowns in Experiment 19. Tables 2 and 3 summarize both stages.

| Stage | Reference | Candidate | Ref | Cand | Geo-mean (95% CI) | Max A/A offset |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Exp 18 confirm | Stock baseline | Width-6 + shortlist | 43.43 | 76.95 | 1.704× [1.540, 1.906] | 1.03% |
| Exp 18 turbo | Width-6 drafter | Fused width-6 | 76.03 | 99.32 | 1.295× [1.209, 1.381] | 3.24% |

: Table 2. Isolated Experiment 18 35/35 ABBA progression (primary mean n = 20, T=1, tok/s). Max A/A offset reports the largest between-arm mean gap across retained controls (distinct from the 2.00% within-arm retry gate; rejected attempt counts appear in Appendix B). Workload-bootstrap 95% CIs: confirm [1.445, 2.227], turbo [1.239, 1.344]. Exp 18 turbo held shortlisting off. {#tbl-stages layout="full"}

| Workload (Exp 18) | Confirm (stock → cand) | Turbo (base → fused) |
| :--- | ---: | ---: |
| Math reasoning (512) | 44.96 → 115.26 (2.561×) | 107.38 → 145.92 (1.360×) |
| Short code (512) | 45.24 → 71.45 (1.577×) | 78.28 → 101.60 (1.299×) |
| Long code (4,096) | 41.89 → 61.56 (1.464×) | 60.71 → 73.69 (1.216×) |
| Long code (16,384) | 41.64 → 59.53 (1.427×) | 57.76 → 76.05 (1.311×) |
| Chat prose (512, sep.) | 45.39 → 60.07 (1.320×) | 58.35 → 77.85 (1.336×) |
| **Primary mean (n = 20)** | **43.43 → 76.95 (1.704×)** | **76.03 → 99.32 (1.295×)** |

: Table 3. Per-workload Experiment 18 confirm and turbo means (primary sampled T=1). {#tbl-e18-pw layout="full"}

::: {.callout .verdict-pass title="Experiment 18 decision"}
Speculation (confirm, 1.704×) and direct fused Metal kernels (turbo, 1.295×) each cleared +3% independently with passing GPU parity. Experiment 19 stacked both, added cooldowns, tested two ablations, scaled to 32K, and ran the four-tier quality contract.
:::

## Experiment 19: Ablations and 32K context scaling {#exp19 desc="8-bit/DynamicCut probes, hygiene, and 32K memory."}

Experiment 19 closed the Qwen4 track across five guarded stages. Automated checks confirmed idle GPU usage and nominal starting thermals before every stage (allowing `fair` under sustained load), while timing loops retried blocks whose within-arm drift exceeded 2.00%. The ablation run rejected 15 attempts, and the champion run rejected 14 attempts (exact splits appear in Appendix B).

### Testing an 8-bit drafter and adaptive width control

[**Promotion rule.** Each 9-block probe required geo-mean ≥ 1.03× and 95% CI lower > 1.00×.]{.aside}Before running the full 35-block benchmark and four-tier quality audit in [Section 5](#champion-qa), we screened two extra ideas quickly so we could freeze the winning stack once. Both probes ran atop the **stacked champion**: the width-6 bf16 drafter, `FR-Spec` shortlist, and fused Metal kernels from Experiments 17–18.

First, we retried an **8-bit quantized drafter**, echoing Inkling’s rejected 8-bit drafter *backbone* from [Part I Experiment 02](https://shriramsunder.com/writing/chasing-100-tps-on-metal/#dead-ends). Second, we built **DynamicCut**, an adaptive width controller distinct from Inkling’s score/depth tree pruner ([D-Cut](https://shriramsunder.com/writing/glossary/#gloss-d-cut)). It adjusts the next round’s width using an [exponential moving average](https://shriramsunder.com/writing/glossary/#gloss-ema) of emitted tokens and resets to full width every eighth round.

For **prefill hygiene**, both arms kept **2,048-token prefill pieces**. The candidate raised the KV/index cache growth step to **4,096 tokens** and trimmed drafter tap caches to the trailing 2,047 tokens. That tested whether cache growth slowed [time to first token (TTFT)](https://shriramsunder.com/writing/glossary/#gloss-ttft). Table 4 summarizes all four checks (probe workloads appear in Appendix B).

| Probe | Comparison | Ref → Cand | Ratio (95% CI) | Verdict |
| :--- | :--- | ---: | ---: | :---: |
| 8-bit drafter | bf16 vs 8-bit (9 blocks) | 93.50 → 92.30 | 0.989× [0.947, 1.038] | [✗ Reject]{.verdict-fail} |
| Width ctrl | Off vs on (9 blocks) | 83.27 → 81.84 | 0.983× [0.944, 1.019] | [✗ Reject]{.verdict-fail} |
| Hygiene 16K | Legacy vs 4K step (4 slots) | 14.35 → 14.37 s | 0.999× | Flat |
| Hygiene 32K | Legacy vs 4K step (4 slots) | 29.70 → 29.41 s | 1.010× | Flat |

: Table 4. Experiment 19 ablations (`ablations.json`, tok/s) and prefill hygiene A/B (`scaling.json`, TTFT seconds). {#tbl-rejected layout="full"}

::: {.callout .verdict-fail title="Reject 8-bit drafter and adaptive width control"}
Both speed probes missed the 1.03× promotion rule and fell slightly below baseline. The 8-bit drafter ([0.989×]{.loss}) ran faster per draft step yet lost emitted tokens. DynamicCut ([0.983×]{.loss}, 95% CI [0.944, 1.019], spanning equal speed) showed lower emitted tokens per round and periodic resets in round logs. The 9-block test did not isolate their separate effects. Both were dropped, locking the **stacked champion**.
:::

### Flat memory from 512 to 32,768 tokens

[**Suffix confound.** Slicing kept template tokens at 512 and 8,192, omitting `"Summarize this source."` kept at 4,096, 16,384, and 32,768.]{.aside}Prefill hygiene left TTFT effectively flat at 16K and 32K (Table 4). Yet memory measurements carry noticeable repeat noise because telemetry reads device-wide “In use system memory” in binary GiB. At 32K, two identical legacy runs differed by **0.86 GiB** in the published run. In the earlier guarded run, they differed by **1.76 GiB** (46.45 vs 44.69 GiB; TTFT 31.1 vs 48.6 s).

At 16K and 32K, both phases fed identical untruncated prompts. Comparing only hygiene-enabled greedy champion runs (16-token cap in hygiene vs 128-token cap in scaling) shows peak memory moving with decode budget and repeat noise (Appendix B). Note that scaling also timed stock and sampled arms.

Figure 2 plots the latest valid run (`20261220T113610Z-scaling`, n = 1 per context; sampled champion clocks **1341–1373 MHz**). An earlier guarded run (`20261220T112331Z-scaling`) held lower GPU clocks (`nominal` vs `fair` at 32K) and stopped early on short budgets. That earlier run showed a wider 0.94 GiB memory span (vs 0.46 GiB published) and slower 32K prefill hygiene (Appendix B). Because the 1.76 GiB repeat spread exceeds both the 0.46 GiB champion span and +1.48 GiB stock shift, treat memory as flat within roughly 2 GiB.

![Figure 2. Side-by-side context scaling from 512 to 32,768 tokens (T=1, seed 42, n=1 per row): decode speed stays 1.65× to 2.42× faster than stock. The 0–52 GiB memory axis preserves the ~45 GiB footprint and <3 GiB overhead; champion varied only 45.33–45.79 GiB (0.46 GiB span; +0.32 GiB net), inside both the 0.86 GiB published and 1.76 GiB earlier 32K repeat spreads. Stock grew +1.48 GiB; greedy scaling peaked at 45.85 GiB.](figures/qwen4-fig3-context-scaling.pdf){#fig-qwen4-fig3-context-scaling alt="Context scaling · T=1, seed 42 (tok/s and peak GPU memory)" layout="portrait" width="full"}

| Context | T1 speedup | Greedy tok/s | Draft / verify (ms) | Tokens / round | TTFT (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 512 | 2.42× | 145.18 | 4.36 / 27.58 | 3.43 | 0.46 |
| 4,096 | 1.68× | 72.85 | 4.53 / 29.16 | 2.49 | 3.36 |
| 8,192 | 1.78× | 69.73 | 5.04 / 31.50 | 2.95 | 7.00 |
| 16,384 | 1.65× | 62.89 | 5.01 / 31.58 | 2.70 | 14.43 |
| 32,768 | 1.69× | 52.41 | 5.02 / 32.01 | 2.70 | 29.85 |

: Table 5. Complementary Experiment 19 scaling metrics (`scaling.json`, seed 42, n=1 per row). `T1 speedup`, `Draft / verify`, `Tokens / round`, and `TTFT` are primary sampled T=1; `Greedy tok/s` is T=0 (512 greedy: 145.18 vs 44.48 stock, 3.26×). {#tbl-scaling layout="full"}

Scaling stayed remarkably steady even as context lengthened sixty-four-fold. Median verify time crept up only modestly (Table 5), while stock peak memory grew slowly and champion overhead stayed under 3 GiB across the sweep. The sharp drop between the shortest row and 4K may reflect the prompt-slicing confound noted beside Figure 2 (no matched control isolated it, and the sliced 8,192 row stayed at 1.78×). Echoing Part I, decode speed is never the whole wait: at 32K, reading the prompt alone reaches **29.85 seconds**.

::: {.pagebreak}
:::

## Stacked champion and four-tier quality contract {#champion-qa desc="35/35 ABBA, greedy diffs, 4-tier QA, raw probe."}

[**So far.** Both ablations missed the speedup bar and memory stayed flat within roughly 2 GiB through 32K, setting up the final benchmark and quality audit.]{.aside}Passing all 42 parity checks, the **stacked champion** lifted primary mean decode from **42.61 to 98.34 tok/s** (**2.31×** arithmetic ratio). Its max between-arm A/A offset was **0.256%** on stock-`m=1` controls (versus 1.03% in Experiment 18 confirm). Experiment 18 turbo’s 3.24% max came from one width-6 chat control. Its other four controls stayed ≤ 0.192%, and four of five champion controls passed on attempt 1, so cooldowns alone cannot explain the lower offset.

Because different averaging rules emphasize different workloads, we report three views of the same runs. The **primary mean** weights the four non-chat workloads equally (2.233× geometric mean across blocks, 95% CI [2.038, 2.468]; arithmetic ratio 2.31×). Excluding token 1, it is the closest match to Part I and Part II’s four-prompt headlines. Including chat across all 25 sampled blocks gives 2.149× (95% CI [1.987, 2.346]). Matching Part III’s token-weighted pooled rule (emitted tokens divided by decode seconds) across the 20 non-chat primary blocks yields **43.26 to 108.51 tok/s** (**2.51×**).

Four limits keep those headline numbers honest:

- **Math stayed inside reasoning and thermals reached `fair`.** All 20/20 primary timed math runs hit the token cap inside `<think>` with zero closing tags, measuring reasoning throughput rather than visible answers. Across all 35 champion blocks, 32/140 trials recorded `fair` thermals, including all 20/20 primary math trials (both arms ran `fair` in those blocks; all 280 Experiment 18 trials stayed `nominal`).
- **Stock finished cleanly on three sampled short-code seeds while the champion hit the cap.** On seeds 42, 999, and 7777, both stock repeats ended on the end-of-sequence token at 233, 163, and 250 tokens, whereas the champion ran to the 256-token cap mid-answer. Raw tok/s hides this completion difference; greedy short-code lengths appear in Table 6.
- **Shortlisting was not re-isolated.** `FR-Spec` was measured alone only on the unfused path in Experiment 17, and the turbo and champion stages ran in separate sessions.
- **Cross-series chat order is unresolved.** Qwen4’s primary `chat_prose-512` run hit 82.96 tok/s with tighter sampling (`top_p = 0.95, top_k = 20`) than Inkling’s 74.10 tok/s (`top_p = 1.0, top_k = 0`), alongside different prompts and first-token rules. On matched unrestricted settings, one guarded seed (`block-035.json`) averaged **79.37 tok/s** (stock 44.94). The five-seed GPU-guarded probe without ABBA timing controls (`raw_probe.json`) averaged **67.04 tok/s** (range 56.53–71.81, stock 41.90), despite identical seed-42 tokens at 67.12 tok/s. Between-session drift dwarfs the gap against Inkling.

![Figure 3. Per-workload decode throughput in Experiment 19 champion (35/35 ABBA completed; bars show five sampled *T*~1~ seeds per workload, non-chat primary mean n = 20). Math reaches 141.69 tok/s; short code nears the dashed 100 tok/s line.](figures/qwen4-fig1-progression.pdf){#fig-qwen4-fig1-progression alt="Experiment 19 champion · 35/35 ABBA (tok/s)" layout="portrait" width="full"}

### Four-tier quality contract and the unrestricted probe

[**Unmodified record.** Tier 3 stayed marked failed in the locked record because the five-pair unrestricted lower bound exceeded +0.05 nats.]{.aside}Our four-tier quality contract checked GPU parity first, float32 [clean-room oracle](https://shriramsunder.com/writing/glossary/#gloss-oracle) fidelity through 16K second (not 32K), paired NLL third, and visible math plus 36-item QA fourth. A confidence interval spanning zero is consistent with no change. **Non-inferiority** is stricter: the *worst* plausible end must stay inside a preset margin (+0.05 nats for NLL, or −2 [percentage points](https://shriramsunder.com/writing/glossary/#gloss-pp) alongside [McNemar’s test](https://shriramsunder.com/writing/glossary/#gloss-mcnemar) for QA).

In **Tier 2**, fixed-text scoring matched the reference closely. Across 5,632 positions, overall [perplexity](https://shriramsunder.com/writing/glossary/#gloss-perplexity) barely moved (**+0.002%**), while large-margin flips dropped slightly relative to stock width-6 (per-span shifts appear in Appendix B).

**Tier 3 failed in the locked record.** On the matched fixed-text baseline, champion greedy mismatch beat stock width-6 (**4.15%** vs **5.10%**). Separate self-output checks scored each unique champion greedy trace once (1,952 distinct positions). Aggregating those cached margins across both identical `B1`/`B2` runs (3,904 entries) yielded 1.54% mismatch. Primary sampled NLL passed safely, yet the five-pair unrestricted lower bound rose past our +0.05-nat limit (Table 7).

Checking Part III’s [F3 shortlist gate](https://shriramsunder.com/writing/glossary/#gloss-f1-f2-f3) also shows **Qwen4 misses exact greedy identity**. Champion greedy outputs diverged from stock on **all five workloads** (Table 6; paired runs matched identically within every block).

| Workload (`block-*.json`) | First diff (1-idx) | Overlap diffs | Stock / Champ len |
| :--- | ---: | ---: | ---: |
| `short_code-512` (`block-001`) | 27 | 134 / 160 | 178 / 160 |
| `long_code-4096` (`block-008`) | 115 | 142 / 256 | 256 / 256 |
| `long_code-16384` (`block-015`) | 18 | 239 / 256 | 256 / 256 |
| `math_reasoning-512` (`block-022`) | 187 | 799 / 1024 | 1024 / 1024 |
| `chat_prose-512` (`block-029`) | 79 | 176 / 256 | 256 / 256 |

: Table 6. Greedy output divergences across all five champion blocks (`20261220T114814Z-champion`). `short_code-512` also ended 18 tokens earlier on the champion. {#tbl-grd-div layout="full"}

In **Tier 4**, visible math ran under a separate greedy low-reasoning protocol (2,048-token cap) to verify visible answers alongside speed. Both arms answered **208** (145.98 vs 44.51 tok/s, 3.28× faster; 570 vs 487 tokens).

To test broader task accuracy, 36-item paired QA slipped by one item (29 → 28). McNemar’s test gave p = 1.0 two-sided (0.5 one-sided), missing the −2 pp non-inferiority bound ([−8.33 pp, 0.00 pp]). By category, knowledge scored 8/8 → 8/8, math 8/8 → 8/8, instruction 6/8 → 6/8, coding 7/8 → 6/8, and long context 0/4 → 0/4. Both arms scored 0/4 on long-context QA, so that category offers no evidence about long-context equivalence or degradation.

The lone discordant coding item, `mbppplus_462`, shows how small QA sets remain fragile. Stock listed subsets recursively starting with `'orange'` and passed the assertion, while the champion iterated bits in reverse starting with `'blue'` and failed.

| Tier | Check | Measured result | Status |
| :--- | :--- | :--- | :---: |
| Tier 1 | GPU parity & negative controls | 42/42 tests passed | [✓ Pass]{.verdict-pass} |
| Tier 2 | 5,632 positions vs oracle (512–16K) | Perplexity +0.002%, excess KL +0.00092, flip −0.00053 | [✓ Pass]{.verdict-pass} |
| Tier 3 (greedy) | Matched fixed-text + cached self | Fixed 4.15% vs 5.10%; self 1.54% (1,952 uniq.) | [✓ Pass]{.verdict-pass} |
| Tier 3 (primary) | Primary sampled NLL (n = 25) | −0.0267, [−0.0860, +0.0295] (upper bound +0.0295) | [✓ Pass]{.verdict-pass} |
| Tier 3 (all) | Locked gate incl. raw (n = 5) | n=5 [+0.0540, +0.6568]; n=25 +0.0754, [−0.0436, +0.1957] | [✗ Fail / Caveat]{.verdict-fail} |
| Tier 4 | Math + 36-item QA (McNemar) | 208=208; QA 29→28, missed −2 pp bound [−8.33 pp, 0.00 pp] | [Caveat]{.caveat} |

: Table 7. Experiment 19 four-tier contract (`quality.json`, `raw_probe.json`). Visible math speeds and per-category QA counts appear in the Tier 4 paragraph above. {#tbl-quality layout="full"}

In `quality.json`, the unrestricted `raw` check (`T=1, top_p=1, top_k=0`) averaged +0.3464 with 95% CI [+0.0540, +0.6568] (lower bound [+0.0540]{.loss}, above our +0.05-nat limit). Figure 4 plots the expanded five-seed probe (`n = 25`, `raw_probe.json`) against the dashed +0.05-nat threshold.

::: {.pagebreak}
:::

![Figure 4. Paired excess negative log-likelihood (95% confidence intervals) across 25 unrestricted pairs against the float32 oracle, with the dashed +0.05-nat limit. Only `math_reasoning-512` (highlighted) stays wholly below +0.05; three workloads and overall (neutral) cross the limit, and `long_code-4096` (crimson) shifts systematically positive.](figures/qwen4-fig4-raw-probe.pdf){#fig-qwen4-fig4-raw-probe alt="Raw verification probe · excess NLL (n=25, T=1, top_p=1)" layout="portrait" width="full"}

::: {.callout .caveat title="Unrestricted sampling diagnosis"}
Across all 25 pairs, excess NLL averaged +0.0754 (moving from 0.5867 to 0.6621). Its confidence interval ([−0.0436, +0.1957]) **contains zero** yet stretches past +0.05 nats, so non-inferiority fails. Four workload means stayed near zero, with three intervals crossing +0.05 nats. Only `math_reasoning-512` stayed wholly below. `long_code-4096` alone shifted up on every seed ([+0.4114]{.loss}, CI [+0.1878, +0.7044]). Saved tokens showed stock opened `bench_projections.py` 4/5 times while champion opened `block_yield.py` 5/5 times. On greedy `long_code-4096`, both arms named `block_yield.py` first before splitting at token 115 (`This` vs `If`), differing across 142 of 256 positions.
:::

::: {.pagebreak}
:::

## Transfer ledger and measurement discipline {#transfer desc="What transferred from Inkling, and what flipped."}

[**Hardware guard.** In Experiments 18–19, checks verified idle GPU ≤ 5%, within-arm drift ≤ 2.00%, and nominal starting thermals (allowing `fair` under load; 32/140 champion trials).]{.aside}Table 8 compares Series I’s 21 GB looped model (`Inkling-2-Mini`) against the 43.02 GB (40.07 GiB) hybrid MoE (`Qwen4-35B-A3B`), keeping each algorithm and verdict distinct. Do not subtract raw tok/s across columns without adjusting for the first-token denominator: Series I includes token 1, whereas Qwen4 excludes it.

| Technique | Inkling-2-Mini (21 GB, looped) | Qwen4-35B-A3B (43.02 GB, hybrid MoE) |
| :--- | :--- | :--- |
| Measurement protocol | Token 1 included; top_p 1.0, top_k 0 | Token 1 excluded; top_p 0.95, top_k 20 |
| DFlash 2 + tap screen | Native DFlash 2 (no tap screen) | Required tap screen (Tap A won) |
| Direct fused Metal kernels | Core win (Candidate C / Turbo v2–v3) | 1.295× isolated; 2.233× full stack vs stock |
| Draft shortlisting | Norm 65K → empirical 49K (F3 NOT MET; local use) | Merge/norm 65K list (+3.47% unfused Exp 17) |
| 8-bit drafter | Backbone rejected in Exp 02 (runtime flag later set) | [✗ Rejected]{.verdict-fail} (0.989×) |
| Pruning / width ctrl | Tree branch pruning (D-Cut, Part II) | [✗ Rejected]{.verdict-fail} moving-average ctrl (0.983×) |
| Long-context memory | 40 window + 8 global visits (opt-in KV8) | 45.33–45.79 GiB to 32K (T=1) |
| 4-tier + oracle contract | Flagged NVFP4 & `k_proj` KL shift | Flagged raw n=5 & `mbppplus_462` |

: Table 8. Transfer matrix comparing Series I (`Inkling-2-Mini`) against Experiments 16–19 (`Qwen4-35B-A3B`). {#tbl-transfer layout="full"}

Aggregate inputs, guard verdicts, and SHA-256 hashes for all 77 source files live in the [evidence index](https://shriramsunder.com/papers/qwen4-evidence.html) (`experiments/16-*` to `experiments/19-*`).

### Where the two-series investigation stands

Answering our opening question, we found that DFlash 2 drafting and direct fused Metal kernels transferred clearly to a 43.02 GB hybrid model. `FR-Spec` shortlisting added a small gain (+3.47%) on unfused Experiment 17 primary workloads only. Together they lifted primary decode from 42.61 to 98.34 tok/s (2.233× geo-mean). Observed decode on matched 256-token code blocks fell from 6.16 to 3.21 s, and memory stayed flat within roughly 2 GiB through 32K. Exact greedy identity and the unrestricted Tier 3 non-inferiority gate remain unmet.

This paper’s SHA-256 lock closes at Experiment 19. An unpublished local Experiment 20 follow-up (not included in this pinned repository snapshot) remains unresolved as of December 23 under four open freeze blockers. Core quality tiers failed, the timing set lost completed visible answers, the same-session speedup gate missed, and timing retries exceeded their three-attempt limit. Initial 32,768–65,536 empirical shortlists from Qwen4’s 248,320-token vocabulary missed [F1](https://shriramsunder.com/writing/glossary/#gloss-f1-f2-f3). A repeated 25-pair unrestricted probe again missed +0.05-nat non-inferiority (+0.0900 nats, 95% CI [−0.0313, +0.2200]). The completed 300-item paired QA run missed the −2 pp bound (−0.67 pp, 95% CI [−3.33, +2.00] pp). The completed 2,423-item run passed overall (+1.16 pp, 95% CI [+0.17, +2.10] pp; 1,865 vs 1,893 passes). Yet it missed −2 pp on items overlapping the earlier smoke and 300-item sets (n = 204; −0.98 pp, CI [−3.92, +1.96] pp), coding (−0.55 pp, CI [−2.03, +0.92] pp), and instruction (0.00 pp, CI [−2.22, +2.40] pp).

For engineers running large open-weight models on a laptop, both series leave one practical lesson. Fused Metal kernels and DFlash 2 block drafting deliver repeatable speedups across very different model families, while matched controls and strict quality gates remain essential to catch silent truncation and tail distribution drift before deployment.

::: {.pagebreak}
:::

## Appendix A: Technical Glossary {#glossary .unnumbered desc="Plain-English Qwen4 and evaluation terms."}

### Gated DeltaNet (GDN) {#gloss-gdn}

A linear-attention recurrence occupying 30 of Qwen4’s 40 layers. It compresses earlier text into a fixed-size state so memory stays nearly flat as prompts grow long.

### Sparse Attention (QSA) {#gloss-qsa}

Block-selected attention placed every fourth layer so the model can look up specific spans of distant text while keeping its key/value cache compact.

### Per-Layer Embeddings (PLE) {#gloss-ple}

An n-gram lookup table applied at layer 2 that must rewind cleanly whenever speculative decoding rejects a guessed token.

### Hyper-Connections (HC=4) {#gloss-hc}

Four parallel residual streams mixed and normalized around each block, fused into custom GPU kernels to save memory round trips.

### Tap A {#gloss-tapa}

Captures the primary attention hyper-connection outputs at 0-indexed target layers 20, 24, 28, 32, and 36 to feed Qwen4’s DFlash 2 drafter.

### Draft-vocabulary shortlist (FR-Spec) {#gloss-frspec}

A compact list of 65,536 tokens (26.4% of Qwen4’s 248,320 vocabulary) scored by the drafter while the target keeps the full vocabulary. Qwen4 adds tokenizer merge rank to descending codebook-norm rank (sorting tokens by embedding-vector magnitude) and reserves fixed anchors such as special tokens, punctuation, digits, and keywords like `def` and `return`.

### Clean-room oracle {#gloss-oracle}

An independent float32 reference scorer used to audit candidate token probabilities without sharing the optimized runtime path.

### Time to first token (TTFT) {#gloss-ttft}

Elapsed seconds from submitting a prompt until the first generated token arrives. Prompt processing dominates TTFT on long inputs.

### Geometric mean and bootstrap CI {#gloss-geomean}

The nth root of the product of n ratios, used so speedups and slowdowns combine symmetrically. A bootstrap confidence interval resamples paired blocks to estimate uncertainty.

### McNemar’s test and non-inferiority {#gloss-mcnemar}

McNemar’s test checks whether paired pass/fail flips are imbalanced. Non-inferiority checks whether the worst plausible drop stays inside a preset margin; failing non-inferiority can still be consistent with zero shift when sample size is small.

### Negative log-likelihood (NLL) {#gloss-nll}

How surprised a reference model is by a sequence of tokens, measured in nats. Lower is better; excess NLL subtracts the baseline’s score from the candidate’s.

### Looped transformer {#gloss-looped-transformer}

The model applies some layers more than once (for example, Inkling-2-Mini runs 6 outer layers once, 12 middle layers three times, and 6 final layers once, yielding 48 layer visits from 24 distinct layers). A count of layer visits includes these repeats.

### Metal {#gloss-metal}

Apple’s low-level GPU programming framework for Apple Silicon, used by MLX and our custom fused kernels.

### Mixture of experts (MoE) {#gloss-moe}

A router selects a few small networks, or experts, for each token. Tokens in the same batch can use different experts.

### Kernel fusion {#gloss-kernel-fusion}

Combining several separate GPU steps into one Metal program so intermediate results stay near the compute cores instead of bouncing through memory.

### Speculative decoding {#gloss-speculative-decoding}

A small model proposes several tokens. The target checks them together. A useful proposal lets the target return more text in one round.

### Block-diffusion drafter {#gloss-block-diffusion}

A helper model that predicts an entire block of candidate next tokens in a single parallel forward pass (then rescores top candidates), rather than generating one guessed token at a time.

### Bfloat16 (bf16) {#gloss-bf16}

Brain float 16: a 16-bit number format with wide range and coarse precision. Two nearly tied scores can round to the exact same value.

### D-Cut {#gloss-d-cut}

A rule that skips draft branches whose cumulative path probability (greedy) or pre-draw score estimate (parent cumulative proposal probability times the largest remaining candidate probability, sampled) falls below a cutoff. Both modes always exempt the root and first child. The sampled cutoff can grow with branch depth; skipping work can also drop a useful proposal.

### Decode speed (tok/s) {#gloss-tok-per-sec}

Divide output tokens by the seconds spent on generation, excluding prompt processing. Series I headline rates include the prompt-supplied first token; Series II (Qwen4) excludes it. At temperature zero, the model selects the highest score; at temperature one, it samples from the distribution.

### Unified memory and bandwidth wall {#gloss-unified-memory}

The CPU and GPU share one memory pool. When single-request decode speed is limited by how fast weights stream from memory rather than by GPU arithmetic, it hits the memory-bandwidth wall.

### Paired runs (A, B, B, A) {#gloss-counterbalanced-ab}

Run the baseline first and last. Run the alternative twice between them. This order reduces the effect of a steady change in speed during the test.

### A/A control {#gloss-aa-control}

Timing the exact same configuration against itself (A against A) in a counterbalanced block to measure baseline variation and session drift before judging a candidate change.

### Roofline {#gloss-roofline}

A performance model comparing measured layer or step times against a chip’s memory-bandwidth and compute ceilings to show which hardware limit dominates and how much overhead optimization can recover.

### Kullback–Leibler divergence (KL) {#gloss-kl-divergence}

A measure of the shift between two next-token probability distributions, reported in nats (computed using natural logarithms). Zero means identical distributions; a small average can hide a large shift at one position.

### Perplexity {#gloss-perplexity}

A measure of how difficult a text is for the model to predict. It rises as the model assigns lower probability to the observed tokens.

### Shortlist gates (F1, F2, F3) {#gloss-f1-f2-f3}

Part III’s three-stage shortlist check: F1 verifies token coverage, F2 checks top-16 candidate agreement with the full vocabulary, and F3 requires paired speed gains plus exact greedy output identity.

### Percentage points {#gloss-pp}

Subtract two percentages to find the change in percentage points. A relative percentage change also depends on the starting value.

### Reasoning channel {#gloss-reasoning-channel}

Internal `<think>` tokens emitted before a model writes its visible answer. A 256- or 1,024-token timing cap can end before any visible prose begins.

### Nucleus and top-k sampling {#gloss-top-p-top-k}

Limits random sampling to the likeliest tokens: `top_p` keeps the smallest group covering that share of probability mass (e.g., 0.95), and `top_k` caps the count (e.g., 20).

### Exponential moving average (EMA) {#gloss-ema}

A running average that weights recent observations more heavily than older ones. DynamicCut used an EMA of emitted tokens per round to adjust draft width.

### Gibibytes (GiB) vs gigabytes (GB) {#gloss-gib-gb}

One GiB equals 1,073,741,824 bytes (2^30), while one decimal GB equals 1,000,000,000 bytes (10^9). A 43.02 GB model checkpoint occupies 40.07 GiB in binary units.

::: {.pagebreak}
:::

## Appendix B: Evidence ledger {#appendix-b .unnumbered desc="Checkpoints, SHA-256 records, and breakdowns."}

Checkpoints evaluated throughout Experiments 16–19: target `orcarouter/Qwen4-35B-A3B-abliterated-MLX` (`63990e58ce78c2362c87aa97c7dceefa2e0858ce`; 43,021,733,328 tensor bytes / 43,022,008,715 file bytes, 43.02 GB decimal / 40.07 GiB binary), bf16 drafter `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`), and 8-bit drafter `exalandru/Qwen4-35B-A3B-Dflash2-MLX-8bit` (`02723d99256e6e393e225d6d7f530c02131eff80`). Note that `qwen4/publication.lock.json` hashes all 77 archived records (including `checkpoint_extract.json`, champion blocks, all four `run.progress.jsonl` retry logs, `20261220T112331Z-scaling`, `raw-06..10`, `raw-21..25`, `diagnose_chat_followup.py`, and Inkling’s `chat-followup/summary.json`) plus publication scripts; runtime code under `bench/tps-suite` evolved after December 20.

### Prompts, width sweep, and shortlist notes

- **Prompt lengths:** 445 (`short_code`), 4,029 (`long_code-4096`), 16,318 (`long_code-16384`), 235 (`math_reasoning`), and 179 (`chat_prose`).
- **Exp 17 width sweep:** Math mean verification time across full-width rounds grew from 28.96 ms (`m=2`) to 42.10 ms (`m=8`); mean draft time grew from 4.10 to 5.63 ms.
- **Exp 17 shortlist A/B:** Primary equal-weight mean gain +3.66% (73.69 → 76.39 tok/s; geometric mean +3.47%, minimum paired ratio 0.902×); token-weighted pooled gain +3.53% (81.37 → 84.24 tok/s). One retained `long_code-16384` row had 2.43% B-arm drift under the legacy arm-A check.
- **Exp 19 ablation workloads:** `short_code-512`, `long_code-4096`, and `chat_prose-512` (8-bit); `long_code-4096`, `long_code-16384`, and `chat_prose-512` (width control).
- **Tier 2 per-span oracle shifts:** Perplexity shifts: at 512, −0.113%; at 4K, +0.159%; at 16K, −0.564%. Excess KL: at 512, +0.00444; at 4K, +0.00058; at 16K, +0.00049.
- **Fixed-text flip rate:** Champion 0.46% versus stock width-6 0.51% across 5,632 oracle positions.
- **Inkling direct greedy reference:** 75.31–85.46 tok/s across four prompts (mean 80.77).

### Scaling runs and hygiene telemetry

- **32K hygiene spread:** Legacy slots spanned 45.35–46.22 GiB (A) and 0.33 GiB (B), moving peaks from 45.05 → 45.21 GiB (16K) and 46.22 → 46.02 GiB (32K). Greedy 128-token peaks hit 45.81 and 45.85 GiB.
- **Published scaling (`20261220T113610Z-scaling`):** Champion clocks across sampled and greedy modes spanned 1330–1376 MHz; verify rose 27.58 → 32.01 ms; stock grew 42.61 → 44.08 GiB; overhead sat at +2.86 GiB (512) and +1.70 GiB (32K).
- **Earlier scaling (`20261220T112331Z-scaling`):** Ran at 823–1277 MHz (`nominal` thermals) and spanned 45.01–45.96 GiB sampled. It stopped early at 512 (8 timed decode tokens, excluding token 1), 8K greedy (3), and 8K sampled (6 champion timed tokens vs 59 stock rounds, 0.35×). Identical legacy 32K slots differed by 1.76 GiB (46.45 vs 44.69 GiB; TTFT 31.1 vs 48.6 s). Full-length ratios were 1.52×, 1.69×, and 1.66× on 4K/16K/32K (published 4K: 1.68×); 32K hygiene logged 0.963× vs 1.010×.

### Retry counts, arm IDs, and locked flags

- **Retry logs:** Champion discarded 13 comparison + 1 control attempt (40 accepted). Ablations discarded 15 (18 accepted). Exp 18 confirm discarded 5 + 6 (max control drift 23.24%), and Exp 18 turbo discarded 14 + 1.
- **Arm IDs:** `stock-m1`, `bf16-m6`, `bf16-frspec-m6`, `turbo-bf16-m6`, and `turbo-bf16-frspec-m6`.
- **Locked quality flags:** In `quality.json`, `tier3.passed = false` and `all_tiers_passed = false`; in `raw_probe.json`, `raw_null_consistent = true` (`ci_low <= 0.05`) and `raw_non_inferior = false` (`ci_high > 0.05`).

| Exp | Run record | Guard / Retries | Role |
| :--- | :--- | :--- | :--- |
| 16 | `exp16_summary.json` | Audit ok, 34/34 T1 | Roofline `P0` + tap `P1` |
| 17 | `exp17_summary.json` | Tier 1 pass (no A/A) | Width `m=2..8` + `FR-Spec` |
| 18 | `20261214T034458Z-replay` | `direct_match=false` | Motivates direct confirmation |
| 18 | `20261219T094547Z-confirm` | 38/38 (11/51 rej.) | Stock `bf16-frspec-m6` |
| 18 | `20261219T103928Z-turbo` | 42/42 (15/55 rej.) | Isolated Turbo (no `FR-Spec`) |
| 19 | `20261220T110141Z-ablations` | Ok (15 rej., 18 acc.) | Rejects 8-bit & `DynamicCut` |
| 19 | `20261220T112331Z-scaling` | Guard ok (earlier run) | 823–1277 MHz, early stops |
| 19 | `20261220T113610Z-scaling` | Guard ok (published) | Hygiene + 512–32K scaling |
| 19 | `20261220T114814Z-champion` | 42/42 (14 rej.) | Stacked 35/35 ABBA |
| 19 | `20261220T123023Z-quality` | Ok, 42/42 | Unmodified 4-tier QA |
| 19 | `20261220T155451Z-raw_probe` | Guard ok (no ABBA) | 5-seed `raw` probe (n=25) |
| Ref | `checkpoint_extract.json` | SHA-256 locked | Byte counts & decoded tokens |

: Table B.1. Canonical run records locked by SHA-256 in `publication.lock.json`. {#tbl-b1 layout="full"}

- **Champion aggregate checks:** Workload-bootstrap 95% CI: [1.885, 2.816]. Token-weighted pooled throughput: 43.26 → 108.51 tok/s (2.51×) across the 20 non-chat primary blocks; 43.47 → 104.46 tok/s (2.40×) across all 25 primary blocks.

| Workload (Exp 19) | Blocks (n) | Geo-mean | 95% CI | Mean gain (tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| Math reasoning (512) | 5 | 3.199× | [3.153, 3.257] | +97.40 |
| Short code (512) | 5 | 2.188× | [2.054, 2.328] | +52.73 |
| Long code (4,096) | 5 | 1.921× | [1.849, 1.984] | +38.04 |
| Long code (16,384) | 5 | 1.851× | [1.785, 1.941] | +34.74 |
| Chat prose (512, separate) | 5 | 1.842× | [1.775, 1.912] | +37.97 |
| **Primary mean (n = 20)** | **20** | **2.233×** | **[2.038, 2.468]** | **+55.73** |

: Table B.2. Experiment 19 champion gains (`comparison.json`, primary sampled T=1, tok/s; per-workload Stock and Champion rates appear in Figure 3). {#tbl-b2 layout="full"}
