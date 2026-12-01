# Experiment 11. Inkling Turbo v2 and v3 on M3 Max

The November 29 benchmark recorded 113.05 tokens/s at temperature 0 and 105.60 tokens/s at temperature 1 for Turbo v3. Each rate is the mean for four workloads with a 256-token output limit.

| Run | Comparison | Temperature 0, tokens/s | Temperature 1, tokens/s |
| --- | --- | ---: | ---: |
| November 28 | Candidate C to Turbo v2 | 105.21 → 112.17 | 90.81 → 101.77 |
| November 29 | Turbo v2 to Turbo v3 | 107.84 → 113.05 | 101.38 → 105.60 |

Each row uses its own baseline. The November 29 file records zero maximum logit differences in two kernel checks. Generated tokens differed on two of the four greedy prompts.

## November 30 code replays

The two greedy replays reproduced both first-difference positions. Stock `mlx-vlm` selected the Turbo v2 token at both positions when it received the same preceding tokens.

| Prompt | Common output tokens | Next output position (from 1) | Turbo v2 and stock | Turbo v3 | Stock logit difference (v2 minus v3) |
| --- | ---: | ---: | --- | --- | ---: |
| Short code, LRU cache | 182 | 183 | `" mapping"` | `" key"` | 0.06625 |
| Long code, worker metrics | 126 | 127 | `" They"` | `" And"` | 0.14497 |

Each arm generated 256 tokens per prompt. All four outputs stayed in the model’s reasoning section. These replays give no verdict on the requested Python implementations.

Both arms also differed from the stock model before they differed from each other. The first such positions were 158 for short code and 19 for long code. The reference scored each next token on the recorded prefix.

The replay used the November 29 benchmark settings for each arm on the same local runtime. A separate process loaded the stock target at revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. It processed the prompt in blocks of 512 tokens and scored each generated token individually.

[Replay script](scripts/replay_code.py) · [Prompt and output token IDs, settings, and runtime revision](runs/20261130T1740Z-code-replay.json.gz) · [Stock scores](runs/20261130T1740Z-code-stock-scores.json) · [Stock scorer](../../bench/inkling-bench/inkling_bench/stock_oracle.py)

## November 30 Turbo v3 quality checks

Turbo v3 passed all four quality checks on the M3 Max. It also passed all 22 tasks when the graders received only the visible answers. These results support Turbo v3 as the baseline for the next throughput experiment.

| Check | Result | Evidence |
| --- | --- | --- |
| 1. Kernel output | All logits and captured features matched byte for byte at widths 1, 4, and 8, on a tree, and on two active-row masks. | [Kernel results](runs/20261130T1745Z-v3-quality/tier1.json) |
| 2. Token probabilities | Each width passed on 622 positions. The largest mean KL divergence was 0.002418 (limit 0.005). The largest absolute perplexity change was 0.262% (limit 0.5%). No token difference exceeded the 0.5-logit margin. | [Distribution results](runs/20261130T1745Z-v3-quality/tier2.json) |
| 3. Generated tokens | The stock scorer found 5 differences in 576 Turbo v3 greedy tokens and 4 in 576 stock tokens. All were near ties. Across 12 sampled pairs, the mean stock negative log likelihood increased by 0.0090 nats per token. Both checks passed. | [Greedy and sampled results](runs/20261130T1745Z-v3-quality/tier3.json) |
| 4. Task answers | Turbo v3 passed 8 coding, 6 math, 4 structured-output, and 4 long-context tasks. It matched Candidate C on every task. | [Task results](runs/20261130T1745Z-v3-quality/tier4.json) · [Visible-answer grades](runs/20261130T1745Z-v3-quality/tier4-visible.json) |

The kernel check used the same weights and precision on both paths. The distribution and generation checks used the released stock model in separate processes. The stock model generated one token per step for the sampled comparison. Experiment 06 used a draft-assisted chain as its sampling control.

The sampled check used four prompts and three seeds. The standard error of the paired difference was 0.0712 nats per token. The result meets the project threshold. This sample leaves uncertainty about small changes in output quality.

[Runtime settings and revisions](runs/20261130T1745Z-v3-quality/runtime.json) · [Turbo v3 output tokens](runs/20261130T1745Z-v3-quality/tier3-v3-tokens.json.gz) · [Stock output tokens and scores](runs/20261130T1745Z-v3-quality/tier3-stock-tokens-scores.json.gz) · [Task prompts and answers](runs/20261130T1745Z-v3-quality/tier4-generations.jsonl.gz)

To repeat the checks from the project root, use a fresh run directory.

```bash
experiment="experiments/11-m3max-turbo-v2-v3"
out="$experiment/runs/$(date -u +%Y%m%dT%H%M%SZ)-v3-quality"
mkdir "$out"
export HF_HUB_OFFLINE=1
py="$HOME/.local/share/inkling-mlx/venv/bin/python"
"$py" "$experiment/scripts/quality_capability.py" "$out"
"$py" "$experiment/scripts/quality_kernels.py" "$out"
"$py" "$experiment/scripts/quality_generation.py" "$out"
```

## November 30 chat throughput diagnosis

`chat_prose` fell below 100 tokens/s because it committed too few tokens per round, not because its rounds were slow. It had the fastest rounds of all four workloads at both temperatures and the lowest total active expert load (21.16 distinct expert-visits per layer vs 22.49–24.34 for the other workloads; width-matched routing diversity differed from `short_code` by −0.105 and from `long_code` by +0.013).

| Metric (`chat_prose`) | Temperature 0 (2 passes) | Temperature 1 (5 seeds) |
| --- | ---: | ---: |
| Pooled throughput, tokens/s | 94.98 | 86.84 |
| Committed tokens per round | 3.122 | 2.870 |
| Milliseconds per round | 32.87 | 33.05 |
| Tokens/round needed for 100 tokens/s at measured latency | 3.287 | 3.305 |
| Milliseconds/round needed for 100 tokens/s at measured acceptance | 31.22 | 28.70 |
| Counterfactual throughput at `short_code` / `math_reasoning` acceptance | 118.01 / 155.77 | 92.21 / 146.15 |

All 28 standard 256-token baseline runs spent their entire budget inside `<|content_thinking|>`. Extended 768-token runs across four chat prompts (`chat_prose`, `chat_tcp`, `chat_memo`, `chat_compare`) and direct `<|message_model|><|content_text|>` prefills separated three regimes:

| Chat phase (pooled across 4 chat prompts at T=0; `chat_prose` at T=1) | Tokens/round | ms/round | Tokens/s |
| --- | ---: | ---: | ---: |
| First-quartile prompt echo (`[1, 64)`, T=0) | 4.758 | 36.13 | 131.70 |
| Steady `<\|content_thinking\|>` (`[64, think_end)`, T=0) | 2.368 | 32.51 | 72.83 |
| Visible `<\|content_text\|>` after thinking (768-tok runs, T=0) | 2.986 | 35.54 | 84.02 |
| Direct `<\|content_text\|>` prefill (`chat_prose`, 256 tok, T=0 / T=1 5-seed) | 2.813 / 2.462 | 32.92 / 33.28 | 85.46 / 73.96 |

The causal acceptance funnel rules out FR-Spec (0/256 greedy misses on `chat_prose`; 0.53% target probability mass on sampled terminal slots) and shows that high target entropy (0.699 nats greedy) interacts with finite tree width (`W=8`), selector top-16 coverage, and D-Cut masking:

- **T=0 terminal slots (`chat_prose`, 75 non-full-depth stops):** 21 true sibling-width misses (in top-16, unplaced under active parent), 19 matching children masked by D-Cut, 16 outside drafter top-16 (9 of 16 recovered by top-32), 10 leaf-depth exhaustions (`mean_max_depth` 4.63), 9 D-Cut-terminated internal parents, and 0 FR-Spec shortlist misses.
- **T=1 pre-rejection terminal probability mass (`chat_prose`, 3 seeds `137, 999, 2025`, 257 candidate-eligible slots):** 55.6% unplaced inside top-16, 25.5% outside top-16 (17.3% outside top-32; 0.56% outside FR-Spec), 11.6% on active children rejected via $p < q$, and 7.3% on masked children (across all 272 terminal parents including 15 depth-7 leaves: 10.9% active, 6.9% masked, 0.53% outside FR-Spec). In production, 72.7% (56/77) of tested second siblings had zero residual probability (69.5% in fixed-prefix analytical replay), and third siblings had zero reach probability.
- **Per-round latency floor (~33 ms/rd):** Target `verify_tree` accounts for 30.05 ms/rd (isolated drafter 3.37 ms/rd; contiguous commit dispatch 0.34 ms vs 1.37 ms on the 13/82 noncontiguous side-branch commits). On a real 198-token chat prefix, D-Cut row masking saved 1.23 ms per pruned row (33.41 → 28.49 ms from 8 to 4 active rows, mainly in MegaMoE 19.89 → 15.19 ms), within 0.33 ms of hard width `W=4` (28.15 ms).

An initial sweep pass lacked per-shape warmups and used a single `+2.08σ` outlier seed (`42`) for the sampled funnel; a critic audit identified both confounds, and a warmed follow-up run resolved them:

- **Warmed greedy grid (`chat_prose`, T=0):** Round times scaled monotonically across `cap=3..7` (29.88–33.20 ms with D-Cut; 30.29–37.56 ms without). Widening inside `PACKED_MAX_ROWS=12` (`W=10..12`, `tau=0.06..0.14`) raised acceptance up to 3.821 tokens/round but increased latency faster (37.27–45.12 ms/rd, peaking at 92.42 tokens/s at `W=11, tau=0.14`); crossing to `W=13` added +3.10 ms/rd (41.56 → 44.66 ms/rd). The best single run (`W=8, tau=0.14`, 96.73 tokens/s) reverted to 93.25 tokens/s on confirmation and slowed code and math workloads.
- **Warmed sampled proposal calibration (`chat_prose`, T=1, 5 seeds + 19,584-tree fixed-prefix replay):** Default `(scale=0.85, max_branch=3)` remained best both end-to-end (87.48 pooled tokens/s; 84.23 excluding seed 42) and in fixed-prefix analytical expectation (2.8375 expected commits/round vs 2.7941 at `scale=1.00`, 2.7607 at `scale=1.15`, and 73.00 tokens/s with sampled tree off). Raising proposal temperature lowered second-sibling zero-residual rates slightly (69.5% → 65.9%) but reduced D-Cut active depth (3.57 → 2.94), causing a net acceptance loss.

No tested runtime setting lifted `chat_prose` reliably above 100 tokens/s. Crossing 100 tokens/s on open chat prose requires either higher drafter acceptance on prose or lower target verify latency below ~31.2 ms/rd (T=0) and ~28.7 ms/rd (T=1).

[Initial diagnostic script](scripts/diagnose_chat_throughput.py) · [Initial run archive](runs/20261130T184456Z-chat-diagnosis/summary.json) · [Follow-up script](scripts/diagnose_chat_followup.py) · [Follow-up run archive](runs/20261130T193653Z-chat-followup/summary.json) · [Diagnostic visual](runs/20261130T193653Z-chat-followup/chat_diagnosis.html)

## Research files

- Locked Turbo v3 baseline commit: `fcc1d889d124d5c1f5036bfa963dd7adf3308eae` in `mlx-dspark`
- [Optimization roadmap and results for all four investigations](runs/m3max_optimization_roadmap_graph.html)
- [D-Cut calibration measurements](runs/dcut_telemetry_0325.json)
- [Turbo v2 paired tests](runs/m3max_turbo2_paired.json)
- [Candidate C and Turbo v2 results](runs/m3max_turbo2_final.json)
- [Turbo v2 and v3 results](runs/m3max_turbo3_final.json)
- [Benchmark scripts](scripts/)
- [Runtime source](../../mlx-dspark/) and [thread index](../../docs/threads.md)

## Run the final comparison

From the TPSExperiments project root, use the Python environment that contains the Inkling runtime and model dependencies.

```bash
"$HOME/.local/share/inkling-mlx/venv/bin/python" experiments/11-m3max-turbo-v2-v3/scripts/bench_m3max_turbo3.py
```

The script writes a new timestamped JSON file in `runs/`. The archived runs used MLX 0.32.5.
