# Inkling-2-Mini Kernel & Drafter Test-Bench

> **Workspace note:** This harness lives in `TPSExperiments/bench/inkling-bench/`. All historical run artifacts previously stored under `baselines/` have been bifurcated into [../../experiments/](../../experiments/) (`01-baseline-gguf-vs-mlx/` through `07-unsloth-b12649-comparison/`). See the [master experiment ledger](../../README.md) for per-attempt commands and links.

Use this bench to measure Inkling 2 Mini decode speed on Apple Silicon. Compare output changes with the released checkpoint before you select a drafter or kernel.

## M3 Max results, 25 November 2026

Keep the released target, DFlash 2, the four-bit drafter backbone, and a maximum of seven draft tokens.
The live service uses a 2,048-token cache checkpoint interval. The cache test verified token reuse. It did not compare interval speeds.

| Workload | Fixed 7, greedy | Adaptive, greedy | Fixed 7, sampled | Adaptive, sampled |
| --- | ---: | ---: | ---: | ---: |
| Short code | 115.4 | 122.4 | 84.0 | 89.7 |
| Long code | 97.5 | 101.3 | 86.1 | 87.1 |
| Math | 97.9 | 96.9 | 99.6 | 97.9 |
| Chat | 63.4 | 65.1 | 66.0 | 68.2 |

These values are median decode tokens per second. The four fixed prompts use six greedy repeats and 16 sampled seeds.
The adaptive policy selects five or seven draft tokens from the four preceding rounds.
Its mean across the eight cell medians was 91.1 tokens/s. The control mean was 88.7.
The primary paired estimate was +1.6%. Its 95% interval was −1.7% to +6.4%.
The result was inconclusive. It missed the required 3% gain, and the interval included a slowdown.
The slowest adaptive trial ran at 54.7 tokens/s. Its lowest cell median was 65.1. Cap 7 had a lowest median of 63.4 and a slowest trial of 53.7.
Both configurations missed the 100 tokens/s floor. The adaptive cap reached 100 in two of eight cells. Cap 7 reached 100 in one.
Greedy chat shared the first 94 output tokens in all six pairs. The first difference was token 95.
The measured 3.4% chat gain applies to those specific continuations.
The first six sampled-math pairs had a median speed ratio of 0.916, below the required 0.98.
The sampled-only estimate was +3.9% across the four prompts. Its 95% interval was +0.2% to +9.3%.

The in-process adaptive policy passed 22 of 22 local tasks. The live HTTP control passed 21.
The two runs used the same task prompts and scoring rules. The control failed the nested repetition coding task.
Each control response recorded DFlash mode and cap 7. The [collection and grading record](baselines/council_capability_provenance.json) identifies both runs.
The score difference alone does not show that the adaptive policy improves the model. Both configurations passed the two public ARC fixtures.
Stock MLX chose a different greedy token at four of 768 positions for the adaptive cap and five for the control.
All gaps were below 0.25 nats. Across 12,288 sampled tokens per arm, the increase in mean negative log likelihood was 0.0144 nats per token.
The one-sided 95% upper bound was 0.0406. The protocol limit was 0.05. These results apply to the prompts and settings tested.

The eight-bit drafter gained 1.2% on four fresh pairs and lost 3.0% on sampled math.
The larger expert tile gave bit-identical results. At width eight, the candidate tile increased verification time by 16.7% on chat and 19.5% on short code.
The council rejected the larger tile.
The deployed DFlash 2 head beat the Intuit DSpark head on seven of eight cells in a separate counterbalanced comparison.
The Mac ran other desktop applications during the experiment. Control repeats and block checks measure part of that timing variation.
Swap use fell by 4.26 GiB in 21 steps during confirmation. One control repeat accounted for 3.82 GiB of that decrease. Used swap started at 94.9% of its allocated capacity.
Memory pressure stayed normal throughout the recorded trials.
The oracle input hash covers the decompressed bytes in [the archived scorer input](baselines/council_oracle_input.json.gz).

Read [the protocol](baselines/council_protocol.json), [the confirmation](baselines/council_confirmation.json), [the stock scores](baselines/council_quality_decision.json), and [the kernel timings](baselines/council_expert_tile.json).
The [schedules](baselines/council_schedules.json.gz), [worker logs](baselines/council_worker_logs.json.gz), and [run scripts](baselines/council_run_scripts.zip) support replay.

## Usage

Run using the `inkling-mlx` Python environment (offline-safe against cached weights):

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
export PYTHONPATH="/Users/shriramsunder/Projects/MLResearch/TPSExperiments/bench/inkling-bench"

# 1. Verify live server health, DFlash 2 speed, and 2,048-token prefix-cache hit
"$PY" -m inkling_bench server-check --out baselines/server_check.json

# 2. Profile every architectural component (M=1,4,7,8) vs M3 Max roofline
"$PY" -m inkling_bench profile --mode dflash --out baselines/profile_bf16.json

# 3. Run warm throughput benchmark across code / long-code / math / chat
"$PY" -m inkling_bench bench --mode dflash --trials 3 --out baselines/bench_dflash2.json

# 4. Run 4-tier quality gate (Tiers 1-3 in-process against unmodified stock mlx-vlm)
"$PY" -m inkling_bench verify --mode dflash --tiers 1,2,3 --out baselines/verify_dflash2_bf16.json

# 5. Run Tier 4 auto-graded capability suite (coding, math, JSON/tool-use, >4k long-context)
"$PY" -m inkling_bench eval-server --server http://127.0.0.1:18129 --out baselines/tier4_live.json
```

## Four local quality checks

1. **Tier 1 — Kernel Unit Parity & Causality** (`inkling_fused.selftest` + `tree_selftest`): checks every fused Metal kernel (`sconv`, `layer`, `attn`, `moe`, `res`, `ctrl`, `kv`, `mask`, `vattn`, `model`, `tree`) against stock `mlx-vlm` and tests whether future tokens affect earlier outputs.
2. **Tier 2 — Full-Vocab Logit Distribution Fidelity**: teacher-forces held-out code, math, systems prose, and tool transcripts at verify widths `M ∈ {1, 4, 7}` and measures $D_{\text{KL}}(P_{\text{ref}} \| P_{\text{cand}})$ at $T=1.0$, perplexity delta ($\Delta\text{PPL}$), logit RMSE, top-1/top-5 agreement, and reference margin at disagreements (identifying close decisions $\le 0.25$ nats from real numerical drift).
3. **Tier 3 — Speculative Losslessness Gate** (`token_force`, SpecPilot §3.3): generates real outputs with the candidate engine and scores every committed token using the **unmodified stock `mlx-vlm` forward**. Fails if mismatch rate exceeds the stock reference by $> 0.5\text{ pp}$ (95% CI) or if large-margin events ($> 0.50$ nats) exceed the Poisson 95% upper bound (rule of three).
4. **Tier 4 — Auto-Graded Downstream Capability Suite (22 tasks)**: executable Python unit tests (8), multi-step math (6), strict JSON/tool-use schemas (4), and $>2.5\text{k}$–$4.5\text{k}$ long-context multi-needle retrieval crossing `sliding_window = 1024` (4).

## Reproduce the council experiment

Use the same M3 Max and release revisions for a speed comparison. The manifest records the runtime versions, checkpoint revisions and production file hashes.
The protocol records the acceptance limits set before confirmation. Each throughput cell uses one prompt at one temperature.
Decode speed divides committed output tokens by decode seconds. The separate prefill measurement includes the cost of the prompt.

Run the native precision screen from this directory.

```sh
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
RUN=$(mktemp -d)
"$PY" -m inkling_bench experiment --precision native \
  --schedule baselines/council_screen_native_schedule.json \
  --out "$RUN/screen.jsonl" --cache-dir "$RUN/calibration"
```

Each JSONL record contains the request or its result. A result includes input and output token IDs, the draft cap per round, and decode seconds.
Use a separate process and cache directory for each drafter precision.
The head uses eight bits. Select `--precision 8bit` or `--precision bf16` to change the drafter backbone.
The target uses the released weights in all three cases.

Run these two independent reference checks separately from a timed run.

```sh
"$PY" -m inkling_bench.verify_widths "$RUN/logit-widths.json"
"$PY" -m inkling_bench.stock_oracle "$RUN/screen.jsonl" "$RUN/path-scores.json"
```

The first check compares complete target distributions at widths 1, 4, 6, 7 and 8.
The reference process imports stock MLX-VLM and uses the original checkpoint.
The second check scores every generated token on its actual prefix.
At temperature zero, inspect the reference probability gap at disagreements.
At temperature one, compare pooled negative log likelihood over the fixed seeds.

Replay the saved confirmation without loading the model.

```sh
"$PY" -m inkling_bench.compare baselines/council_confirmation_raw.json.gz \
  --candidate lagged --spec baselines/council_replay_spec.json --out "$RUN/speed.json"
"$PY" -m inkling_bench.compare_quality baselines/council_confirmation_oracle.json \
  --candidate lagged --spec baselines/council_replay_spec.json --out "$RUN/quality.json"
```

The [replay settings](baselines/council_replay_spec.json) contain the workload names, seeds, output limit, and control repeats.
They transcribe the protocol after measurement. The [original protocol](baselines/council_protocol.json) records the decision rules before confirmation.
The collection script in the archive repeats a contaminated block once. The replay checks the original block and its repeat when both are present.
The `numeric_speed_criteria` field covers timing conditions. Check the quality results and common output prefixes before you accept a change.
The full 22-task check compares each task ID. The two public ARC fixtures use exact grid equality.
Thinking Machines reports 84.5% on ARC-AGI-1. This bench uses two public ARC examples. It does not reproduce the full [publisher evaluation](https://thinkingmachines.ai/model-card/inkling-2-mini/).

Run the model-free tests with the project interpreter. The following commands install pytest in a temporary directory.

```sh
TEST_DEPS=$(mktemp -d)
uv pip install --python "$PY" --target "$TEST_DEPS" pytest==9.0.2
PYTHONPATH=".:$TEST_DEPS" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q tests
```

## Fixed-grid Metal verifier

**Keep the installed expert kernel as the default on this M3 Max.** The compact grid preserved the tested outputs. It missed the 3% verification-time target in two sessions.

At width eight, the installed schedule uses 64 route slots per output tile. The candidate uses 32. The router writes each active expert ID, start, and run length to GPU memory. Each slot can process additional runs in steps of 32. The projections use the released packed weights and the existing arithmetic for up to four routes. The final sum retains the original route order.

Each session used 12 paired measurements per prompt and width. All three arms used the same prompt prefix and proposed tokens. The runner rotated their execution order. The native reference used the new bridge with the original grid. This control shows how much time changed within the same adapter.

| Width-eight verification | Installed, ms | Native reference, ms | Compact grid, ms | Time saved against installed |
| --- | ---: | ---: | ---: | ---: |
| Chat, first session | 41.84 | 41.86 | 41.15 | 1.64% |
| Chat, repeat session | 42.48 | 41.99 | 41.55 | 2.18% |
| Short code, first session | 41.38 | 41.64 | 40.61 | 1.84% |
| Short code, repeat session | 41.86 | 41.62 | 40.82 | 2.47% |

The release criterion for this experiment required 3% less verification time on both prompts at width eight. Widths one and six permitted 2% more time at most. Both sessions passed the width-one and width-six checks. These figures measure the complete target verification call with GPU synchronization.

The layer tests compared route indices and weights, all three expert projections, and the combined output. They covered widths one through eight, NVFP4 and MXFP8, repeated experts, and disjoint expert selections. The full verifier compared logits and intermediate features bit for bit. The state tests checked rejection, partial and full acceptance, a separate tree branch, and restoration at 2,047, 2,048, and 2,049 tokens.

Across both sessions, all 24 generation pairs matched on token IDs, draft acceptance lengths, and stopping reason. Each output reached 192 tokens. The two sessions repeated the same three seeds.

| Decode throughput, median tokens/s across six measurements | Installed | Compact grid |
| --- | ---: | ---: |
| Chat, temperature 0 | 70.31 | 73.10 |
| Chat, temperature 1 | 68.88 | 69.46 |
| Short code, temperature 0 | 121.73 | 124.17 |
| Short code, temperature 1 | 102.86 | 104.96 |

The sampled results varied between sessions. For example, sampled chat went from 68.90 to 70.05 tokens/s in the first session. In the repeat, it went from 68.87 to 68.18. These measurements cover two prompts. The quality claim covers the observed token paths and verifier outputs.

The first session used the initial native build. The repeat used the workspace build after interface checks and shader source formatting. The files record each build hash. The repeat also records the runtime, source hashes, per-layer packing, and exact verification inputs. Both sessions passed all timing-block validity checks. All nine live file hashes matched before and after each session. [First session](baselines/fixed_grid_m3max.json) · [Repeat session](baselines/fixed_grid_m3max_confirm.json)

### Build and run

Use the pinned model environment on the M3 Max. The build requires CMake, a C++20 compiler, Rust, and uv. It installs the build dependency in the workspace. The compiled extension resides next to the Python package. Load the public API with `import inkling_metal`.

```sh
cd /Users/shriramsunder/Projects/MLResearch/TPSExperiments/bench/inkling-bench
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
"$PY" native/fixed_grid/build.py
HF_HUB_OFFLINE=1 PYTHONPATH=. "$PY" -m inkling_bench.fixed_grid --out baselines/fixed_grid_repeat.json
```

Use a fresh output path for each run. The runner uses the local model snapshots and a private calibration cache. It checks service counters, memory pressure, swap growth, and the recorded live file hashes. For each accepted pair, the raw file records separate prefill and decode times, generated token IDs, and accepted draft lengths.

Run the Python hardware tests with `INKLING_METAL_TEST=1` and the preceding pytest instructions. The following command runs the Rust ABI tests.

```sh
rustc --edition=2021 --test native/fixed_grid/planner.rs -o "$TMPDIR/inkling-grid-tests"
"$TMPDIR/inkling-grid-tests"
```

Use `plan.forward(x, router_logits, stream=stream)` for lazy execution. Call `plan.complete(output, stream=stream)` to receive typed completion errors. The bridge accepts the pinned model revision and the two fixed schedules. MLX controls the compiled activation operation. The plan exposes geometry for its router, projections, and combine operation. Each compiled plan and stream belongs to its process.

[Python API](inkling_metal/__init__.py) · [Rust planner](native/fixed_grid/planner.rs) · [MLX adapter](native/fixed_grid/bridge.cpp) · [Metal source generator](native/fixed_grid/shaders.py) · [Benchmark](inkling_bench/fixed_grid.py)

## Chat selector diagnostic

**The existing 16 candidates do not support a 100 TPS floor across these chat prompts at the measured round times.** A perfect selector could still give a substantial speed increase. Wider candidate coverage or shorter verification rounds are necessary for the hardest sampled paths.

| Held-out prompt | Greedy measured / optimistic TPS | Sampled measured / optimistic TPS | Longest sampled round compatible with 100 TPS, optimistic |
| --- | ---: | ---: | ---: |
| Neighbour conversation | 52.6 / 75.4 | 39.5 / 59.0 | 40.0 ms |
| Repair café planning | 43.1 / 70.3 | 45.2 / 63.8 | 44.7 ms |
| Cold glass explanation | 42.7 / 67.9 | 34.8 / 52.3 | 38.0 ms |
| Dinner invitation revision | 48.8 / 79.6 | 40.6 / 61.4 | 42.2 ms |

Sampled entries give the median across four fresh seeds. The optimistic replay knows all future output tokens and can end a round early. It keeps the observed cost per round. The roofline control repeated the same 192 greedy tokens and 61 rounds as the earlier run. Its rounds took 73.8 ms in this session. They took 44.6 and 45.6 ms in the earlier sessions. The cause of the timing difference is unknown.

As a sensitivity check, apply the earlier roofline sampled round costs of 46.9–47.7 ms to the same held-out paths. Their optimistic medians range from 79.7 to 95.2 TPS across those two costs. This estimate assumes the same round cost for every prompt. All 50 instrument-free timing measurements passed the service and memory checks. All 25 instrumented continuations matched their timed outputs and committed lengths.

On 1,115 sampled held-out round starts, the first 16 candidates carried 92.5% of target probability. The current selector and target distributions overlapped by 70.8%. At slot three, the candidate set carried 72.8% on 795 eligible prefixes. Those prefixes had enough remaining length and both preceding tokens within the candidate sets. On greedy paths, 156 of 234 observed early stops still had the required token in the relevant candidate set. At the other 78 stops, the required token was absent.

[Measurement record](baselines/selector_chat.json) · [Per-prefix records](baselines/selector_chat_traces.jsonl.gz) · [Collection](inkling_bench/selector_diagnostic.py) · [Independent replay of the arithmetic](inkling_bench/selector_results.py)

**Visible answers.** Only four of the 25 initial continuations reached the visible text marker within 192 tokens. Two held-out conversations therefore continued through EOS, with a maximum of 1,280 tokens and the same high reasoning setting. Their first 192 tokens matched the short runs. Two clean timed runs and one untimed replay used the same greedy path or sampled seed for each cell.

| Visible answer | Tokens in full measured rounds | Actual TPS | Ideal support replay TPS | Optimistic TPS with early stops |
| --- | ---: | ---: | ---: | ---: |
| Neighbour, greedy | 232 | 58.1 | 87.9 | 87.9 |
| Neighbour, sampled | 344 | 39.2 | 62.8 | 62.8 |
| Cold glass, greedy | 239 | 67.1 | 106.2 | 109.2 |
| Cold glass, sampled | 424 | 41.6 | 67.8 | 70.1 |

Visible-answer timing uses consecutive full verification rounds after the text marker and before EOS. The numerator includes only the new tokens in those rounds. The replay uses the measured mean cost for that section. These four paths show why a possible win on one greedy answer cannot establish a chat floor. [Visible-answer measurements](baselines/selector_visible.json) · [Trace](baselines/selector_visible_traces.jsonl.gz) · [Collection](inkling_bench/selector_visible.py)

The DFlash 2 backbone supplies 16 candidate tokens at each of seven draft positions. The selector scores transitions between these candidates. This diagnostic measures how much better selection could do with the same candidates, target, and eight-row verification budget.

Use the local M3 Max model environment. The collection command accepts two new output paths. The replay command checks the trace hash and the saved results.

```sh
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. "$PY" -m inkling_bench.selector_diagnostic \
    baselines/selector_chat_repeat.json baselines/selector_chat_repeat_traces.jsonl.gz
"$PY" -m inkling_bench.selector_results baselines/selector_chat.json baselines/selector_chat_traces.jsonl.gz
```

The runner uses four new chat prompts and the original roofline prompt. Each prompt has one greedy continuation and four sampled continuations. Two runs with identical settings measure decode time for each continuation. An untimed third run must reproduce the token IDs, stop reason, and committed lengths. The runner records the verifier distributions along the committed path, including the selected tree branch.

Each output token except the last can start another round. At actual round starts, the diagnostic reads the live candidate IDs and selector scores. Between these starts, it copies the active draft cache and appends the corresponding target features. The fork check compares IDs and scores with the live drafter at a real round start. This method retains the recorded target path. A new selector could change round boundaries, floating-point results, or the sampled continuation.

The **support replay** accepts successive recorded tokens while each appears in its slot's candidate set. It then commits one target token, subject to the output limit. The first output token comes from prefill. For sampled chat, this describes an ideal proposal proportional to the target probability within the candidate set. The **optimistic bound** also permits early stops and uses future tokens to minimize the number of rounds. Both estimates use the measured mean time per original round. Neither measures the speed of a trained selector.

Each compressed trace row contains the prompt IDs, output IDs, measured times, actual round starts, and accepted lengths including the replacement or bonus token. For each possible start, `slots` records the following four fields through the first missing token.

| Field | Meaning |
| --- | --- |
| Hit | One if the recorded next token is in the 16 candidates. |
| Target mass | Sum of target probabilities on those candidates at this prefix. |
| Overlap | Sum of the smaller target and proposal probabilities across the candidates. At temperature one, this gives the current conditional acceptance probability. |
| Rank | Selector rank of the recorded next token on its actual predecessor. A missing token has no rank. |

At temperature zero, the runtime uses a tree. The sampled probability metrics have their operational interpretation only at temperature one. Decode TPS includes all generated tokens, including reasoning, and excludes prefill. The 192-token budget and high reasoning setting match the earlier test.

## DFlash 2 with 16 or 32 candidates

**Keep 16 candidates as the default.** With the released weights, 32 candidates did not reach 100 decode TPS on any held-out chat prompt. All 58 timing pairs passed the service and memory checks. Each configuration ran twice per prompt and seed. The following values are real decode measurements on the M3 Max. Sampled values give the median across the four seeds.

| Held-out prompt | Greedy, 16 / 32 TPS | Sampled, 16 / 32 TPS | Optimistic sampled replay with 32, TPS |
| --- | ---: | ---: | ---: |
| Neighbour | 62.5 / 62.6 | 55.7 / 54.7 | 91.7 |
| Repair café | 61.3 / 72.3 | 61.0 / 62.8 | 96.6 |
| Cold glass | 58.8 / 60.4 | 48.9 / 47.1 | 94.4 |
| Dinner invitation | 70.6 / 70.5 | 54.0 / 58.0 | 94.8 |

The optimistic replay knows the future tokens of the K16 path. It can end a round early. The table applies the measured K32 cost per round for that prompt and seed to its minimum round count. Different continuations can have different costs. The roofline control reached 102.5 TPS in this sampled replay and 62.3 TPS in real K32 generation.

**Coverage and cost.** Across 4,775 possible starts on 25 continuations, every examined K16 candidate also occurred in K32. Four held-out sampled prompts supplied 1,071 original round starts with at least seven remaining positions. At the first position, target probability in the candidates rose from 92.7% to 95.8%. Overlap between the proposal and target distributions rose from 71.0% to 71.2%. Across positions two through five, K32 recovered 195 of the 728 recorded tokens that K16 missed. This count uses prefixes for which both widths contained the preceding tokens.

The isolated sampled selector step took 0.739 ms with 16 candidates and 0.756 ms with 32. The greedy selector and tree took 1.133 and 1.238 ms. These synchronized medians include host dispatch overhead. The small sampled time increase cannot explain the gap to 100 TPS.

**Visible answers.** On the sampled neighbour conversation, actual visible-answer speed rose from 48.8 to 53.5 TPS. On the sampled cold-glass explanation, it fell from 50.0 to 45.1 TPS. Greedy visible-answer speed changed from 71.9 to 72.5 TPS and from 78.1 to 68.6 TPS, respectively. Each longer conversation used one seed per temperature. Different candidate widths can produce different continuations.

**Stock quality check.** A separate stock process scored 11,136 token positions across both arms, including the control and visible-answer excerpts. On the four held-out sampled prompts, it scored 3,072 positions per arm. Mean negative log likelihood rose from 1.048 to 1.106 nats per token. The difference was +0.058. A diagnostic bootstrap over four paired seeds gave a one-sided 95% upper bound of +0.081. The existing non-inferiority limit is +0.05. This screen gives no clearance for a quality-preserving release. Four seeds and different sampled continuations limit the inference about quality.

Two of four held-out greedy paths matched between widths for all 192 tokens. The neighbour and repair café paths first differed at tokens 133 and 82. The repair café speed gain therefore applies to those continuations. Across the four K32 greedy paths, one of 768 positions differed from the stock choice by more than 0.25 nats. The maximum gap was 0.283 nats.

[Validated summary](baselines/selector_width_summary.json) · [Real inference timings](baselines/selector_width_timing.json) · [Shared-prefix replay](baselines/selector_width_replay.json) · [Visible-answer replay](baselines/selector_width_visible_replay.json) · [Stock scores](baselines/selector_width_oracle.json)

This experiment changes the number of token candidates at each of seven draft positions. Both arms use the same released selector weights, target weights, cap of seven, and installed verification kernel. At temperature zero, the greedy verification tree retains seven proposal nodes. At temperature one, the sampler uses the proposal probabilities for the chosen candidate width.

The timing run uses the existing four chat prompts and the roofline control. Each prompt has one greedy path and four sampled seeds. Within each prompt and seed, the second pass reverses the order of the two widths. Short runs permit 192 generated tokens. The two longer conversations permit 1,280 tokens or EOS. Visible-answer speed uses complete rounds between the answer marker and EOS or the output limit.

The comparison on identical prefixes uses the actual K16 continuations. Both widths receive the same draft hidden state, head logits, and target verifier rows. The replay checks the K16 results against the earlier trace. It also checks the experimental scorer against the installed K32 lattice on two states per trajectory. The microbenchmark times top-k selection, transition scores, and the greedy tree or sampled walk. Its inputs already contain the head logits. It excludes the backbone, vocabulary projection, target verification, and dense sampler scatter. End-to-end decode time includes these costs.

The [collector archive](baselines/selector_width_collectors.zip) contains the timing and replay sources as executed. The workspace runner subsequently received a line wrap and explicit warm-up callback bindings.

The following commands collect the evidence. Use new filenames when you repeat a collection. The summary command below uses the original filenames. The stock oracle loads the released target in a separate process.

```sh
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=.
"$PY" -m inkling_bench.selector_width baselines/selector_width_timing.json
"$PY" -m inkling_bench.selector_width_replay baselines/selector_width_replay.json \
  baselines/selector_width_traces.jsonl.gz baselines/selector_width_timing.json
"$PY" -m inkling_bench.selector_width_visible_replay baselines/selector_width_visible_replay.json \
  baselines/selector_width_visible_traces.jsonl.gz
"$PY" -m inkling_bench.selector_width_oracle baselines/selector_width_timing.json \
  baselines/selector_width_oracle_input.json.gz baselines/selector_width_oracle.json
"$PY" -m inkling_bench.selector_width_results baselines baselines/selector_width_summary.json
```

## Fused expert gate and up projections

Keep the installed expert kernel on this M3 Max. Three local Metal variants preserved the tested outputs. All three missed the verification speed requirement in each of three sessions.

The shared-input kernel calculates both projections from one input tile. The split-SIMD kernel assigns each projection to a separate SIMD group and exchanges rounded values through threadgroup memory. Both kernels apply the released soft-capped activation before they write the result. The joined-grid control launches both original projections in one dispatch and retains the separate activation. All three use the released weights, quantization scales, routing order, and projection rounding.

| Width-eight verification on AC power | Installed | Shared input | Split SIMD | Joined grid | Second installed control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat prose | 43.79 ms | 47.33 ms | 45.51 ms | 43.65 ms | 43.47 ms |
| Cold-glass explanation | 40.73 ms | 46.74 ms | 44.31 ms | 41.24 ms | 40.62 ms |
| Short code | 42.57 ms | 46.81 ms | 45.31 ms | 43.41 ms | 43.43 ms |

Each entry is the median of ten timing blocks. Each block uses the median of three synchronized verification calls per arm. The runner rotates arm order and restores the same prefix before each call. The speed rule requires at least 3% less time at width eight on all three inputs. Widths one and six permit at most 2% more time. The initial sessions used 12 and 15 blocks. Their times varied substantially. In the second session the two installed controls differed by 7.9% on short code at width eight.

The AC session also replayed the projection and activation inputs from 48 real layer visits. The installed path took 14.26 ms, shared input took 14.62 ms, split SIMD took 14.45 ms, and joined grid took 13.97 ms. This separate replay excludes the rest of verification. Metal System Trace timed out and produced no usable hardware counters. The timings do not identify the cause of the slowdown.

The verifier tests compare finite logits and intermediate features bit for bit at widths one, six, and eight. The state tests exercise partial acceptance, rollback, tree branches, and cache restoration at 2,047, 2,048, and 2,049 tokens. The generation checks compare all 192 token IDs, round lengths, and stop reasons with the installed kernel. Each session uses two chat prompts, greedy and sampled decoding, and one seed per setting. These checks cover the tested execution paths. They compare the candidate with the installed kernel on the same checkpoint.

All 36 candidate-to-control generation comparisons matched, including 12 comparisons in the AC session. On AC, the joined grid reached 81.22 tokens/s on sampled chat prose. The installed kernel reached 79.94 tokens/s on the same output. On the sampled cold-glass answer, the rates were 52.81 and 52.49 tokens/s. These are single-seed decode checks. No chat run reached 100 tokens/s.

[First session](baselines/fused_projections_m3max.json) · [Second session](baselines/fused_projections_m3max_confirm.json) · [AC session](baselines/fused_projections_m3max_ac.json) · [Metal kernel](inkling_bench/fused_projection.metal) · [Benchmark runner](inkling_bench/bench_projections.py)

To repeat the AC comparison, supply a new output path in the benchmark folder.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  "$HOME/.local/share/inkling-mlx/venv/bin/python" -m inkling_bench.bench_projections \
  baselines/fused_projection_repeat.json --pairs 10 --inner 3 --seed 94649
```
