# Qwen4-35B-A3B on Metal · Roadmap after Experiments 16–19

## Verified Starting State & Sequencing Rationale

Keep `turbo-bf16-frspec-m6` as the reference for Experiment 20. Test where the drafter loses tokens and measure the external GGUF baseline first.
Then port one selected configuration into the server and the Mac app. Release the four repositories only after the runtime and publication checks agree.

This document records local evidence from 21 December 2026. The three tracks are proposals. They do not authorize downloads, GPU work, service changes, publication or deployment.

### Measured results

The test machine was an Apple M3 Max with 128 GB of unified memory. The measured sustained Metal DRAM ceiling was 329.1 GB/s.
The target was `orcarouter/Qwen4-35B-A3B-abliterated-MLX`. All speeds below refer to one stream.

| Record | Verified result | Consequence |
|---|---|---|
| [16 · Checkpoint and taps](../experiments/16-qwen4-baseline-and-tap/runs/exp16_summary.json) | 9 shards, 2,191 keys, 34/34 tests. Tap A led with 4.92 accepted tokens per round against 1.35 for the wrong tap. | Keep Tap A as the control. |
| [17 · Chain](../experiments/17-qwen4-dflash2-chain/runs/exp17_summary.json) | Width 6 led the sweep at 75.14 tok/s. Separate comparisons gave 1.035× for FR-Spec and 0.995× for the 8-bit drafter. | Keep the bf16 drafter and shortlist. The sweep did not directly compare the final stack with stock. |
| [18 · Fusion](../experiments/18-qwen4-kernel-fusion/README.md) | Stock to speculative decode gave 1.704×. Isolated fusion gave 1.295× with FR-Spec off in both arms. GPU parity reached 42/42. | Keep the two effects separate. Use the direct comparison below for the combined result. |
| [19 · Champion](../experiments/19-qwen4-context-and-qa/runs/exp19_summary.json) | `stock-m1` → `turbo-bf16-frspec-m6` gave **42.61 → 98.34 tok/s**. The paired geometric mean was **2.233×**, 95% CI **[2.038, 2.468]**. | The two speeds are arithmetic means. The ratio uses 20 paired observations across four workloads. Chat is separate. |
| [19 · Context](../experiments/19-qwen4-context-and-qa/runs/20261220T113610Z-scaling/scaling.json) | Peak GPU use stayed within **45.31–45.85 GB** from 512 to 32,768 tokens. Sampled time to first token rose from 0.46 to 29.85 s. | Near-constant memory does not imply constant response time. Retain the 77-token prompt suffix and the 128-token scaling test. |
| [19 · Quality](../experiments/19-qwen4-context-and-qa/runs/20261220T123023Z-quality/quality.json) | 42/42 parity tests passed. Tier 2 perplexity changed by +0.002%. Primary Tier 3 ΔNLL was −0.0267 [−0.0860, +0.0295]. Tier 4 passed its smoke rule. | Visible math gave 208 in both arms. Stock passed 29/36 tasks and the champion passed 28/36. Only `mbppplus_462` changed pass status. |
| [19 · Unrestricted sampling](../experiments/19-qwen4-context-and-qa/runs/20261220T155451Z-raw_probe/raw_probe.json) | The original five-pair result left `all_tiers_passed=false`. At n=25, ΔNLL was +0.0754 [−0.0436, +0.1957]. | The interval includes zero and exceeds +0.05. Retain `raw_null_consistent=true` and `raw_non_inferior=false`. Do not claim an unrestricted pass. |

### Repository and publication state

| Local source | Observation | Open work |
|---|---|---|
| `TPSExperiments` · `main` at `9fbb05a` | [README](../README.md) still calls 16–19 active. The suite, archives, papers and explorer have uncommitted changes. | Separate the paths in Track 3. Experiments 16 and 17 lack a README. |
| [Series 2](paper/qwen4/qwen4-35b-a3b-on-metal.md) | The Two-Ink Riso manuscript covers 16–19. Direct SHA-256 checks matched 21 inputs, 4 reviewed files and 12 outputs in [its lock](paper/qwen4/publication.lock.json). | The directory is untracked. Repeat the publication tests before release. Series 1 source and output hashes differed during concurrent edits. |
| Layer A · [LiveProgress](../bench/tps-suite/tps_suite/core/live_progress.py) and [t3.json](../t3.json) | The writer updates run-local and shared files atomically. The rule watches `experiments/.live/current.html`. Both source files are untracked. | Verify the live display with an actual Experiment 20 command. |
| Layer B · `t3code-voice` | `0a36dd12ee` adds live file watchers. Local `voice-preview` at `a9f4a55f5f` already contains it. The feature worktree is clean. | Ancestry does not prove the installed client displays updates. Check this during Track 1. |
| `mlx-dspark` · `main` | Clean at `2d35faeb607a22adb4bedada5f07b9528a9287de`. This equals the research GPU guard pin. | No Qwen4 registry entry or serving path. Keep this checkout unchanged throughout Track 1. |
| `shriramsunder-site` · `main` at `960371a` | 13 modified paths and 4 untracked entries at inspection. The local Qwen4 PDF and evidence HTML match Series 2 byte for byte. | A sibling task owns the Series 1 Two-Ink Riso upgrade and site sync. Wait for its handoff. Local copies give no production evidence. |

## Track 1 — Experiment 20: Drafter Alignment & `llama.cpp` Cross-Runtime Baseline

**Question.** Can the target accept more useful draft tokens within the same time per round?
The champion reached 141.69 tok/s on math and 96.92 on short code. Chat reached 82.96, and long code reached 79.29 at 4K and 75.45 at 16K.
In the separate scaling run, long code emitted 2.49 and 2.70 tokens per round at those lengths. Median verification took 29.16 and 31.58 ms.
These results suggest an acceptance limit. They do not identify its cause. No comparable quiet-host Qwen4 GGUF result exists in the inspected series.

### 20a · Freeze the protocol and inputs

Use the proposed `experiments/20-qwen4-drafter-alignment-and-gguf/` directory. Put the protocol in `README.md` and the entry point in `scripts/run_exp20.py`.
Use a fresh `runs/<UTC>-<stage>/` for each attempt. Preserve failures, exclusions and retries. Do not alter an earlier run.

Model the driver on [run_exp19.py](../experiments/19-qwen4-context-and-qa/scripts/run_exp19.py).
Keep the host process free of MLX. Run the target, independent oracle and GGUF server in separate processes.
Record source hashes, environment versions, checkpoint revisions, prompts, sampling, budgets, candidate order, quality limits and stopping rules before measurement.
Extend `core/comparison.py::contract` to cover the new scripts, native sources, table and binary hashes. Its experiment glob currently covers 16–18.
Run directly from T3 for the first test. The guard's `QWEN_TMUX` expression recognizes only `tps-exp16` through `tps-exp19`.
If a persistent session is necessary, add a tested Experiment 20 case first. Preserve rejection of unrelated GPU jobs and the 04:05–04:30 blackout.

| Local Hugging Face cache | Revision or tree key | Disk evidence |
|---|---|---|
| `orcarouter/Qwen4-35B-A3B-abliterated-MLX` | `63990e58ce78c2362c87aa97c7dceefa2e0858ce` | The subdirectory `Qwen4-35B-A3B-abliterated-MLX-43GB` contains 9 weight shards totaling 43,022,008,715 bytes. |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` | One bf16 weight file. This is the control drafter. |
| `exalandru/Qwen4-35B-A3B-Dflash2-MLX-8bit` | `02723d99256e6e393e225d6d7f530c02131eff80` | One weight file. Experiment 19 rejected 8-bit at 0.989× and DynamicCut at 0.983×. Leave both off. |
| `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` | `ba0c5c9d155d34392e68273e50d182deee651f1d` | Only tree metadata and transport markers. Both `snapshots/` and `blobs/` are empty. Confirm the revision with the source before download. |

**GPU and progress controls.** Apply these controls to every timed stage, including rejected probes.

1. Use AC power and one GPU job. Check for active requests, other replicas, thermal pressure and swap growth.
2. Use `core/gpu_guard.py::run_guarded` with its lock and clean runtime pin. Stop if the worker is busy or unmanaged.
3. Record the original service state. Place the managed `local.inkling-mlx` bootout for `:18129` inside the guarded `try/finally`.
4. Restore the original state on success, failure, timeout or interrupt. Verify stable worker health and router readiness on `:18128` after restoration.
5. Require idle GPU utilization ≤5% (`IDLE_GPU_PCT`) and drift ≤2% (`MAX_DRIFT_PCT`). Require ≥95% telemetry coverage.
6. Use `bench/serving-bench/hw_telemetry` for each measurement window. Record clocks, power, memory, pressure, time and energy per emitted token where available.
7. Keep warmup, reloads and cooldowns outside timing. Retain all attempts. Stop after three invalid attempts per block. Require a clean `guard.json`.
8. Call `LiveProgress.start`, `update` and `finish`. Emit counts, phase, ETA and recent results. Mark failed stages explicitly.
9. Start `run_exp20.py` through T3. The JSON rule `"run_exp\\d+\\.py"` matches this filename.
10. Compare `progress.json` and `progress.html` with shared `current.json` and `current.html`. Observe auto-mount, two updates, completion and watcher cleanup.
11. Test failure display with a CPU-only fixture. Record client revision and visible evidence separately from file writes.

### 20b · Locate the first rejection

Replay fixed chat and long-code prefixes with Tap A, bf16, width 6 and the existing shortlist. Include short code and math as controls.
Use a separate diagnostic pass for instrumentation. Recheck timings without hooks.

- Record each first rejected position, proposed token, target rank and probability, draft probability, entropy and prefix length.
- Compare full-head and shortlist top-16 candidates at the same hidden state. Separate missing vocabulary entries, selector errors, sampling rejections and state errors.
- Replay every mismatch from a clean shared cache. Compare full prefill with prefix reuse. Check tap offsets, special tokens and reasoning boundaries first.
- Record proposed, accepted and emitted counts separately. Report emitted tokens per round (E/rd), draft time, verification time and distinct experts per layer.
- Estimate useful throughput as `1,000 × total emitted tokens / total round milliseconds`. Confirm gains with measured decode time and visible output.
- No matching base target appeared in the inspected cache. Add a base comparison only with compatible weights, tokenizer, quantization, template and available capacity.
- Otherwise label the base-versus-abliterated effect unknown. Do not attribute a GGUF difference to abliteration.

### 20c · Test cheaper changes before training

| Probe | Controlled change | Proposed stop rule |
|---|---|---|
| Empirical FR-Spec | Replace only the draft vocabulary selection. Compare 32,768, 49,152 and 65,536 empirical IDs against the current 65,536 and the full 248,320 head. | Reject any table that reduces held-out token coverage or exact top-16 agreement in chat, code, math or multilingual text versus the current table. |
| Native multi-token prediction (MTP) | Inspect tensor names, provenance, position rules and target compatibility before implementation. Compare verified proposals at a fixed row budget. | Mark unavailable if compatible weights or execution support are missing. Do not treat a configuration field as a benchmark. |
| Narrow tree | At widths 4 and 6, replace tail rows with one alternate branch. Keep total verification rows fixed, including the root. | Reject invalid branch isolation, biased sampling or slower measured throughput. Compare each path with serial verification before timing. |

[Experiment 15f](../experiments/15-upstream-and-drafter-audit/README.md) rejected 32,768 rows for code coverage. Its 49,152-row Inkling table gained 1.74% in paired tests.
Build a new Qwen4 table from licensed, deduplicated text. Exclude all validation, QA and timing items before counting.
Keep byte, special-token and code anchors from `frspec.py::Shortlist`. Record source licenses, tokenizer hash, counts, tie order, sorted IDs and checksum.
Test the draft projection and global ID mapping. Keep the target distribution over all 248,320 tokens. Never reuse Inkling token IDs.

The local target declares `text_config.mtp_num_hidden_layers=1`. Its index contains no key with `mtp`.
The research loader in `mlx_lm/models/qwen4_exp/checkpoint.py` skips `mtp.` and `model.mtp.`. This blocks the native probe on the current pair.

Experiment 16 measured **8.0 → 28.1 → 48.7** distinct experts per layer at widths 1, 6 and 16 on chat.
Routed MoE time rose from 3.34 to 11.95 to 25.50 ms. A proposed branch must pay for those extra reads.
Use independent GDN, QSA and PLE state per branch. A contiguous chain commit cannot select arbitrary tree nodes.

### 20d · Conditional DFlash 2 self-distillation

[Experiment 14](../experiments/14-dflash2-drafter-alignment/README.md) ended in a verified **NO-GO**.
Run 2 lost 7.47–22.33% acceptance across 12 partial comparison cells. Run 3 reduced unary KL by 7.5–8.2%.
None of 12 checkpoints beat the stock selection score of 2.3200. The best reached 2.3171.
Score sharpening added 0.520 active nodes for only 0.89% more committed tokens per round. Lower training loss alone could select a slower drafter.

Apply the following **proposed** limits before any training. Freeze the validation set, checkpoint count and compute cap first.

1. Require reproducible full-head proposal errors after the shortlist and state checks. Require ≥10% projected chat improvement at measured verification cost.
2. Obtain separate approval for one bounded pilot. Freeze target weights. Split teacher data by source before generation. Keep final evaluation prompts sealed.
3. Compare the unchanged drafter, a LoRA control and a joint selector adaptation. Verify step-zero identity and merged bf16 reload.
4. Score held-out emitted tokens per measured millisecond. Include active rows, expert reads, selector cost and verification time. Calibrate against Qwen4 stock.
5. Require ≥3% predicted throughput gain, no domain loss in top-16 agreement and no target change. Stop if no checkpoint qualifies.
6. Test one selected checkpoint online. Require ≥10% more direct visible chat tok/s and ≤1.5% regression on each anchor.
7. Require zero greedy mismatches against the frozen reference for this pilot. Apply the common quality and speed gates below.
8. Reject a failed pilot. Archive the negative result. Do not repeat the same objective on the same data.

### 20e · External GGUF baseline

Use [Experiment 10](../experiments/10-unified-single-stream-baseline/README.md) for the single-stream method. Use Experiment 19 prompts and budgets for direct comparison.
The local `~/.unsloth/llama.cpp/UNSLOTH_PREBUILT_INFO.json` names Metal release `b13029-mix-3d14997`. The directory `~/.unsloth/llama.cpp/build/bin/` contains `llama-server` and `llama-bench`.
Source includes `src/models/qwen4exp.cpp`. Binary compatibility remains untested.

**Proposed acquisition after approval.** Select AD-Q5_K_M for its 43,652,587,808 bytes. The MLX target uses mixed affine quantization with a 4-bit default and 6/8-bit exceptions.
AD-Q4_K_M is smaller at 38,576,714,016 bytes. Similar file size controls storage approximately. It cannot establish equivalent weights, quality or resident memory.

```sh
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --revision ba0c5c9d155d34392e68273e50d182deee651f1d
```

1. Check disk space, repository license and lineage. Verify the returned file size and LFS SHA-256 `670b00a7c5c21cba17dbc4c19433ef99078ee30d9a67d9a31389e79e512d5e63`.
2. Inspect GGUF architecture, tensor types, expert counts, vocabulary, tokenizer, template, stop IDs and context limits. Record binary hashes and actual version.
3. Start an isolated loopback server on a free port outside the router pool. Verify one slot, Metal offload, context capacity and no speculation.
4. Use `llama-bench` only for a load and throughput check. Measure the actual prompts through `llama-server`. Close the process after each session.
5. Extend the suite adapter for streamed tokens and server timings. `adapters/openai_http.py::OpenAIHTTP.generate` currently returns a chat response.
6. Verify identical rendered prompt bytes and compare token IDs. Use token input only after tokenizer equivalence. Report incompatible templates as separate results.
7. Compare GGUF with stock MLX and the selected MLX configuration separately. Label both as system comparisons. Keep kernel claims within MLX.

Use [primary_workloads.json](../bench/tps-suite/manifests/primary_workloads.json) and [comparison.py](../bench/tps-suite/tps_suite/core/comparison.py).
Run `short_code-512`, `long_code-4096`, `long_code-16384` and `math_reasoning-512` in the primary pool. Report `chat_prose-512` separately.
Allow 1,024 generated tokens for math and 256 elsewhere. Record actual output length and stop cause. Require a valid stop for shorter output.

- Use greedy T=0 and unrestricted T=1, top-p 1, top-k 0 with seed 42. Use T=1, top-p 0.95, top-k 20 for primary sampling.
- Use primary seeds 42, 137, 999, 2025 and 7777. Equal seeds label pairs across runtimes. Random draws can differ.
- Run 35 A/B/B/A blocks per comparison plus five A/A controls. Counterbalance the starting arm across sessions. Keep one active decoder.
- Separate warmed decode from fresh prefill and full request latency. Match prefix policy. Report reloads separately if both models cannot remain resident.
- Measure decode as `(emitted_tokens − 1) / decode_seconds`. Separate first token, first visible token, reasoning tokens, visible tokens, end-to-end time and peak memory.
- Preserve raw output and `<think>` boundaries. Grade only visible answers. Count open reasoning blocks and empty answers. Report visible characters/s if tokenization differs.
- Keep GGUF records separate from MLX round validation. Do not invent speculative rounds for an external server.

### 20f · Explain the quality gaps

[The item log](../experiments/19-qwen4-context-and-qa/runs/20261220T123023Z-quality/tier4_items.jsonl) shows equal scores of **0/4** on long context.
The driver disabled thinking, allowed 256 output tokens and saved only the first 500 visible characters per answer. Seven of eight outputs reached the cap.

| Item | Stock and champion evidence | Diagnostic replay |
|---|---|---|
| `lbv2_66f9625fbb02136c067c5456` | Both emitted 256 tokens. The grader extracted no choice. The key was B. | Inspect the complete tail for a missing or unrecognized answer. |
| `lbv2_66ed2c87821e116aacb1f149` | Stock emitted 256 with no choice. The champion emitted 249 and chose D. The key was A. | Check the table and choice order. A larger cap alone cannot explain the wrong choice. |
| `mrcr_2needle_166` and `mrcr_4needle_165` | Both arms supplied correct prefixes. Similarities were 0.7260 and 0.7888, below the 0.85 pass threshold. All four outputs reached 256. | Compare reference token counts and aligned endings. Separate incomplete copies from wrong retrieval. |

Repeat the original inputs first. Save full token IDs, rendered role boundaries, stop causes and grader traces locally.
Check prompt truncation and retained needles. Repeat with 512 and 1,024 output tokens, then test answer-only instructions separately.
Keep the original grader and historical scores. Classify each failure as budget, formatting, retrieval, reasoning or unresolved. Inspect reversed subset order in `mbppplus_462`.

**Full evaluation.** [The QA harness](../bench/qa-harness/README.md) supplies graders and manifests. Its named arms target Inkling.
Connect the Qwen4 worker as in Experiment 19. Do not run the default Inkling suite as evidence for Qwen4.

1. Reproduce the 36-item smoke run. Validate the 300-item standard manifest next. Keep these diagnostics separate from final selection.
2. Freeze the full profile with `python -m inkling_qa prepare --profile full` from `bench/qa-harness/` in the QA environment.
3. Reconcile counts before inference. Only smoke and standard manifests exist. The README says 1,923, but `datasets_loader.py::PROFILES["full"]` requests **2,423** items.
4. Verify actual item counts, hashes, licenses, duplicate IDs, split overlap and feasible prompt lengths. Report every shortfall. Separate previously inspected items.
5. Lock output limits per dataset before grading. Pair stock and the frozen selection on identical inputs. Use independent held-out items for confirmation.
6. Report visible pass rates, discordant pairs, category scores, exact McNemar tests and 10,000 paired bootstrap samples. Retain continuous MRCR scores.
7. Estimate power from paired discordance before the full run. Require a 95% lower bound ≥−2 percentage points for overall accuracy change.
8. Mark a wider inconclusive result unresolved. A large p-value alone cannot establish non-inferiority. Never count a skipped item as a pass.

**Optional explanation of unrestricted sampling.** At `long_code-4096`, all five ΔNLL values increased. The mean was +0.4114 [+0.1878, +0.7044].
Stock opened `bench_projections.py` in 4/5 samples. The champion opened `block_yield.py` in 5/5.
Replay matched openings, compare first-divergence probabilities and score both continuations with the oracle. Use fresh seeds for confirmation. Retain the unconditional result.

### 20g · Acceptance contract and resource estimate

Apply [the project contract](../AGENTS.md) and [the Qwen4 checks](../bench/tps-suite/tps_suite/core/quality.py) to every finalist.
Compare performance against Experiment 19 in the same session. Compare quality against unchanged stock MLX.

| Tier | Required evidence |
|---|---|
| 1 · Correctness | Pass all 42 existing GPU cases and each new negative control. Require zero-ULP parity for lossless kernels and exact rollback. Check distributions for changed precision. |
| 2 · Held-out probabilities | Use the 32 project excerpts and the 5,632-position Qwen4 oracle test. Require absolute pooled perplexity change ≤0.50%. Against calibrated `stock-6`, require excess KL and large-margin flip rate ≤0.005 each. Apply the span limits in `evaluate_tier2`. Recalibrate changed widths. |
| 3 · Sampling | Run the Monte Carlo bias check, the 12-rollout stock test and paired independent-oracle scoring. Require primary ΔNLL upper 95% bound ≤+0.05 and all calibrated greedy checks. Report unrestricted sampling separately. Require the same bound before enabling unrestricted acceleration. |
| 4 · Visible answers | Require the project 22/22 visible tasks, matching visible math, smoke regression checks and the full paired accuracy bound above. The historical 36-item smoke verdict alone cannot qualify a release. |

**KEEP** a change only after valid telemetry, all applicable quality checks and a fresh confirmation of the final combination.
Use the existing `comparison.py` rule of primary geometric mean ≥1.03×, paired and workload bootstrap lower bounds >1.00×, and each primary mean ratio ≥0.98.
Also require chat ratio ≥0.98 and no loss of completed visible answers on the timing set. Apply the stricter training limits to a trained drafter.
Use separate held-out confirmation after screening. Require verifier identity, repeatability and clean-cache replay within one bf16 ULP at any draft-only divergence.

**REJECT** a candidate on a measured failure. Retain the incumbent if no candidate qualifies. Do not multiply individual gains.
**HOLD** the handoff for invalid measurements, missing GGUF evidence or unresolved required quality checks. Retest the incumbent under the same release criteria.
Use a verified stock path for unsupported sampling settings. If no safe path exists, refuse that mode explicitly.

| Proposed work on one M3 Max | GPU reservation estimate | Wall time estimate |
|---|---:|---:|
| Preflight, download, CPU audit and table construction | 0 h | 1–4 h plus network time |
| Acceptance traces, shortlist, narrow tree and confirmation | 3–6 h | 4–9 h |
| Two GGUF comparisons and controls | 2–5 h | 3–7 h |
| Oracle, smoke, standard, full paired QA and diagnostics | 10–24 h | 12–30 h |
| Total without training | **15–35 h** | **20–50 h plus network time** |
| Optional pilot with separate approval | Up to 8 h | Up to 12 h |

These are planning estimates. At 2,423 items, two arms require 4,846 generations before retries.
At an assumed 7–17 seconds per generation, that alone takes about 9–23 hours. Recalculate from the standard run.
Split GPU reservations around the guard blackout and service needs. Stop at the approved cap. Preserve partial results without a promotion claim.

## Track 2 — Ship Qwen4 Turbo into `mlx-dspark` + `MLXMonitor.app`

**Entry condition.** Freeze one manifest with target, drafter, tap, shortlist hash, width, sampler, supported contexts, guard records and quality verdicts.
The default candidate is the Experiment 19 bf16 chain. Substitute only Track 1 KEEP results.
If a trained drafter wins, bind its exact revision, checksum and permitted distribution method in place of RadixArk.
If a tree wins, port its branch transactions and sampler separately. Retain the chain for parity and recovery. A missing MTP head requires no serving code.

### Runtime boundaries

The research environment contains MLX 0.32.5 and `mlx-lm 0.32.3.dev27+g7b35ab571`.
The installed Inkling environment contains MLX 0.32.5 and `mlx-lm 0.32.2`. The latter lacks `mlx_lm.models.qwen4_exp`.
The installer checks imports, so a successful generic import can conceal this gap.
Test a reproducible dependency set in isolation with both families before replacing any installed package.

The source paths below start at `bench/tps-suite/tps_suite/`. Runtime paths start at `mlx-dspark/src/mlx_dspark/` unless specified.
The runtime `qwen4/` package and native build directory are proposed additions.
Place the selected Python modules under `mlx_dspark/qwen4/` with their original filenames. Keep the dispatch points below in the existing modules. Preserve `qwen4/NOTICE`. Keep runtime imports independent of the research checkout.

| Research source | Runtime integration and acceptance condition |
|---|---|
| `qwen4/compat.py::load_target` | Extend `load.py::REGISTRY`, `_registry_entry`, `resolve_mode`, `local_dir`, `_route_target` and `load_target`. Resolve the nested 43GB directory for a repository ID or local path. Check top-level `qwen4_moe` and nested `qwen4_moe_text`. MLX-LM maps the former to `qwen4_exp`. Verify class, vocabulary and shard map before enabling Turbo. |
| `qwen4/compat.py::load_drafter`, `qwen4/dflash2.py`, `qwen4/kernels/drafter_fast.py` | Register the pinned RadixArk pair for auto mode. Route `load.py::load_dflash` and `server.py::Engine.load` through a Qwen4-specific loader. Preserve `DFlash2DraftModel`, `CandidateSelector` and `FastDFlash2Draft`. Bind target embeddings and head after strict weight loading. Disable implicit requantization. |
| `qwen4/dflash2.py`, `qwen4/taps.py` | Validate causal attention, block size 8, window 2,048, mask ID 248077, rank 256 and top-16 selection. Keep `config.py::DSparkConfig` separate from `dflash_model.py::DFlashConfig`. Test compatibility before sharing `DFlashGroupedConv` or selector code. |
| `taps.py::TapCapture` and `turbo_model.py::TurboTargetRunner.take_tap` under `qwen4/` | Tap A takes output 0 from `attn_hyper_connection` at block index `t+1` for `t=(19,23,27,31,35)`. Compare direct fused capture with the hook reference. Feed committed rows only to `extend_context`. |
| `qwen4/frspec.py::Shortlist` and `workers/qwen4_worker.py::_ensure_shortlist` | Package the approved table with tokenizer and selector hashes, or retain rank-plus-norm selection at 65,536. Validate bounds, uniqueness, ordering and projection. Keep `inkling_turbo.py` and its 49,152-row table independent. |
| `qwen4/turbo_model.py`, `qwen4/kernels/`, `qwen4/native/{bridge.cpp,build.py,CMakeLists.txt,shaders_qwen4.py}` | Port the selected kernels and `TurboTargetRunner`. Build `_qwen4_turbo` from proposed `mlx-dspark/native/qwen4_turbo/` alongside `native/turbo_moe/build.py`. Adapt `load_native` to the installed package and exact Python ABI. Verify `TurboMoEHCLayer`, `TurboHCLayer` and `TurboGDNLayer`. |
| `qwen4/spec_loop.py::generate`, `verify_round`, `qwen4/sampling.py` | Dispatch from `generate.py::dflash_generate` for validated Qwen4 pairs. Return `GenResult` and preserve `on_text`, `on_round`, `on_prefill` and cancellation. Replace the research telemetry import. Keep width 6 inclusive of the anchor, with up to five proposals. |
| `qwen4/spec_cache.py::ChainTransaction`, `fork_cache` and `qwen4/turbo_model.py` | Keep the reference transaction for tests. Use `commit`, `abort` and `take_tap` for the fused path. Connect `server.py::Engine._build_prefix_cache` to `prefix_cache.py::PrefixCache` checkpoint mode. |
| `workers/qwen4_worker.py::Qwen4Worker` | Use the worker as a behavioral reference. Connect `cli.py::cmd_models`, `cmd_generate` and `cmd_serve` to the same registry and capability checks. Keep batch size one until independent batch validation. |

Build with CMake, nanobind and the installed MLX headers. Verify the native import in a fresh process.
Never package a local `.so` from the benchmark. Expose a clear diagnostic if the extension or model module is absent.
Allow stock operation only after its checks pass. Never advertise Turbo on fallback.

### Transaction, prefix reuse and streaming

1. Configure both QSA caches with step 4,096 for prompts of at least 2,048 tokens. Keep the trailing 2,047 tap rows and absolute positions.
2. Before verification, save Gated DeltaNet (GDN) recurrent and convolution state, sparse attention (QSA) offsets and per-layer embedding (PLE) history.
3. Commit `1 + accepted` contiguous rows. Restore GDN at that boundary, trim both QSA caches and reconstruct PLE convolution and n-gram state.
4. Abort incomplete transactions on cancellation or error. Discard a suspect request cache. Never publish proposed tokens to a client or shared prefix.
5. Keep rollback O(1) in prior context length at fixed width and depth. Measure checkpoint storage and restore costs separately.
6. Use `PrefixCache.acquire`, `checkpoint` and `store` at verified token boundaries. Key reuse by model revision, tokenizer, template, drafter, tap and exact token prefix.
7. Restore the last compatible checkpoint and replay any suffix. Rebuild draft context from committed taps. Invalidate incompatible entries on model or template changes.
8. Stream through `server.py` and `anthropic_api.py`. Verify `/v1/chat/completions` and `/v1/messages` for reasoning boundaries, visible text, stops, usage and disconnects.

### Memory admission and operator controls

The measured GPU footprint is about 45.5 GB for Qwen4. The project estimates about 21 GB active for Inkling.
These figures do not include a measured production reserve. The arithmetic assumes independent replicas without weight sharing.

| Requested load | Approximate model total | Nominal remainder on 64 GB | Nominal remainder on 128 GB |
|---|---:|---:|---:|
| One Qwen4 | 45.5 GB | 18.5 GB | 82.5 GB |
| Qwen4 and Inkling | 66.5 GB | −2.5 GB | 61.5 GB |
| Two Qwen4 instances | 91 GB | −27 GB | 37 GB |

Use bytes for admission. Both `bench/serving-bench/hw_telemetry.swift` and the Swift monitor divide by 1,073,741,824.
The reported GPU “GB” values therefore represent GiB. The checkpoint file sizes above use decimal bytes.
The current `diagnostics.py::model_inventory` checks 80% of total RAM. The Swift fallback adds 4 GB to the estimate.
`MonitorStore.swift` requires 26 GiB free, counts 24 GiB slots and starts `Self.defaultModelRepo`. This can start the wrong model.

- **Proposed threshold.** Reserve 48 GiB per Qwen4 worker, 24 GiB per Inkling worker and 8 GiB once for the host. Validate against measured high-water marks.
- Require normal pressure, no swap growth and free bytes ≥ next reservation plus host reserve. Require total reservations plus reserve ≤ physical RAM.
- Thus a Qwen4 launch requires at least 56 GiB free. Mixed and double Qwen4 loads require 80 and 104 GiB total. Deny both on 64 GB.
- On 128 GB, permit a second worker only after live checks. Serialize admission and count pending launches. Disable spawning on stale or unknown readings.
- In `memory_guard.py::MemoryGuard`, preserve `on_round` and `shed` on the MLX thread. On warning, trim idle checkpoints and clear unused allocator memory.
- On critical pressure, block new requests and replicas. Release idle draft state safely. Preserve active transactions. Record freed bytes and recheck before resuming.

Use `apps/MLXMonitor/Sources/MLXMonitorCore/{Models.swift,WireModels.swift}` for model identity, fit and health data.
Update `MLXMonitor/{MonitorStore.swift,PopoverView.swift}` under the same source root. Use one rule for the switcher, slot count, menu and `+ Parallel`.
Pass the selected repository and supported context to `spawnParallelInstance`. Do not inherit the fixed 65,536-token setting from Inkling.
Validate the 32K prompt plus output budget before advertising a context limit. Report input and output limits separately.

Expose drafter, actual kernel, width, FR-Spec size, context, cache reuse, TTFT and decode tok/s.
Drive `SpecDraftPips` with accepted proposals. Display emitted tokens per round separately. Report memory pressure and fallback reasons.
Verify `/admin/models`, `/admin/load`, `/admin/unload` and the HUD Verify action.

Use `apps/MLXMonitor/router/mlx_router.py::PoolState._sync_pi_models_json_locked` after worker readiness.
Check `:18128/v1/models` against `~/.local/share/inkling-t3/agent/models.json` and the `inkling-local/<model-id>` entry in T3 Code and T3-Voice.
Verify model-specific routing and multi-turn affinity with two different models. Ensure unload removes stale routes.

### End-to-end verification matrix

Follow `mlx-dspark/AGENTS.md`. Add Qwen4 support to `scripts/quickstart.sh`, `scripts/install.sh` and `scripts/doctor.py`.
Keep Inkling checks in `evaluate_worker_health`. Add Qwen4 ABI, selected pair, width and table checks to the doctor.
Use an isolated candidate build for development. Keep the pinned nested checkout clean for guarded comparisons. Never override the guard to measure an edited tree.

| Test | Evidence required before release |
|---|---|
| Install and imports | Clean and cached offline installs resolve the nested checkpoint. Import every changed package and both extensions with the serving interpreter. Test missing weights, wrong ABI and wrong drafter. |
| Parity and quality | Run `bench/tps-suite/tests/qwen4_gpu/` against the installed port. Preserve 42/42, width 6/8 parity and all three rollback corruption controls. Repeat all four tiers and confirm the incumbent Inkling results. |
| Performance | Repeat matched primary and chat runs against the frozen Track 1 selection. Proposed tolerance is ≤2% loss per workload. Repeat 512–32K scaling, memory and first-visible latency. |
| HTTP and cache | Test streaming and non-streaming on both APIs directly and through the router. Compare cold and reused greedy output. Record positive reuse on turn two, saved prefill tokens and elapsed time. Test edited history, cancellation, EOS and model swaps. |
| Admission and HUD | Test synthetic 64/128 GB readings, warning, critical pressure and simultaneous spawn requests. Record physical results separately. Verify pips, fit, kernel, context, switch and unload on the Mac. |
| Build and health | Run the full Python suite and end-to-end tests. Run `swift test` and `swift build -c release` in `apps/MLXMonitor/`. Run `apps/MLXMonitor/build_app.sh`. Verify the running app. |
| Live proof | Run `./scripts/install.sh --model orcarouter/Qwen4-35B-A3B-abliterated-MLX --verify` after integration. Require healthy `:18129`, at least one ready router backend, matching model IDs and a visible streamed answer. Capture `mlx-dspark-doctor` TTFT and tok/s. Switch back to Inkling and repeat. |
| Maintenance | Test `tests/test_selective_sync.py`, `tests/test_doctor.py` and `apps/MLXMonitor/router/test_fan_control.py`. Verify the new paths in `.local-upgrade-policy.json` and preserve existing protected files and invariants. |

Compare failures with the same tests at the starting revision. Block release on any unexplained difference.
If the port fails, restore the previous package, model and app. Repeat the doctor and both API checks.

## Track 3 — Commit, Sync & Deploy (`TPSExperiments`, `mlx-dspark`, `shriramsunder-site`, `t3code-voice`)

Release only the verified revisions. Refresh each repository's status, branch, upstream divergence and ownership before staging.
Record the previous working runtime, website deployment and client version. Keep unrelated edits with their owners.
Use one repository per commit. Review staged paths, file sizes, licenses, private data and generated files before each commit.

### 3a · TPSExperiments research archive

Use these commit boundaries against the inspected `9fbb05a` tree. Adjust them for work that the sibling task already lands.

1. **Suite and Layer A.** Commit the reviewed `bench/tps-suite/` sources, native build sources, notices, manifests, packaging and tests.
   Include the modified `tests/qwen4_gpu/test_turbo_kernels.py`, `tps_suite/core/live_progress.py`, `tests/core/test_live_progress.py`, root `t3.json` and the `.gitignore` rule for `experiments/.live/`.
   Review `council-critique-1.html` separately. Exclude built extensions and transient output.
2. **QA harness.** Review untracked `bench/qa-harness/` separately. Reconcile the profile count. Commit code, tests, preparation instructions and redistributable evidence only.
   Preserve manifest hashes and regeneration steps for data that must stay local. Run model-free suite, adapter and grader tests.
3. **Experiments 16–19.** Add READMEs to `16-qwen4-baseline-and-tap/` and `17-qwen4-dflash2-chain/` under `experiments/`.
   Record inputs, rejected variants, commands, controls and canonical run IDs. The 17 driver and 18 driver, wrapper and README are already tracked.
   Review the 16 and 19 directories and the 17 and 18 runs. Keep the corrected scaling run distinct from the earlier suffix failure.
4. **Evidence selection.** The 19 runs occupy about 5.9G locally. Exclude `oracle-cache/*.npy`, `trace-scratch/trace.npy`, model weights and temporary logs from staging.
   Preserve the original local files. Verify that a clean checkout can reproduce all locked input hashes. Check absolute paths before public release.
5. **Experiment 20 and index.** Commit its protocol, driver, audit, selected summaries, quality evidence and KEEP/REJECT record. Include this roadmap.
   Update the root `README.md` ledger, Series 2 links, benchmark conditions, limitations and actual installation status.
6. **Papers.** Let the sibling owner finish Series 1 first. Keep its templates, generator, figures, PDFs and `docs/paper/publication.lock.json` together.
   Review `series_engine.py`, `sync_site.py`, `test_site_sync.py` and `docs/paper/qwen4/` as the shared publication and Series 2 change.
   Keep the 16–19 edition intact unless the owner approves an Experiment 20 addendum. Review each intentional lock change against its source.
7. **Explorer.** Review 15 tracked changes under `viz/turbo-3d/` plus untracked `src/data/phases.ts` and `src/ui/phaseShell.ts`.
   Split state, engine and scientific tests from scene, HUD, controls, styles and documentation where each commit builds.
   Run `npm test`, `npm run typecheck` and `npm run build` there. Inspect phase navigation, labels and scene behavior before landing.
8. **Final review.** Leave unrelated reviews, notes and HTML studies outside the release. Verify the archive from a fresh checkout before the approved push.

Run the publication checks from `docs/paper/` after the sibling handoff. Repeat them after any manuscript, evidence or lock change.

```sh
python3 publish.py verify
python3 -m unittest test_publication
(cd qwen4 && python3 publish.py verify && python3 -m unittest test_qwen4_publication)
python3 -m unittest test_site_sync
```

### 3b · mlx-dspark runtime release

1. Recheck the clean base and review the Track 2 diff. Commit the dependency, loader, native kernel and generation work with their tests.
2. Commit cache, pressure, serving, router, installer, doctor and monitor changes in independently testable groups. Include documentation and notices.
3. Add the new native and runtime paths to the relevant `.local-upgrade-policy.json` ownership and protection lists. Test `required_invariants` and `SUBSUMED` handling.
4. Confirm a clean runtime tree. Record the candidate SHA. Review a separate research guard pin change for this SHA before guarded release measurements.
5. Preserve the old pin in historical records. Repeat parity, quality, live streaming and switch-back checks on the exact committed build.
6. Run `mlx-dspark-upgrade --check` using `scripts/selective_upstream_sync.py`. Verify a clean status and no unexpected imports before normal `local.inkling-mlx.upgrade` operation.
7. Tag the tested revision after approval. Push the reviewed branch and tag separately from the parent archive. Confirm both remote SHAs.
8. On regression, reinstall the recorded prior release and model. Confirm worker, router, app and stream recovery. Keep the failed revision for analysis.

### 3c · shriramsunder-site publication

Wait for the Series 1 owner to identify the final source revision and any completed sync.
At inspection, edits covered writing checks, staging verification, evidence, layout, glossary, index, reading script, CSS and four Playwright files.
The Qwen4 article, asset directory, PDF and evidence HTML were untracked. Reconcile the diff before generation. Preserve independent layout work.

From `TPSExperiments/docs/paper/`, use the two-series synchronizer. Skip the write if the sibling already synchronized identical files.

```sh
site="$HOME/Projects/personal-website/shriramsunder-site"
python3 sync_site.py sync --site "$site"
python3 sync_site.py verify --site "$site"
python3 publish.py verify --site "$site"
```

1. Read the site's `HANDOFF.md` before a push or deployment. Review generated Astro files, figures, PDFs, evidence hashes and glossary links.
2. Run `pnpm verify` in the site root. Check `cv:check`, `check`, `test:writing`, `build`, `check:dist`, `check:contrast`, `check:bytes`, `test:all` and the final `check:dist`.
3. Require the Playwright unit, timing, page, slow and tools projects. Run `pnpm verify:staging` for local Worker and paper route checks.
4. Inspect both series on desktop, tablet and phone in light and dark themes. Check tables, margin notes, navigation, anchors, PDF links and evidence downloads.
5. Commit the reviewed site changes. Record the site SHA and both publication lock hashes. Keep the GitHub Pages workflow disabled.
6. Obtain approval for external release. Push the reviewed revision. Use `pnpm deploy:staging` for an approved preview and `pnpm deploy:prod` for Cloudflare production.
7. Record the deployment version. Verify public article routes, PDF hashes, evidence links and representative screenshots. Restore the prior deployment if any public check fails.

### 3d · t3code-voice integration and cleanup

The clean feature worktree `feat-live-html-progress-7974ce75d223e0ca` points to `feat/live-html-progress-artifact` at `0a36dd12ee`.
Local `voice-preview` contains that commit and was 2,637 commits ahead of its local `origin/voice-preview` reference.
The main checkout also had a change to `apps/desktop/src/preview/AnnotationStyles.generated.ts`. Keep this change separate.

1. Attach the Track 1 live evidence. Run the repository tests for `LiveArtifactReactor`, `LiveHtmlRenderWatcher` and the HTML frame in the release build.
2. Refresh remote references before release. Inspect unique commits, ancestry and the intended destination. Avoid a duplicate merge into `voice-preview`.
3. Review the unpublished history with the owner. Integrate only the approved scope into the release branch. Do not push thousands of unrelated commits implicitly.
4. Verify the installed client against the released server. Confirm progress updates, final status and teardown. Record both revisions.
5. Confirm the feature worktree is clean and contains no unique work. Settle its T3 task and remove only that worktree after owner agreement.
6. Push the approved integration when ready. Verify remote ancestry. Retain the prior client build for recovery.

## Cross-Track Dependencies, Handoff Gates & Open Decisions

**Track 1 → Track 2 → Track 3.** A negative experiment can settle the design. Missing evidence cannot settle it.

| Handoff | GO evidence | NO-GO action |
|---|---|---|
| Start → Track 1 | Owner approves the scope below. Freeze the protocol, machine availability, budgets and source revisions. | Keep the GPU and services unchanged. Limit work to approved preparation. |
| Track 1 → Track 2 | Deliver one frozen configuration, negative results, comparable GGUF records, valid guards, long-context diagnosis and four-tier evidence. Attach the Layer A/B observation. | Reject failed variants. Recheck the incumbent. Hold unresolved quality, baseline or restoration failures. |
| Track 2 → Track 3 | The isolated port passes the matrix. Deliver package provenance, cache and API traces, app verification, memory limits, doctor output and recovery evidence. | Retain the previous runtime. Correct the failing integration before release commits. |
| Track 3 → Public release | Verify committed runtime and archive revisions, both paper locks, site sync, live client evidence and owner approvals. | Hold the affected release. Preserve the last verified deployment and record the exact missing evidence. |
| Release → Close | Record remote SHAs, runtime tag, site deployment version, production checks, service health and worktree disposition. | Restore the affected component and repeat its end-to-end checks. |

### One decision before Track 1

**Select the initial scope.** Both options exclude training, base-model downloads, runtime installation, pushes and deployment.

- **Recommended · Complete the comparison.** Approve the AD-Q5_K_M download and scheduled guarded GPU windows for probes, comparisons and QA.
  Allow up to 35 GPU hours across sessions, including temporary worker handover and restoration. Stop earlier on a failed prerequisite.
- **Preparation only.** Approve CPU-only manifest, cache and grader checks. Defer the download, GPU measurements and service interruption. Track 1 remains open.

Request separate approval for the pilot only if the measured proposal errors justify it. Obtain release approval after the exact revisions and deployment targets are known.
