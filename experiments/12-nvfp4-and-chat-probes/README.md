# Experiment 12. NVFP4 (`L20–23`) & Chat Throughput Probes on M3 Max

Experiment 12 tested one memory-bandwidth optimization (`MLX_DSPARK_INKLING_MXFP8_TO_NVFP4=1`) and two targeted speculative/verification probes against the locked Turbo v3 (`MXFP8`) baseline (`mlx-dspark` `fcc1d889d124d5c1f5036bfa963dd7adf3308eae`, `TPSExperiments` `0f1480a2887120df228ba6f6ff16a2264d9397ef`, Target `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, Drafter `4f9088ea66c21f2b99ed657d1941c306b03e84d2`; `mlx 0.32.5`, `mlx-vlm 0.8.1`, `mlx-dspark 0.21.4`). Every hardware change is rejected as a default or marked NO-GO, locking Turbo v3 (`MXFP8`) as final for Apple M3 Max target execution.

| Sub-Experiment | Hypothesis / Scope | Headline Result | Verdict |
| --- | --- | --- | --- |
| **12A. `MXFP8 -> NVFP4` (`L20–23`)** | Convert last 4 expert layers (`44..47`) to NVFP4 for memory-bandwidth speedup | Saved **1.911 GB** active RAM, but regressed multi-prompt throughput (**−6.13%** T=0, **−3.29%** T=1, **−3.20%** direct T=0) & failed Tier 2 (`+0.532%`) & Tier 4 (`21/22`) | **REJECT** default promotion (keep opt-in low-RAM mode only) |
| **12B-1. Decoupled `T=1` Replay** | Decouple `T=1` proposal/sibling-2 sharpening or sibling priority from `dcut_scale=0.85` | Max acceptance gain **`+0.00072 tok/rd`** (`+0.05 tok/s` at `S=7`, `prop_scale_sib2=1.00`); regressed `−0.0042 tok/rd` on direct visible chat (`+0.10 tok/rd` bar) | **REJECT / NO-GO** |
| **12B-2A. `verify_tree` Floor Audit** | Close Exp 11's `~4.2 ms` gap with 100%-accounted in-graph decomposition | Reconciled full forwards within **`−0.11%` / `+1.17%` / `−0.57%`** (`34.25` / `29.68` / `29.14 ms`); `MegaMoE` is 55–62%, host dispatch already `0.12–0.21 ms` | **INFORMATIVE** — target floor locked |
| **12B-2B. Side-Branch Commit Audit** | Eliminate `TreeRound.commit` noncontiguous gathers & dirty-sink zero concatenates | +`1.022 ms` host, `+5.053 ms` fenced GPU completion, **`+0.237 ms` unfenced `next_verify`**; max frequency-weighted bound **`0.855 ms/rd`** (`< 1.5 ms/rd` bar) | **REJECT / NO-GO** |

---

## 1. Experiment 12A — `MXFP8 -> NVFP4` (Layers 20–23)

Four isolated subprocess workers executed a counterbalanced `A1 -> B1 -> B2 -> A2` schedule (`84` timed decode trials, `0/182` thermal warnings, `0/26` `<|content_thinking|>` tokens across all direct visible-chat runs, `<1%` inter-pass `A1/A2` and `B1/B2` drift). Converting layers `20..23` reduced active Metal memory by **1.911 GB** (`21.559 -> 19.648 GB`, `−8.86%`), peak Metal memory by **1.232 GB** (`21.669 -> 20.437 GB`, `−5.69%`), and RSS by **1,397.6 MB** (`9,619.3 -> 8,221.7 MB`, `−14.53%`), and accelerated verify by **0.81–1.32 ms/rd** (`−2.4%` to `−3.8%`), yet lost net throughput across every multi-prompt suite because L20–23 executes on visits `44..47` right before drafter tap `48` and `lm_head`:

| Suite | `v3_mxfp8` (tok/s · acc · ms/rd) | `v3_nvfp4` (tok/s · acc · ms/rd) | Δ tok/s | Δ accept/rd | Δ ms/rd |
| --- | ---: | ---: | ---: | ---: | ---: |
| `legacy_T0_all` (`n=8`, 4 prompts) | `108.94` · `3.894` · `35.74` | `102.26` · `3.531` · `34.53` | **−6.13%** | −0.363 | −1.21 |
| — `short_code` / `long_code` (`T=0`) | `109.10` / `102.07` | `108.54` / `101.11` | −0.51% / −0.94% | −0.058 / −0.228 | −0.35 / −1.89 |
| — `math_reasoning` / `chat_prose` (`T=0`) | `143.28` / `92.80` | `133.15` / `79.98` | −7.07% / −13.81% | −0.465 / −0.536 | −0.78 / −1.31 |
| `legacy_T1_all` (`n=20`, 4×5 seeds) | `98.67` · `3.488` · `35.35` | `95.42` · `3.247` · `34.02` | **−3.29%** | −0.241 | −1.32 |
| — `chat_prose` (`T=1`, 5 seeds) | `84.88` · `2.870` · `33.81` | `81.95` · `2.639` · `32.20` | −3.45% | −0.231 | −1.61 |
| `direct_T0_all` (`n=8`, 4 visible chat) | `79.12` · `2.709` · `34.24` | `76.59` · `2.560` · `33.42` | **−3.20%** | −0.149 | −0.81 |
| — `direct_T0_chat_prose` (`n=2`) | `83.74` · `2.813` · `33.59` | `78.85` · `2.695` · `34.18` | −5.84% | −0.118 | +0.58 |
| `direct_T1_chat_prose` (`n=5` seeds) | `73.00` · `2.462` · `33.72` | `77.95` · `2.565` · `32.91` | **+6.78%** | +0.104 | −0.81 |
| `768-tok` `chat_prose` `visible_answer` | `83.01` · `3.055` · `36.80` | `78.38` · `2.745` · `35.02` | −5.57% | −0.310 | −1.78 |

- **Trajectory divergence vs true degradation:** On `legacy_T0_chat_prose`, a token-9 argmax flip (`" answer"` `150893` -> `" craft"` `171961`) caused NVFP4 to skip prompt echoing over `[1, 86)` (`158.40 -> 93.86 tok/s` in `prompt_echo [1, 64)`, `14 -> 31` rounds, `+17.0` extra rounds; `[86, 256)` tied at `68.0` rounds / `2.500` accept). However, systematic L20–23 drafter mismatch (`−0.058` on bit-identical `short_code`, `−0.149` across echo-free `direct_T0_all`, `−0.241` across `legacy_T1_all`, and `−0.116` on length-matched `[511, 650)` first 139 visible tokens in `long`) consistently outweighed the verify speedup.
- **`direct_T1_chat_prose` (`+6.78%`) variance:** Critic inspection of per-seed traces showed `sampled_rng` desynchronization after early flips (`first_diff = 7, 17, 8, 20`) plus `seed=137` mean-reversion (`66.63 -> 76.97 tok/s`), giving paired `t_4 = +1.425` (`p = 0.227`, 95% CI `[−0.097, +0.302]` tok/rd). On `seed=2025` (longest shared prefix to token `48`), NVFP4 lost `−0.167` accept and `−8.84%` tok/s.
- **4-Tier Quality Gate (2/4 failed):**

| Tier | Outcome | Measured Evidence (`v3_nvfp4` vs Target / `v3_mxfp8`) |
| --- | --- | --- |
| **1. Kernel parity** | **PASS** | `0` differing bytes across 12 `logits` & `features` checks (`W=1, 4, 8, tree`, active masks `W8_act4, W12_act6`). |
| **2. Logit distribution (`622` pos)** | **FAIL** (`M=1`) | `M=1`: `KL=0.002449`, **`relPPL=+0.53217%`** (`> 0.50%` gate; Turbo v3 `+0.26160%`). `M=4`: `KL=0.003195`, `+0.27204%`. `M=8`: `KL=0.003137`, `+0.19864%`. `0` large-margin mismatches; NVFP4 added `+0.271–0.326 pp` uniformly across widths, unmasked at `M=1` where packed attention (`length < 3`) is off. |
| **3a/3b. Generation (`T=0 / T=1`)** | **PASS** (caveat) | `3a`: `8/576` (`1.389%` vs stock `0.694%`), `1` gray event (`0.2609`), `0` large events. `3b`: `ΔNLL = +0.07389` vs `+0.00899` (`8.2×` worse, `SE=0.0577`, `z=1.281 < 2.0`). |
| **4. Capability (22 tasks)** | **FAIL** | **`21/22`** on both full and visible-answer grading (coding `7/8`, math `6/6`, structured `4/4`, long `4/4`) vs **`22/22`** Turbo v3. `code_07_fix_bug_semver` diverged at token `115`, spent `+103` thinking tokens (`711 -> 814`), and truncated at `1024/1024` mid-statement (`ids = pre.` -> `SyntaxError`). |

Artifacts & scripts: [bench_nvfp4_paired.py](scripts/bench_nvfp4_paired.py) · [quality_nvfp4.py](scripts/quality_nvfp4.py) · [summary.json](runs/20261201T051059Z-exp12a-nvfp4/summary.json) · [paired_bench.json](runs/20261201T051059Z-exp12a-nvfp4/paired_bench.json) · [tier1.json](runs/20261201T051059Z-exp12a-nvfp4/tier1.json) · [tier2.json](runs/20261201T051059Z-exp12a-nvfp4/tier2.json) · [tier3.json](runs/20261201T051059Z-exp12a-nvfp4/tier3.json) · [tier4.json](runs/20261201T051059Z-exp12a-nvfp4/tier4.json) · [tier4-visible.json](runs/20261201T051059Z-exp12a-nvfp4/tier4-visible.json) · [runtime.json](runs/20261201T051059Z-exp12a-nvfp4/runtime.json).

---

## 2. Experiment 12B-1 — Decoupled `T=1` Proposal vs D-Cut Replay

A NumPy/lookup-table simulator of `_METAL_TREE_T1_SRC` matched live Metal bit-for-bit (`max_abs_child_q = 0.0`, `max_abs_E_sim_vs_kernel = 0.0`) across `2,176` draws (`272` legacy `chat_prose` `T=1` rounds × `8` keyed draws across seeds `137, 999, 2025`), reproducing Exp 11's `S=7` `E_committed = 2.837454` (`S=5` control: `2.778696`). Every decoupled sweep held exact zero-bias rejection sampling (`child_q == draw law`) with fixed `dcut_scale = 0.85`:

| Regime (`S=7` unless noted; `branch=2` vs `3` identical at `S=7`) | `E[committed]` | `Δ tok/rd` | Active rows | `sib2` reach / zero-res / cond-acc | Pred tok/s (`Δ`) | Decision |
| --- | ---: | ---: | ---: | :---: | ---: | --- |
| Default legacy (`prop=0.85`, `sib_bonus=1.35`) | `2.83745` | `0.00000` | `5.172` | `0.286` / `0.695` / `0.246` | `84.75` (`0.00`) | Baseline |
| Decoupled `prop_scale = 1.00 / 1.15 / 1.30` | `2.821` / `2.798` / `2.772` | `−0.016`..`−0.065` | `5.05`..`4.84` | `0.35..0.44` / `0.68..0.65` / `0.27..0.31` | `84.77`..`84.24` | NO-GO |
| Sibling-2 unsharpened `prop_scale_sib2 = 1.00` (best legacy) | **`2.83817`** | **`+0.00072`** | `5.168` | `0.286` / `0.703` / `0.251` | `84.80` (`+0.05`) | NO-GO |
| Sibling-2 `prop_scale_sib2 = 1.15 / 1.30 / 1.50` | `2.836` / `2.831` / `2.826` | `−0.002`..`−0.011` | `5.16` | `0.286` / `0.71..0.75` / `0.24..0.21` | `84.75`..`84.50` | NO-GO |
| Reduced `sib_bonus = 1.00 / 0.85 / 0.50` | `2.817` / `2.809` / `2.766` | `−0.021`..**`−0.072`** | `4.99`..`4.55` | `0.006` @ `0.50` (chain collapse) | `86.27` (`+1.52`) | Refuted live |
| `S=5` best (`prop_scale_sib2 = 1.00`) | `2.78074` | `+0.00205` (vs `S=5`) | `5.640` | `0.407` / `0.667` / `0.278` | `81.37` (`−3.38` vs `S=7`) | NO-GO |
| Direct visible chat `S=7` (`2,568` draws, `0` think toks) default | `2.48773` | `0.00000` | `5.126` | `0.283` / `0.688` / `0.262` | `68.22` (`0.00`) | Baseline |
| Direct visible chat `prop_scale_sib2 = 1.00 / 1.15` | `2.48354` / `2.48168` | `−0.00419` / `−0.00606` | `5.121` / `5.117` | `0.283` / `0.70..0.72` / `0.25..0.24` | `68.13` / `68.10` | NO-GO |

Critic cross-check confirmed `sib_bonus = 0.50` (`+1.52 tok/s` fixed-prefix forecast at `−0.072 tok/rd`) collapses `sib2_reach` to `0.006` (`max_branch=1` chain), which already lost **`−3.91` to `−6.76 tok/s`** in Experiment 11's live `T=1` `branch=1` benchmark (`272 -> 296` rounds) once trajectory divergence eliminated sibling-2 recovery.

---

## 3. Experiment 12B-2 — 100%-Accounted `verify_tree` Floor & Side-Branch Commit Audit

### 3a. Complete In-Graph `verify_tree` Floor (198-tok `chat_prose` Prefix, ms)

Cumulative frozen-tensor cut sites across all `395` semantic boundaries (`48` layer visits; bit-exact `(logits, fused)` vs native at every cut prefix, `SCHEDULE_EVERY=4` overlapping `3.73–3.87 ms` deferred Python graph build) reconciled independent `11`-sample warmed ladder medians within **−0.11% to +1.17%**, accounting completely for Exp 11's `~4.2 ms` missing gap:

| Stage (48 layer visits unless noted) | `W=8, act=8` | `W=8, act=4` | `W=4, act=4` (note) | Exp 11 Gap Role |
| --- | ---: | ---: | ---: | --- |
| `embedding_setup` (1) | `0.344` | `0.272` | `0.267` | Omitted in Exp 11 replay |
| `dense_projections` (96) | `4.406` | `4.523` | `4.428` | Matched Exp 11 (`4.54–4.79 ms`) |
| `short_conv` (104: 40 kv, 16 dyn, 48 attn) | `1.331` | `1.207` | `1.947` (`1.241` clean) | Omitted in Exp 11 (`104` non-MoE convs) |
| `attention_core` (48: KV update, mask, SDPA/packed) | `2.340` | `2.344` | `0.850` (`1.556` clean) | Omitted in Exp 11 `dense()` |
| `mega_moe` (48: fp32 router + expert MLP + sconv) | `21.242` | `16.040` | `16.839` (`n=5`: `24.91` vs `25.00`) | Weight-BW bound (**54.7%–62.0%**) |
| `controllers_residuals` (97: message bank, norms) | `2.787` | `2.920` | `3.186` | `pass_messages` + `fused_norm_cast` (`+0.64–0.94 ms`) |
| `norm_head` (1: final norm + full vocab `lm_head`) | `1.665` | `1.813` | `1.672` | Matched Exp 11 (`1.664 ms`) |
| `dispatch_build_sync` (net after schedule overlap) | `0.174` | `0.212` | `0.119` | `SCHEDULE_EVERY=4` overlaps `>95%` |
| **Component Sum vs Ladder `verify_tree` (Residual)** | **`34.289` vs `34.252` (`−0.11%`)** | **`29.330` vs `29.676` (`+1.17%`)** | **`29.307` vs `29.141` (`−0.57%`)** | **100% reconciled (`<1.2%`)** |

*Note on `4/4` `short_conv` / `attention_core`: one `17.805 ms` host stall at `cumulative_stage_eval_samples_ms["3"][13]` shifted `+0.706 ms` from `attention_core` into `short_conv` in the arithmetic mean; excluding that sample yields `1.241 ms` (`short_conv`) and `1.556 ms` (`attention_core`, `−0.788 ms` vs `8/4`). Comparing `[8/4]` (`29.68 ms` ladder) to `[4/4]` (`29.14 ms` ladder) proves hard compacting all non-MoE layers saves at most `~0.3–0.5 ms/rd` because dense weights stream from DRAM once per round either way.*

### 3b. Noncontiguous Side-Branch `TreeRound.commit` Micro-Audit

Comparing noncontiguous `side4` (`[0, 1, 4, 5]`) vs `contiguous3` (`[0, 1, 2]`) on the `198`-token prefix:
- **Host dispatch:** `+1.022 ms` (`0.277 -> 1.299 ms`: `conv +0.275`, `kv +0.582`, `dirty_sink_zero +0.160`, residual `+0.004`).
- **Isolated fenced GPU completion:** `+5.053 ms` (`1.024 -> 6.077 ms`: `conv +1.757`, `kv +2.468`, `dirty_sink_zero +0.784`, residual `+0.045`; `+5.070 ms` vs `contiguous4`).
- **Unfenced `next_verify` (real pipeline):** **`+0.237 ms`** (`34.029 -> 34.266 ms`; lazy gathers piggyback on round $r+1$'s `SCHEDULE_EVERY=4` graph flushes, avoiding the 288-leaf barrier; live decoding still incurs `~1.0–1.4 ms` idle-GPU host latency before drafter wakeup alongside `±1.5 ms` next-round active-width confounding).
- **Frequency-weighted upper bounds (`freq × 5.053 ms`, all `< 1.5 ms/rd` GO bar):** `long_code` `T=0` `11/65` (`16.92%`, **`0.855 ms/rd`** max), `chat_prose` legacy `T=0` `13/82` (`15.85%`, **`0.801 ms/rd`**), `short_code` `T=0` `7/66` (`10.61%`, `0.536 ms/rd`), `chat_prose` direct `T=0` `7/91` (`0.389 ms/rd`), `chat_prose` direct `T=1` `24/321` (`0.378 ms/rd`), all `legacy` `T=1` (`0.222–0.344 ms/rd`).

---

## 4. Conclusion & Reproduction

Lock Turbo v3 (`MXFP8`, `fcc1d88`) with default D-Cut and GPU sampled trees (`KEEP`). No `≥ 1.5 ms/rd` lossless kernel or cache-commit optimization surface remains in M3 Max `verify_tree`; closing the remaining open-chat gap past 100 tok/s requires higher draft acceptance (`E[committed]`) from stronger drafter alignment rather than verifier or heuristic changes.

Artifacts & visual: [probe_t1_and_verify_floor.py](scripts/probe_t1_and_verify_floor.py) · [summary.json](runs/20261201T075404Z-exp12b-probes/summary.json) · [decoupled_t1_replay.json](runs/20261201T075404Z-exp12b-probes/decoupled_t1_replay.json) · [verify_floor_and_commit.json](runs/20261201T075404Z-exp12b-probes/verify_floor_and_commit.json) · [runtime.json](runs/20261201T075404Z-exp12b-probes/runtime.json) · [exp12_summary.html](runs/exp12_summary.html).

```bash
py="$HOME/.local/share/inkling-mlx/venv/bin/python"
export HF_HUB_OFFLINE=1
"$py" -B experiments/12-nvfp4-and-chat-probes/scripts/bench_nvfp4_paired.py
"$py" -B experiments/12-nvfp4-and-chat-probes/scripts/quality_nvfp4.py
"$py" -B experiments/12-nvfp4-and-chat-probes/scripts/probe_t1_and_verify_floor.py
```
