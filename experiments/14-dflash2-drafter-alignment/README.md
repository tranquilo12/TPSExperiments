# Experiment 14 — DFlash 2 Dual-Target Drafter Alignment & `ste_bf16` Self-Distillation

- **Date:** December 7–10, 2026
- **Hardware:** Apple M3 Max (`16`-core CPU, `40`-core GPU, `128 GB` unified memory, AC power telemetry recorded)
- **Locked Engine Commit:** [`mlx-dspark` `fcc1d889d124d5c1f5036bfa963dd7adf3308eae`](../../mlx-dspark) (`git status --short` clean; **zero** engine edits)
- **Targets & Stock Drafter:**
  - Base target: `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`)
  - Abliterated target: `OpenUncensored/Inkling-2-Mini-Uncensored` (`4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487`)
  - Stock drafter: `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea`, `81` `bf16` tensors)
- **Locked Scope & Gate (`exp14-drafter-alignment` v1–v4):**
  - **Targets (`Option 3A`):** Dual-target (`thinkingmachines/Inkling-2-Mini` + `OpenUncensored/Inkling-2-Mini-Uncensored`)
  - **Trainable Stack (`Option 4A`):** Joint LoRA + `DFlashGroupedConv` + `CandidateSelector` (`95` trainable `fp32` master tensors -> `81`-tensor `bf16` merge)
  - **Corpus Mix (`Option 5A`):** Medium mix (`500` train + `32` held-out val rollouts; `380` Base / `120` Uncensored locked from Stage 1 gap)
  - **Quality Gate (`Option 6A`):** Ship **only if** direct visible chat `tok/s` improves `>= +10%`, anchor regression stays `<= 1.5%`, and greedy decode stays bit-exact (`0` mismatches)
  - **Retrain Gate (`Option 9A`):** Fixed joint retrain on the sealed `532`-rollout teacher cache (`Run 3`), gated on offline `val_selection_score > 2.3200` (Stock) before Stage 5
- **Execution & Audit Threads:**
  - Run 1 (Astra 1): [Experiment 14: DFlash 2 drafter alignment (dual-target baseline, self...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3Af92177eb-ae8f-482a-9b22-64912e5eefdb%3Adelegate-task%3Aexp14-dflash2-alignment-astra-1)
  - Run 2 (Astra 2): [Experiment 14 (Stages 2-5): bf16-STE merge fix, 500-rollout distillat...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3Af92177eb-ae8f-482a-9b22-64912e5eefdb%3Adelegate-task%3Aexp14-dflash2-alignment-astra-2)
  - Run 3 (Opus 3): [Experiment 14 Run 3: D-Cut-preserving soft-KL retrain on 532-rollout ...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3A3cf83f8c-7ebf-4592-986b-c0fb16c54145%3Adelegate-task%3Aexp14-dflash2-alignment-opus-3)
  - Critic Audit (Carbon): [Carbon critic audit of Experiment 14 (Runs 1-3 code, metrics \& NO-GO ...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3A697096ae-0d7e-4c6e-b90f-9ebda6843ba5%3Adelegate-task%3Aexp14-dflash2-alignment-carbon-critic-2)
- **Status / Verdict:** **NO-GO (Verified Rejection & Archive).** Keep stock `incoai/Inkling-2-Mini-DFlash2` and locked Turbo v3 at `fcc1d88`. Do **not** run a fourth self-distillation pass on this cache and objective.

---

## Executive Summary

Across three execution runs (`Run 1` baseline + merge diagnostic, `Run 2` teacher cache + uncalibrated training + partial bench, `Run 3` bias-corrected soft-KL probe) and an independent read-only Carbon critic audit, small-corpus self-distillation of `incoai/Inkling-2-Mini-DFlash2` **failed the Option 6A / Option 9A gate** on every trained checkpoint:

1. **Directional abliteration preserves DFlash 2 speculative alignment (`0.0204 tok/rd` gap):** Across `120` paired Stage 1 requests (`10,426` verify rounds) on Apple M3 Max under Turbo v3 (`qvgo8` + `D-Cut`), stock `incoai/Inkling-2-Mini-DFlash2` achieves `2.8202 accept/rd` (`82.13 tok/s`) on `thinkingmachines/Inkling-2-Mini` and `2.7998 accept/rd` (`79.59 tok/s`) on `OpenUncensored/Inkling-2-Mini-Uncensored` — leaving `< 0.73%` target-drift headroom (`baseline_dual_target.json`).
2. **Open-chat speculative stops split across selector ranking and head recall:** Exact `96`-trace terminal-funnel replay shows `49.7%–59.4%` of open-chat (`direct` + `external`) non-full-depth stops land inside the drafter's top-16 candidates but unplaced in the 7-node tree, while `28.1%–43.8%` fall outside top-16 entirely.
3. **`fp32` master weights + `ste_bf16` solve post-merge `bf16` rounding drift (`0.0` max abs diff):** Standard `bf16` LoRA merging into the 81-tensor `bf16` DFlash 2 checkpoint drifts by `hidden_max_abs = 1.25` (`10/28` top-16 candidate sets altered), whereas Straight-Through `bf16` (`ste_bf16`) master-weight training merges with exact `0.0` max abs difference across `unary`, `hidden`, and `scores` on all `112` checked validation slots (`merge_best.json`).
4. **Small-corpus (`532`-rollout / `194k`-token) teacher-forced self-distillation cannot improve an already target-matched DFlash 2 drafter:**
   - Uncalibrated 4-loss CE+KL training without Adam bias correction or entropy control (`Run 2`) increases transition entropy (`0.7924 -> 1.4146` nats), starves `D-Cut` (`active_dcut_nodes: 5.33 -> 3.31`), and loses `-7.47%` to `-22.33%` `accept/rd` across all 12 benchmark cells (`-0.18%` to `-10.85%` `tok/s` across `42` quiet matched Base pairs).
   - Bias-corrected (`AdamW(bias_correction=True)`), clipped soft-KL retraining (`Run 3`) reduces validation `kl_unary` by `7.5%–8.2%` (`2.7710 -> 2.5631` LoRA-only, `2.5443` Joint) but moves `top16_coverage` by `<= +0.50` percentage points (`72.43% -> 72.94%`) and scores below Stock (`2.3200`) across all `12` trained checkpoints (`best = 2.3171`, `95% CI [-0.0792, +0.0748]`).
5. **Offline drafter selection under `D-Cut` must price active verify width (`~1.6–2.2 ms/node` on MoE):** Unpenalized expected-acceptance scores (`selection_score`) can be gamed by uniform score sharpening (`stock × 1.15 -> 2.3496`, `+0.89%` committed tokens/round including the `+1` bonus token) via `+0.52` extra active `D-Cut` verify nodes (`~ +1.0 ms/rd` MoE expert-union cost, `~ -1.9%` net `tok/s`), and one-sided slot-mean entropy guards (`relu(H - H0[s])^2`) over-sharpen uncertain anchors (`chain_entropy: 0.7924 -> 0.5445`, `+1.23` all-rows active nodes) without improving true `tok/s`.

![Experiment 14 Alignment Summary](runs/exp14_summary.html)

---

## 1. Stage 1 Dual-Target Stock Baseline

Measured on locked `fcc1d88` under Turbo v3 (`qvgo8`, `D-Cut` `tau_t0=0.20`, `gamma_t0=1.0`, `tau_t1=0.08`, `gamma_t1=1.35`) in [`runs/20261207T105929Z-exp14/baseline_dual_target.json`](runs/20261207T105929Z-exp14/baseline_dual_target.json):

- **Pooled totals (`60` requests / `120` total):**
  - `thinkingmachines/Inkling-2-Mini` (`Base`): `14,569` tokens across `5,166` rounds (`177.39 s` decode) -> **`82.13 tok/s`**, **`2.8202 accept/rd`**, **`34.34 ms/rd`**.
  - `OpenUncensored/Inkling-2-Mini-Uncensored` (`Uncensored`): `14,727` tokens across `5,260` rounds (`185.04 s` decode) -> **`79.59 tok/s`**, **`2.7998 accept/rd`**, **`35.18 ms/rd`**.
  - Overall acceptance gap: **`0.02036 accept/rd` (`0.72%`)**, locking the **`380` Base / `120` Uncensored** training split.
- **Terminal-funnel replay (`96/96` distinct traces exact):** Percentages use eligible non-full-depth stops over terminal draft slots `1..7`:

| Target | Suite (`T`) | Reqs | Rounds | Decode tok/s | Accept/rd | ms/rd | In top-16, unplaced | Outside top-16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base | Anchor (`T=0`) | 8 | 526 | 104.83 | 3.894 | 37.14 | 66.36% | 18.64% |
| Base | Anchor (`T=1`) | 12 | 895 | 98.54 | 3.432 | 34.83 | 63.22% | 26.56% |
| Base | Direct chat (`T=0`) | 8 | 756 | 77.81 | 2.709 | 34.81 | 56.22% | 28.11% |
| Base | Direct chat (`T=1`) | 12 | 1,221 | 74.65 | 2.516 | 33.70 | 59.38% | 35.36% |
| Base | External chat (`T=0`) | 8 | 610 | 80.41 | 2.728 | 33.92 | 56.44% | 28.38% |
| Base | External chat (`T=1`) | 12 | 1,158 | 69.20 | 2.301 | 33.26 | 50.17% | 43.67% |
| Uncensored | Anchor (`T=0`) | 8 | 536 | 100.18 | 3.821 | 38.14 | 66.96% | 21.74% |
| Uncensored | Anchor (`T=1`) | 12 | 941 | 92.28 | 3.265 | 35.38 | 61.78% | 27.14% |
| Uncensored | Direct chat (`T=0`) | 8 | 754 | 76.12 | 2.716 | 35.69 | 57.10% | 29.81% |
| Uncensored | Direct chat (`T=1`) | 12 | 1,190 | 73.89 | 2.582 | 34.93 | 57.57% | 37.41% |
| Uncensored | External chat (`T=0`) | 8 | 640 | 79.22 | 2.722 | 34.36 | 53.16% | 34.49% |
| Uncensored | External chat (`T=1`) | 12 | 1,199 | 67.21 | 2.289 | 34.06 | 49.67% | 43.81% |

---

## 2. Stage 2 `bf16`-STE Merge Fix & Sealed `532`-Rollout Corpus Hygiene

- **Run 1 merge failure (`runs/20261207T105929Z-exp14/parity_check.json`):**
  - Training forward matched live `mlx-dspark` with `0.0` diff across all `11` parity anchors (`77/77` top-16 candidate sets and greedy picks), and the custom `block_attention` VJP matched analytical autodiff within `3.58e-7` (`3.576e-7` max abs).
  - After a 50-step micro-overfit (`loss 16.772758 -> 1.051544`), exporting LoRA deltas into the 81-tensor `bf16` checkpoint caused rounding drift exceeding the `0.01` gate across `4` check sequences (`28` slots): `hidden_max_abs = 1.250000`, `unary_max_abs = 0.723110`, `common_candidate_score_max_abs = 0.633130` (`score_max_abs = null` because `10/28` top-16 candidate sets changed; greedy matched `28/28`).
- **Run 2 `ste_bf16` fix (`runs/20261207T112711Z-exp14-run2/`):**
  - Storing `95` trainable parameters in `fp32` and applying `ste_bf16` rounding on forward passes ([`distill.py`](scripts/distill.py)) eliminated merge drift completely: Stage 2 passed with exact **`0.0` max abs diff** across `28` micro-overfit slots ([`parity_check.json`](runs/20261207T112711Z-exp14-run2/parity_check.json) + [`batch_parity.json`](runs/20261207T112711Z-exp14-run2/batch_parity.json)), and post-Stage-4 export of `step-400` ([`merge_best.json`](runs/20261207T112711Z-exp14-run2/merge_best.json)) matched unmerged vs merged `81` `bf16` tensors with **`0.0` max abs diff** across `16` anchors (`112` val slots).
- **Sealed `532`-rollout teacher cache (`runs/20261207T112711Z-exp14-run2/teacher_cache/`, gitignored `6.2 GB`):**
  - Disjoint splits (`380` train + `24` val Base = `156,142` generated tokens; `120` train + `8` val Uncensored = `50,309` generated tokens; `train_gen_toks = 194,036`, `val_gen_toks = 12,415`, `226,635` training prediction rows `sum(n)` / `227,135` total tokens `sum(len(tokens))`).
  - Carbon audit verified [`corpus.py`](scripts/corpus.py) and [`corpus_manifest.json`](runs/20261207T112711Z-exp14-run2/corpus_manifest.json): **`0` exact overlaps, `0` word 4-gram/5-gram overlaps, and `0` BPE token 5-gram overlaps** across `train`, `val`, and the `12` held-out benchmark prompts (`generated_token_range = [303, 445]`). Corpus diversity caveat: train prompts are generated from a factorial `70 scenes × 5 chat tasks + 30 datasets × 5 data tasks` template grid plus a single shared train follow-up turn.

---

## 3. Run 2 & Run 3 Validation Trajectories + Run 2 Partial Stage 5

> **Metric definition note ([`train_v3.py`](scripts/train_v3.py#L148-L149)):** `active_dcut_nodes` averages active verified nodes including the root (out of `W = 8`) over the **first `8` validation rollouts** (`64` blocks) to stay directly comparable with Run 2's diagnostic (`5.328` stock, `3.312` Run 2 step 400). `active_dcut_nodes_all_rows` averages over all **`32` validation rollouts** (`256` blocks; `5.582` stock). Both exclude the guaranteed `+1` bonus token in `selection_score = 0.5 * (greedy_expected_accept + t1_expected_tree_accept)`.

### 3.1 Offline Validation Trajectories (Run 2 & Run 3 vs Stock `2.3200`)

| Arm & Run | Step | `selection_score` | Greedy (`T=0`) | Tree (`T=1`) | Nodes (`8` / `32` r.) | Top-16 Cov | Chain `H` | Greedy No-DCut | `kl_unary` | `kl_selector` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock (`step 0`)** | **0** | **2.3200** | **2.5859** | **2.0541** | **5.328 / 5.582** | **72.43%** | **0.7924** | **2.8438** | **2.7710** | **1.6751** |
| Run 2 (`Adam bias_correction=False`) | 100 | 1.6373 | 1.7656 | 1.5091 | — | 68.58% | — | — | — | — |
| Run 2 (`bias_correction=False`) | 200 | 1.8373 | 1.9688 | 1.7058 | — | 69.53% | — | — | — | — |
| Run 2 (`bias_correction=False`) | 300 | 1.8221 | 2.0000 | 1.6442 | — | 70.15% | — | — | — | — |
| **Run 2 (selected `step 400`)** | **400** | **1.9311** | **2.1172** | **1.7450** | **3.312 / —** | **70.31%** | **1.4146** | **2.6719** | **2.6628** | **1.0256** |
| Run 2 (`bias_correction=False`) | 500 | 1.9160 | 2.0938 | 1.7382 | — | 70.70% | — | — | — | — |
| Run 3 `joint_calibrated` | 25 | 2.3115 | 2.5781 | 2.0449 | 5.500 / 5.785 | 72.60% | 0.7397 | 2.8281 | 2.7360 | 1.7107 |
| Run 3 `joint_calibrated` | 50 | 2.2726 | 2.5391 | 2.0062 | 6.062 / 6.383 | 72.54% | 0.6062 | 2.7656 | 2.5826 | 1.9126 |
| Run 3 `joint_calibrated` | 75 | 2.2939 | 2.5938 | 1.9940 | 6.391 / 6.750 | 72.82% | 0.5597 | 2.7422 | 2.5761 | 1.9679 |
| **Run 3 `joint_calibrated` (best)** | **100** | **2.3171** | **2.6562** | **1.9779** | **6.484 / 6.812** | **72.94%** | **0.5445** | **2.7422** | **2.5663** | **1.9516** |
| Run 3 `joint_calibrated` | 150 | 2.2850 | 2.5938 | 1.9762 | 6.609 / 6.832 | 72.54% | 0.5506 | 2.6875 | 2.5589 | 1.9531 |
| Run 3 `joint_calibrated` | 200 | 2.2682 | 2.5625 | 1.9738 | 6.609 / 6.812 | 72.43% | 0.5520 | 2.6719 | 2.5525 | 1.9545 |
| Run 3 `joint_calibrated` | 250 | 2.2593 | 2.5391 | 1.9795 | 6.531 / 6.770 | 72.43% | 0.5531 | 2.6094 | 2.5479 | 1.8996 |
| Run 3 `joint_calibrated` (last) | 300 | 2.2586 | 2.5312 | 1.9859 | 6.578 / 6.770 | 72.77% | 0.5475 | 2.6562 | 2.5443 | 1.9343 |
| Run 3 `lora_only_control` | 25 | 2.2720 | 2.4922 | 2.0519 | 5.094 / 5.457 | 72.66% | 0.8118 | 2.8438 | 2.7283 | 1.6389 |
| Run 3 `lora_only_control` | 50 | 2.2358 | 2.4453 | 2.0263 | 4.656 / 5.105 | 72.60% | 0.8715 | 2.8750 | 2.5736 | 1.5206 |
| **Run 3 `lora_only_control` (best)** | **75** | **2.3067** | **2.5547** | **2.0586** | **5.281 / 5.707** | **72.49%** | **0.7518** | **2.8516** | **2.5697** | **1.7435** |
| Run 3 `lora_only_control` | 100 | 2.3064 | 2.5312 | 2.0815 | 5.516 / 5.961 | 72.71% | 0.6905 | 2.7500 | 2.5631 | 1.8715 |

Paired bootstrap deltas against Stock (`256` val anchor blocks):
- `joint_calibrated@100`: `delta = -0.0029` (`95% CI [-0.0792, +0.0748]`; `delta_t0 = +0.0703`, `delta_t1 = -0.0762`). Matched-entropy stock control: `2.2979`.
- `lora_only_control@75`: `delta = -0.0133` (`95% CI [-0.0760, +0.0477]`; `delta_t0 = -0.0312`, `delta_t1 = +0.0046`).
- `lora_only_control@100`: `delta = -0.0136` (`95% CI [-0.0918, +0.0610]`; `delta_t0 = -0.0547`, `delta_t1 = +0.0275`).

### 3.2 Run 2 Partial Stage 5 Paired Benchmark (`paired_eval_partial.json`, `348 / 480` reqs)

Stopped before completion to clear the GPU for Run 3. Across **all 12 `A1_vs_B1` cells** (Base + Uncensored), aligned `step-400` regressed `accept/rd` by **`-7.47%` to `-22.33%`**. In the `42` clean matched Base request pairs (`84` requests) before parent-thread GPU interference:

| Suite (`T`, Base quiet pairs) | Matched Pairs | Stock -> Aligned `accept/rd` | Accept Δ | Stock -> Aligned `ms/rd` | Stock -> Aligned `tok/s` | `tok/s` Δ |
|---|---:|---|---:|---|---:|---:|
| Direct chat (`T=0`) | 4 | `2.709 -> 2.241` | `-17.29%` | `34.68 -> 30.46` | `78.11 -> 73.57` | `-5.81%` |
| Direct chat (`T=1`) | 10 | `2.495 -> 2.272` | `-8.96%` | `35.15 -> 32.06` | `70.98 -> 70.85` | `-0.18%` |
| External chat (`T=0`) | 4 | `2.728 -> 2.122` | `-22.23%` | `33.92 -> 29.59` | `80.43 -> 71.70` | `-10.85%` |
| External chat (`T=1`) | 8 | `2.306 -> 2.029` | `-12.03%` | `34.05 -> 31.26` | `67.72 -> 64.90` | `-4.17%` |
| Anchor (`T=0`) | 4 | `3.894 -> 3.220` | `-17.30%` | `36.08 -> 32.98` | `107.92 -> 97.65` | `-9.52%` |
| Anchor (`T=1`) | 12 | `3.432 -> 2.934` | `-14.52%` | `36.12 -> 33.47` | `95.04 -> 87.66` | `-7.77%` |

Note that cutting `active_dcut_nodes` reduced round time by `~2.65–4.33 ms/rd` (`1.6–2.2 ms/node`), confirming the MoE expert-union verify cost on M3 Max — yet `accept/rd` dropped far more than the verify speedup.

### 3.3 `stock_score_scale_control` ([`stock_reference.json`](runs/20261207T130841Z-exp14-run3/stock_reference.json) & [`summary.json`](runs/20261207T130841Z-exp14-run3/summary.json))

| Stock Score Scale | `selection_score` | Greedy (`T=0`) | Tree (`T=1`) | Active Nodes (8-r. / 32-r.) | Greedy No-DCut | Chain `H` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.80` | 2.2387 | 2.4062 | 2.0712 | 4.453 / 4.816 | 2.8516 | 0.9617 |
| **`1.00` (Stock)** | **2.3200** | **2.5859** | **2.0541** | **5.328 / 5.582** | **2.8438** | **0.7924** |
| `1.15` | 2.3496 | 2.6719 | 2.0273 | 5.859 / 6.102 | 2.8047 | 0.6963 |
| `1.30` | 2.3154 | 2.6328 | 1.9979 | 6.125 / 6.473 | 2.7500 | 0.6189 |
| `1.60` | 2.2882 | 2.6328 | 1.9436 | 6.688 / 7.031 | 2.6875 | 0.5030 |

---

## 4. Carbon Critic Audit Findings & Script Caveats

Gemini 4 Carbon's line-by-line audit verified clean mechanics in Run 3 (`ste_bf16`, `frozen_head`, `block_attention` VJP, `AdamW(bias_correction=True)`, token/span alignment, sliding window, and `after_correction` softcap) while identifying why Run 3 still settles the hypothesis negatively:

1. **Two objective defects in `joint_calibrated` (`distill_v3.py:19-20, 136-137`):**
   - **Asymmetric slot-mean entropy guard (`H0[s]`):** Comparing individual validation/train chain entropy (`h`) against global train means `H0 = [0.741, 0.705, 0.724, 0.675, 0.681, 0.642, 0.674]` triggered `literal_guard_at_step_0 = 0.277250` on unmodified stock (`h0_std = 0.615..0.793`). With `GUARD_WEIGHT = SELECTOR_WEIGHT = 0.5`, the guard produced `1.51x` (`codebook`: `0.427` vs `0.283`) and `1.88x` (`selector`: `1.888` vs `1.003` in `step_0_gradient`) larger step-0 gradients than `kl_selector`, acting as a one-sided entropy ratchet (`chain_entropy: 0.7924 -> 0.5445`).
   - **One-sided student `/ T_sel*`:** Fitting `T_sel* = [1.45, 1.85, 2.30, 2.70, 2.90, 3.00, 3.00]` (saturated at the `3.0` search cap on slots 6–7) to flat-candidate stock misrankings and dividing only student logits (`log_softmax(scores / T_sel)`) while keeping runtime `T = 1` pushes student selector scores toward `T_sel * log p`.
2. **Why `lora_only_control` still proves the NO-GO:** Using the exact `0.0`-at-step-0 per-anchor stock entropy guard and zero `T_sel` distortion, `lora_only_control` reduced validation `kl_unary` in 50 steps (`2.7710 -> 2.5736`) and plateaued through step 100 (`2.5631`, `1.60` corpus passes), leaving `top16_coverage` stuck (`72.43% -> 72.71%`). Together with Run 1's `0.02036 tok/rd` Base-vs-Uncensored parity and the `±0.077 tok/rd` 95% CI width, self-distillation cannot unlock the `+0.30–0.35 tok/rd` needed for Option 6A's `+10%` open-chat `tok/s` gate.
3. **Why `stock × 1.15` (`2.3496`) is an artifact, not a `tok/s` win:** Scaling stock scores by `1.15x` yields only **`+0.89%`** committed tokens/round (`3.3200 -> 3.3496` including the `+1` bonus; `T=1` actually drops `-0.88%`) at the cost of **`+0.520`** all-rows active `D-Cut` nodes/round (`5.582 -> 6.102`). At Run 2's measured `~1.6–2.2 ms/node` MoE verify cost, `+0.520` nodes add `~ +1.0 ms/rd` (`+2.9%` on a `34.5 ms` round), yielding **`~ -1.9%` net `tok/s`** (consistent with Exp 11's direct hardware sweeps). By the same accounting, `joint_calibrated@100` (`+1.230` all-rows nodes) would regress live `tok/s` by `~6%–7%`.
4. **Caveats on unexecuted archival scripts ([`merge_v3.py`](scripts/merge_v3.py), [`stage5_v3.py`](scripts/stage5_v3.py)):**
   - [`stage5_v3.py`](scripts/stage5_v3.py#L124) omits greedy losslessness from `option_6a` (unlike Run 2's [`paired_report.py`](scripts/paired_report.py#L145-L147)) and checks `"code_math"` instead of `"anchor"` at [`stage5_v3.py`](scripts/stage5_v3.py#L113).
   - [`stage5_v3.py`](scripts/stage5_v3.py#L28) process-watcher `pgrep` misses ad-hoc `python` MLX commands and does not fail the gate when `other_mlx_process_samples > 0`; `watch` and [`distill.py`](scripts/distill.py#L338) `merge_to_safetensors` are non-idempotent if rerun in place.

---

## 5. Hardware Telemetry, Service State & Local Artifacts

- **Hardware telemetry:**
  - Stage 1 baseline (`baseline_dual_target.json`): `927` IOReport samples, median `32.85 W`, median `1,320.0 MHz`, thermal `nominal` (`715`) / `fair` (`212`), `normal` memory pressure, AC attached (`98% -> 78%`).
  - Run 3 training (`summary.json`): `3,517` IOReport samples, median `25.22 W`, median `1,378.75 MHz`, `30.06 min` on AC Power.
- **Restoration verified:** Live pool router (`:18128`) and primary replica (`:18129`, `pid: 80350`, `Inkling-2-Mini-Uncensored`, `qvgo8`, `dflash`, `D-Cut`) remained clean and healthy (`ready_backends = 1`, `active_requests = 0`), with `mlx-dspark/` clean at `fcc1d889d124d5c1f5036bfa963dd7adf3308eae`.
- **Gitignored local binaries (`~14.7 GB` total outside Git):**
  - `runs/20261207T112711Z-exp14-run2/teacher_cache/`: `6.2 GB` (`532` sealed rollouts + two quantized `lm_head` files)
  - `runs/20261207T112711Z-exp14-run2/checkpoints/` & `runs/20261207T130841Z-exp14-run3/checkpoints/`: `5.0 GB` (`3.2 GB` + `1.8 GB`)
  - `micro_merged*` & `aligned_dflash2` across Runs 1–2: `3.8 GB` (`4 × 944 MB`)
