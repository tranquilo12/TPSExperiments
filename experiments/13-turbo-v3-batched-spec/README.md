# Experiment 13 — Turbo v3 Batched Speculation & MoE Expert-Union Micro-Probe

- **Date:** December 1, 2026
- **Hardware:** Apple M3 Max (`36 GB` unified memory, AC power telemetry note below)
- **Locked Engine Commit:** [`mlx-dspark` `fcc1d889d124d5c1f5036bfa963dd7adf3308eae`](../../mlx-dspark) (`git status --short` clean; **zero** engine edits made)
- **Locked Scope & Gate (User Markups v1–v3):**
  - **Track (`Option 3B`):** Turbo v3 Continuous & Speculative Batching (`inkling_batch.py`)
  - **Cadence (`Option 4A`):** Probe-First Single Track (no `mlx-dspark/` implementation until audited gate passes)
  - **Scope (`Option 6A`):** In-process micro-probe on locked `fcc1d88`
  - **Gate (`Option 7A`):** Build 13B in `mlx-dspark/` **only if** Probe 13A forecasts `>= 145` aggregate tok/s **AND** `>= +30%` over matched single-stream Turbo v3 **AND** `>= 50` tok/s per user across `B = 2..4`
- **Probe Execution (Astra 6.2):** [Experiment 13A: In-process batched-speculation & MoE expert-union mic...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3Ac131b8a5-5532-41c6-96f1-1dc5dad59576%3Adelegate-task%3Aexp13a-batched-spec-probe-astra-1)
- **Critic Audit (Carbon):** [Carbon critic audit of Experiment 13A (batched-speculation micro-probe)](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3Adc04abfb-afca-45df-b19b-8f76d06deea8%3Adelegate-task%3Aexp13a-batched-spec-carbon-critic-1)
- **Status / Verdict:** **NO-GO (Airtight Rejection).** Archive Experiment 13A, execute **zero** follow-up GPU runs, and make **zero** 13B edits to `mlx-dspark/`. Keep Turbo v3 locked at `fcc1d88`.

---

## Executive Summary

Batched speculative decoding (`B = 2..4`, `W = 2..6`) fails the **Option 7A** gate on Apple M3 Max because of an inescapable **MoE expert-union bandwidth pincer**:

1. **Multi-prompt expert union destroys weight-read amortization.** Splitting `R` target verification rows across `B` independent prompts increases distinct active MoE experts per layer (`u` out of `128`) from `15.60` (`B=1, W=4`) and `25.31` (`B=1, W=8`) up to **`46.12–51.54`** (`B=4, W=3..4`), hitting `95.8%` saturation above `slots_cap=32` (`max = 63` in mixed `B=4, W=4`). At `296.0 GB/s` clean `MegaMoE` bandwidth (`RMSE = 0.416–0.955 ms` fit on `direct_chat`), reading ~2× more experts per round pinches batched speculation from both sides:
   - At `B = 2..3` (`R <= 12`), aggregate speedup stalls below `+30%` over single-stream Turbo v3 (peaking at `+24.5%` / `+24.7%` on counterfactual unthrottled 128-token `mixed`).
   - At `B = 4`, clean target round latency rises to `60.31–69.77 ms`, pulling per-user throughput below `50 tok/s/user` (`37.8–46.1 tok/s/user`).
2. **The lone raw Option 7A pass does not survive audit.** `T=0` `chat_prose` at `B=4, W=4` (`tree=0, dcut=1, sl=32`) nominally forecast `203.03` aggregate tok/s and `50.76 tok/s/user` (`61.03 ms/rd` = `54.98 ms` target + `6.04 ms` draft, only **`+0.92 ms/rd`** margin). Carbon's audit identified four independent disqualifiers:
   - **Throttled solo baseline & 128-token prompt-echo inflation:** Substituting [Experiment 11](../11-m3max-turbo-v2-v3/README.md)'s 256-token de-echoed visible chat acceptance (`E = 2.6667` vs `128`-token `E = 3.098`) collapses `T=0 chat_prose B=4, W=4` from `50.76` to **`43.70 tok/s/user`** (`174.79` agg, **FAIL**); `direct_chat` (`E = 2.4151`) drops further to **`39.50 tok/s/user`** (**FAIL**).
   - **Non-equivalent batched drafter path & scalar KV offset:** `inkling_turbo.py` restricts `fused_dflash_grouped_conv` to `if x.shape[0] == 1:` (lines `2410, 2425`), and `TurboDFlashAttention` (line `2474`) takes scalar `offset=pos+S`, causing batched DFlash outputs to diverge (`chat_tcp` `chain_match = 0.0`) and blocking ragged live batching without mask/offset work.
   - **KV truncation in `snapshots()`:** `long_code` prompts were truncated from `6,214` to `200` tokens, omitting `+2.5–3.5 ms/rd` of global attention KV bandwidth cost on mixed traffic.
   - **Thermal & telemetry masking on `mixed`:** `pmset -g therm` stayed static even as AC battery discharged (`78% -> 65%`) and GPU clocks dropped `~1.88x`, while 1-minute `getloadavg()` lagged bursts by ~15 s.
3. **`slots_cap=32` is NOT a correctness or latency bug.** Across `48 x 48 = 2,304` layer/request visits (`4,608` tensors), `slots_cap=32` and `slots_cap=64` matched with **`0.0` maximum absolute difference**, and `slots_cap=32` ran **`0.14–1.56 ms/rd` faster** on clean `direct_chat` (`R >= 5`).
4. **Plain `W=1` continuous batching works as-is; `MegaMoE + QRSG` gains `+2.0%–3.6%`.** Direct `IB.step` `MegaMoE + QRSG` (`mega1_qrsg1` vs `mega0_qrsg0`, `[0.0, 0.0]` bit-exact diff) saves `+0.471 ms` (`B=2`), `+1.301 ms` (`B=4`), and `+1.700 ms` (`B=8`) per step (`+1.5` to `+4.8` agg tok/s).

![Experiment 13 Probe Summary](runs/exp13_summary.html)

---

## 1. Option 7A Gate Results & Counterfactual Clean Audit

### 1.1 Measured `locked_tree_batched` Gate Best Points (`slots=32, tree=0, dcut=1`)

Threshold: `>= 145` agg tok/s **AND** `>= +30%` vs matched solo (`B=1, W=4`) **AND** `>= 50` tok/s/user across `B = 2..4` ([`summary.json`](runs/20261201T120659Z-exp13a-probe/summary.json)).

| Workload | `T` | Best `(B, W)` | Agg tok/s | User tok/s | Matched Solo | Gain vs Solo | `E` | Round ms | Raw Gate | Audited Verdict |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---|---|
| Four-workload mix | `0` | `(4, 4)` | `144.29` | `36.07` | `100.35` | `+43.8%` | `3.188` | `88.37` | **FAIL** | **FAIL** (and `0/144` clean) |
| Four-workload mix | `1` | `(4, 3)` | `146.13` | `36.53` | `119.09` | `+22.7%` | `2.514` | `68.82` | **FAIL** | **FAIL** (and `0/144` clean) |
| `chat_prose` | `0` | `(4, 4)` | **`203.03`** | **`50.76`** | `68.76` | `+195.3%` | `3.098` | `61.03` | **PASS** | **FAIL** (`43.70/user` @ `E=2.6667`) |
| `chat_prose` | `1` | `(3, 4)` | `143.26` | `47.75` | `107.93` | `+32.7%` | `2.588` | `54.19` | **FAIL** | **FAIL** |
| Direct `<\|content_text\|>` chat | `0` | `(3, 4)` | `140.07` | `46.69` | `86.82` | `+61.3%` | `2.415` | `51.73` | **FAIL** | **FAIL** |
| Direct `<\|content_text\|>` chat | `1` | `(3, 4)` | `141.55` | `47.18` | `65.57` | `+115.9%` | `2.439` | `51.70` | **FAIL** | **FAIL** |

Notes from [`summary.json`](runs/20261201T120659Z-exp13a-probe/summary.json):
- All `locked_tree_serial` (serial drafter) configurations failed across every workload (e.g., `T=0 chat_prose` peaked at `B=3, W=4`: `142.71 agg` / `47.57 user`, while `B=4, W=4` spent `12.56 ms` drafting -> `45.86/user`).
- Unlocking `any_tested` (`chain`, `dcut=0`, `sl=64`) also failed Option 7A across all workloads (best alternatives: `T=0 mixed` `B=2, W=6, chain, dc=0` -> `123.00 / 61.50`; `T=1 mixed` `B=4, W=4, chain, dc=0, sl=64` -> `157.99 / 39.50`; `T=1 direct_chat` `B=3, W=4, dc=0` -> `149.34 / 49.78`).

### 1.2 Counterfactual Unthrottled `mixed` Sweep (`0 / 144` Pass)

Even replacing the thermally depressed `mixed` target timings with the unthrottled `296.0 GB/s` `MegaMoE` fit calibrated on clean `direct_chat` (`RMSE = 0.416–0.955 ms`) fails every `B = 2..4` Option 7A configuration against both cool 128-token (`130.46` / `124.05` tok/s) and steady 256-token (`108.94` / `98.67` tok/s from [Exp 12](../12-nvfp4-and-chat-probes/README.md)) solo baselines:

| `(B, W)` | `T=0 / T=1` Mean Experts `u` | Clean Round ms (`T=0 / T=1`) | Cool 128-tok Forecast (`T=0` \| `T=1`) | Steady 256-tok Forecast (`T=0`) | Binding Option 7A Failure |
|:---:|:---:|:---:|:---:|:---:|---|
| `(2, 3)` | `26.92 / 27.67` | `42.48 / 43.41` | `124.8` (`62.4/u`, `-4.3%`) \| `115.6` (`57.8/u`, `-6.8%`) | `109.2` (`54.6/u`) | `< 145 agg` & `< +30%` |
| `(2, 4)` | `30.67 / 30.88` | `45.92 / 46.19` | `135.7` (`67.8/u`, `+4.0%`) \| `124.5` (`62.3/u`, `+0.4%`) | `116.1` (`58.1/u`) | `< 145 agg` & `< +30%` |
| `(2, 6)` | `32.56 / 34.48` | `51.02 / 53.48` | `162.5` (`81.2/u`, `+24.5%`) \| `140.6` (`70.3/u`, `+13.3%`) | `138.6` (`69.3/u`) | `< +30%` (128t); `< 145 agg` (256t) |
| `(3, 4)` | `39.17 / 39.71` | `58.76 / 59.45` | `162.8` (`54.3/u`, `+24.7%`) \| `152.9` (`51.0/u`, `+23.3%`) | `138.6` (`46.2/u`) | `< +30%` (128t); `< 50/u` & `< 145` (256t) |
| `(4, 3)` | `41.58 / 42.19` | `60.31 / 61.08` | `171.0` (`42.8/u`) \| `168.3` (`42.1/u`) | `151.1` (`37.8/u`) | `< 50 tok/s/user` |
| `(4, 4)` | `47.58 / 48.04` | `69.18 / 69.77` | `184.3` (`46.1/u`) \| `171.1` (`42.8/u`) | `156.9` (`39.2/u`) | `< 50 tok/s/user` |

Additionally, `snapshots()` truncated `long_code` prompts from `6,214` to `200` tokens, leaving out ~`+2.5–3.5 ms/rd` of global attention KV bandwidth cost in mixed multi-request workloads.

---

## 2. MoE Expert-Union & `slots_cap=32` vs `64` Parity

Across all [`expert_union_and_latency.json`](runs/20261201T120659Z-exp13a-probe/expert_union_and_latency.json) measurements (`128` experts per layer, `8` active per token):

- **Expert union grows rapidly with independent prompt diversity (`B`), even at equal total rows `R = B * W`:**
  - `B=1, W=4` (`4` rows): mean `u = 15.60` (`0% >32`).
  - `B=1, W=8` (`8` rows): mean `u = 25.31` (`12.5% >32`; `mega32 = 19.89 ms` / `tgt32 = 33.45 ms` in `chat` vs throttled `44.42 ms` in `mixed`).
  - `B=2, W=4` (`8` rows): `mixed` `u = 31.85` (`50% >32`), `chat` `28.10`, `direct_chat` `29.88`.
  - `B=2, W=6` (`12` rows): `mixed` `u = 39.77`, `chat` `35.54`, `direct_chat` `34.79`.
  - `B=3, W=4` (`12` rows): `mixed` `u = 42.23`, `chat` `35.60`, `direct_chat` `37.46`.
  - `B=4, W=3` (`12` rows): `mixed` `u = 46.12` (`95.8% >32`), `chat` `36.88`, `direct_chat` `39.27`.
  - `B=4, W=4` (`16` rows): `mixed` `u = 50.06` (`51.54` in `T=0` tree, `max = 63`, `95.8% >32`), `chat` `42.85` (`max = 58`), `direct_chat` `43.48` (`max = 62`).
- **`slots_cap=32` vs `slots_cap=64` exactness & performance:**
  - `MegaMoESConvOp` in `mlx-dspark/native/turbo_moe/bridge.cpp` clamps per-dispatch active expert slots to `min(slots_cap_, rows * 8)` while routing all `routes_ = rows * 8` visits across multiple passes when `u > 32`.
  - Verified **`0.0` maximum absolute difference** across all `48 x 48 = 2,304` visits (`4,608` tensors).
  - On clean `direct_chat` (`R >= 5`), `slots_cap=32` was faster than `slots_cap=64` by `0.14–1.56 ms/rd` (e.g., `B=3, W=4`: `29.70 vs 31.25 ms`; `B=4, W=3`: `32.36 vs 33.87 ms`), proving `slots_cap=32` is optimal.

---

## 3. Plain `W=1` Continuous Batching (`inkling_batch.py`)

Measured in [`batch_baseline.json`](runs/20261201T120659Z-exp13a-probe/batch_baseline.json) (`MAX_SLOTS=8`):

- **Balanced `Session` (`W=1`):**
  - `T=0` (`B=1, 2, 4, 8`): `34.67` (burst `B=1`), `86.47` (`43.23/user`), `125.49` (`31.37/user`), `184.67` (`23.08/user`) agg tok/s; canonical `B=4, T=0` prefill `9.19 s`, decode `4.24 s`.
  - `T=1` (`B=1, 2, 4, 8`): `58.91`, `83.22`, `119.96` (`29.99/user`), `168.25` (`21.03/user`) agg tok/s.
- **Direct `IB.step` `MegaMoE + QRSG` bypass ablation (`mega1_qrsg1` vs `mega0_qrsg0`):**
  - Bit-exact (`[0.0, 0.0]` diff) and saves `+0.471 ms` (`B=2`: `25.17 -> 24.69 ms`), `+1.301 ms` (`B=4`: `36.65 -> 35.35 ms`), and `+1.700 ms` (`B=8`: `53.93 -> 52.23 ms`) -> **`+1.5` to `+4.8` agg tok/s (`+2.0%–3.6%`)**.
  - On-policy note: `W=1` plain `MegaMoE + QRSG` shows modest real gains at zero quality risk, whereas speculative batching cannot pass Option 7A.

---

## 4. Artifacts & Reproduction

| Artifact | Purpose |
|---|---|
| [`probe_batched_spec.py`](scripts/probe_batched_spec.py) | `1,731`-line in-process micro-probe covering `batch_baseline`, `expert_union_and_latency`, `short_width_acceptance`, and `summary` |
| [`summary.json`](runs/20261201T120659Z-exp13a-probe/summary.json) | Option 7A forecast tables (`locked_tree_batched`, `locked_tree_serial`, `any_tested`) |
| [`batch_baseline.json`](runs/20261201T120659Z-exp13a-probe/batch_baseline.json) | Plain `W=1` `inkling_batch.Session` & `IB.step` `mega1_qrsg1` vs `mega0_qrsg0` ablation |
| [`expert_union_and_latency.json`](runs/20261201T120659Z-exp13a-probe/expert_union_and_latency.json) | Layer expert-union `u`, target/MegaMoE latency (`R=1..16`), and `slots_cap=32 vs 64` parity (`0.0` diff) |
| [`short_width_acceptance.json`](runs/20261201T120659Z-exp13a-probe/short_width_acceptance.json) | Short-width (`W=1..6`) acceptance & `chain_match` drafter divergence audit |
| [`runtime.json`](runs/20261201T120659Z-exp13a-probe/runtime.json) | Hardware, process, and run environment metadata |
| [`exp13_summary.html`](runs/exp13_summary.html) | Edward Tufte visual summary of expert-union explosion and the Option 7A pincer |

Reproduction command (read-only against locked `mlx-dspark` `fcc1d88`):

```bash
python3 experiments/13-turbo-v3-batched-spec/scripts/probe_batched_spec.py \
  --out-dir experiments/13-turbo-v3-batched-spec/runs/<run-id>
```

> **Next Experiment Note:** With both single-stream `verify_tree` kernel micro-tuning ([Experiment 12](../12-nvfp4-and-chat-probes/README.md)) and multi-stream speculative batching (Experiment 13) exhausted on M3 Max `MXFP8`, the remaining lossless lever toward `>100 tok/s` open chat is **Track 3A — Drafter Acceptance Alignment** (evaluating newer `DFlash2`/`DSpine` weights or self-distilling a lossless LoRA/`CandidateSelector` adapter on `Inkling-2-Mini-DFlash2`).
