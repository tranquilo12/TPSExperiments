# Experiment 15 — Upstream & Drafter Audit, Hardening Bundle & 49k Empirical FR-Spec Shortlist

- **Date:** December 10–11, 2026
- **Hardware:** Apple M3 Max (`16`-core CPU, `40`-core GPU, `128 GB` unified memory, AC power telemetry recorded)
- **Baseline Engine Commit:** `mlx-dspark` `fcc1d889d124d5c1f5036bfa963dd7adf3308eae` (rollback tag `backup/pre-exp15f-20261211`)
- **Promoted Engine Commit (`main`):** [`mlx-dspark` `658847c239c6b098b3d76c99ed96fff4b57b274`](../../mlx-dspark) (`exp15f-hardening` `8daf9ce` + `exp15f-shortlist` `2ede57d` + Carbon doc-clarification commit `658847c`, **local only, clean working tree**)
- **Targets & Stock Drafter:**
  - Base target: `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`)
  - Abliterated target: `OpenUncensored/Inkling-2-Mini-Uncensored` (`4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487`)
  - Stock drafter: `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea`, `81` `bf16` tensors)
- **Execution & Audit Threads:**
  - Upstream & Drafter Audit (Opus 5.5): [Upstream mlx-dspark, MLX/mlx-vlm \& RedHatAI DFlash2 drafter audit](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3Afa92b903-cc49-40e0-b364-a07e13a52597%3Adelegate-task%3Aexp15-upstream-drafter-audit-opus-2)
  - Experiment 15F Implementation (Opus 5.5): [Experiment 15F: Hardening bundle (G0/G1) + empirical 32k FR-Spec shor...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3A469b9428-23c3-4464-87b6-d2c36a261197%3Adelegate-task%3Aexp15f-hardening-and-shortlist-opus-1)
  - Independent Critic Gate (Carbon): [Carbon critic audit of Experiment 15F (hardening G0/G1 \& 49k empirica...](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/thread:delegated-task:command%3Amcp%3A402cd112-7c05-408b-bbc8-5750d1b7326f%3Adelegate-task%3Aexp15f-hardening-and-shortlist-carbon-critic-1)
- **Status / Verdict:** **PROMOTE BOTH** (`exp15f-hardening` + `exp15f-shortlist` `49,152`-row empirical FR-Spec shortlist) into local `mlx-dspark` `main` (`658847c`) per Gemini 4 Carbon's **Verdict (A)** and explicit reviewer supersession of the literal `0`-greedy-mismatch clause in pre-registered `F3(a)`.

---

## Executive Summary

1. **Upstream & Drafter Audit (`UPSTREAM_AUDIT.md`):** Audited five upstream surfaces (`ARahim3/mlx-dspark`, `aibilitystudio-bot` fork, `RedHatAI/Inkling-2-Mini-speculator.dflash2` + `vllm-project/speculators`, `2DSD` / `LookAtMyQuant` / `DSpine`, `Blaizzy/mlx-vlm` `0.8.4`, and `ml-explore/mlx` `main` / `mlx-lm#2082`):
   - **Zero decode TPS gain** exists in upstream engines/libraries at `W=8`, and `2ebe3ed` was already byte-identical in `fcc1d88`.
   - **`mlx-lm#2082` ("New models layout")** breaks unpatched `dflash_model.py` / `nanbeige_lm.py` / `target.py` imports on fresh installs; resolved cleanly without touching `0.32.2` object identities.
   - **RedHatAI 3-layer DFlash2** (`sample_from_anchor`, raw `embed_tokens`, `385.8M` BF16) is compatible via staged [Patch 04](patches/04-speculators-dflash2-loader-shim.patch), but model cards trail `incoai` by `2.3%–16.3%` on shared short benchmarks (long context remains an open future test).
   - **Top gated lead:** An empirical frequency-ranked FR-Spec shortlist beats our tiktoken/norm `65,536`-row shortlist at smaller vocabulary footprints.
2. **Hardening Bundle (`exp15f-hardening`, `8daf9ce`) — G0 & G1 PASS:**
   - Bundles `_mlx_lm_compat.py` (Patch `03`), `SUBSUMED` bookkeeping in `selective_upstream_sync.py` (Patch `01`), and upstream `6793828` (`s_max=8` threadgroup safety cap, `Upstream-Commit` trailer, Patch `02`).
   - **Gate G0:** `1,271` Metal GPU pytest passes (same `8` pre-existing failures vs `1,270 / 8 / 2` on `fcc1d88`), `0` new ruff findings (`38`), `9/9` `test_selective_sync.py`, and `2ebe3ed` marked `SUBSUMED`.
   - **Gate G1:** `24/24` `T=0` greedy prompts and all same-seed `T=1` outputs are token-identical to `fcc1d88`; 8-pass Exp 11 decode TPS (`−0.73%` `T=0`, `+0.42%` `T=1`) stays within `±1%`.
3. **Empirical 49k FR-Spec Shortlist (`exp15f-shortlist`, `2ede57d`) — F1 & F2 PASS, `+1.74%` Paired TPS:**
   - Built strictly from a `28.7 M`-token permissive-licensed multi-domain corpus (`MIT`, `Apache-2.0`, `BSD`, `PSF-2.0` + `86` build-side Base prompts; `LookAtMyQuant` unlicensed HF array and all eval sets excluded; `S3` generated leakage `0.000%`).
   - **`32,768` failed code coverage (`S2`), while `49,152` passed all amended F1 and F2 gates:** beats live `65k` across `S1` chat (`99.32% vs 98.36%` static), `S2` code+math (`99.34% vs 98.88%`), `S2` code alone (`99.41% vs 99.17%`), and `S3` multilingual (`95.91% vs 91.76%`), while lifting real GPU **F2 exact top-16 candidate agreement vs full `200k` head** from **`76.60% → 92.68%`** (chat), **`83.46% → 88.72%`** (code), and **`80.96% → 88.50%`** (math).
   - **Paired GPU Decode TPS (F3):** **`+1.74%`** mean speedup in both **In-Process `S E E S`** (`+1.740%`, 95% block $t$-CI `[+1.37%, +2.11%]`; `+0.038 accept/rd` and `−0.164 ms/rd`; A/A nulls `−0.055%` and `+0.068%`) and **Branch ABBA** (`+1.735%`, 95% CI `[+1.17%, +2.30%]`, with Base `Exp 14 Direct+Ext T=1` **`+5.37%`** and Uncensored **`+3.85%`**).
4. **Carbon Critic Audit & Promotion Rationale (`F3(a)` Superseded):**
   - Literal `F3(a)` failed (`9/24` `T=0` outputs diverged: `7` within `1` bf16 ULP, `2` at tokens `163`/`164` within `2` ULP). Carbon proved `chat_tcp` token `164` (`1.97 / 1.72 ULP` in separate replays) is a **`0.122 ULP` true underlying tie** (`25.382` vs `25.367` midpoint) amplified across `47` rounds of differing verify-width `bf16` KV cache history — and the **full-`200k`-head control** shows live `stock 65k` already diverges from `full 200k` on `7/24` prompts while `empirical 49k` matches `full 200k` on all `7/7` (`6/7` bit-exact `0.0`-diff logits).
   - **Standing Drafter Losslessness Gate (pre-registered for future drafter changes):** (1) `0` target modifications + `100%` self-determinism + `100%` live verifier `argmax` identity; (2) single-step verify from a **shared clean KV cache** at first divergence $p$ within `1 bf16 ULP` of canonical reference logits; (3) non-inferior F2 top-$k$ agreement with full head / Tier 4 quality.

![Experiment 15 Summary](runs/exp15_summary.html)

---

## 1. Phase 0 — Upstream & Drafter Audit (`UPSTREAM_AUDIT.md`)

Full evidence and patch details are in [`UPSTREAM_AUDIT.md`](UPSTREAM_AUDIT.md) and [`evidence/verification_log.md`](evidence/verification_log.md):

| Surface | Key Finding | Disposition | Artifact |
|---|---|---|---|
| `ARahim3/mlx-dspark` (`2ebe3ed`, `6793828`, `b0f0210`, PR `#39`) | `2ebe3ed` runtime blobs already byte-identical in `fcc1d88`; `6793828` changes `0/480` plans at `n >= 4096`; `b0f0210` & PR `#39` skipped | **Promoted** (`01`, `02`); skip rest | [`patches/01`](patches/01-selective-sync-record-subsumed-upstream-commits.patch), [`patches/02`](patches/02-upstream-6793828-head-launch-threadgroup-ceiling.patch) |
| `aibilitystudio-bot` (`f98207c`, `e3b7928`) | Sliding-window prefill skip bit-exact (`81` CPU tests), but disabled when `--prefix-cache-rungs 2048` is active | Optional patch staged, skipped live | [`patches/05`](patches/05-optional-fork-sliding-window-prefill-skip.patch) |
| `RedHatAI/Inkling-2-Mini-speculator.dflash2` & `vllm-project/speculators` | Capture IDs `[0,41,42,47,48]` match; needs `sample_from_anchor`, `is_causal=false`, and **raw `embed_tokens`**; short cards trail `incoai` `−2.3%` to `−16.3%` | Gated shim staged (`Patch 04`), deferred | [`patches/04`](patches/04-speculators-dflash2-loader-shim.patch) |
| `LookAtMyQuant`, `2DSD`, `DSpine` | Empirical `32k` shortlist beat live `65k` coverage (`98.95%` vs `98.36%`); `2DSD` needs `varloop` (`is_varloop: False`); `--codec latin` lossy; no Inkling `DSpine` | **Built clean 49k shortlist (`15F`)** | [`frspec_vs_lamq_shortlist_coverage.json`](evidence/frspec_vs_lamq_shortlist_coverage.json) |
| `Blaizzy/mlx-vlm` (`0.8.4`) & `ml-explore/mlx` / `mlx-lm#2082` | `mlx-vlm 0.8.4` and 8 `mlx` `main` PRs give `0` gain at `W=8` (`mlx` `main` breaks native ABI); `mlx-lm#2082` breaks 9 DFlash imports | **Promoted compat shim (`03`)**; defer `mlx` | [`patches/03`](patches/03-mlx-lm-layout-compat-imports.patch) |

---

## 2. Phase 1 & 2 — Promoted Staging Branches (`20261210T174220Z-exp15f`)

Preserving pre-registration records untouched: [`STAGE_REPORT.md`](runs/20261210T174220Z-exp15f/STAGE_REPORT.md) and [`shortlist_paired_eval.json`](runs/20261210T174220Z-exp15f/shortlist_paired_eval.json) keep literal `F3 = NOT MET` verbatim alongside the Carbon reviewer supersession below.

### 2.1 Hardening Bundle (`exp15f-hardening`, `8daf9ce`)
- **G0 (`hardening_gates.json`):** `1,271` GPU pytest passes (`+1` sync test vs `1,270 / 8 / 2` on `fcc1d88`), `0` new ruff findings (`38`), `9/9` `test_selective_sync.py`, `2ebe3ed` = `SUBSUMED`, `6793828` blob-identical to `upstream/main` (`70dd076`).
- **G1 (`g1-8pass-analysis.json`, `g1_confirmation_rule.json`):** `24/24` greedy prompts (`12` Base + `12` Uncensored) and all same-seed `T=1` outputs match `fcc1d88` token-for-token. Pooled 8-pass Exp 11 decode delta: `−0.731%` (`T=0`), `+0.420%` (`T=1`, within `±1%`).

### 2.2 Empirical 49k FR-Spec Shortlist (`exp15f-shortlist`, `2ede57d`)
- **Offline F1 & GPU F2 (`shortlist_offline_eval.json`):**

| Evaluation Set | Measure | Stock `65k` | Empirical `32k` | Empirical `49k` |
|---|---|---:|---:|---:|
| `S1` Exp 14 cache (`206,451` tok) | Static / Merged coverage | `98.364%` / `98.581%` | `98.562%` / `98.756%` | **`99.320%` / `99.394%`** |
| `S2` Code alone | Static / Merged coverage | `99.174%` / `99.372%` | `98.645%` / `99.273%` | **`99.413%` / `99.711%`** |
| `S3` Multilingual (`3,569` tok) | Merged coverage | `91.762%` | `93.500%` | **`95.909%`** |
| `S1` Chat (Base + Uncensored) | **GPU F2 top-16 exact match** | `76.60%` | `87.73%` | **`92.68%`** |
| `S2` Code alone | **GPU F2 top-16 exact match** | `83.46%` | `81.63%` | **`88.72%`** |
| `S2` Math | **GPU F2 top-16 exact match** | `80.96%` | `83.31%` | **`88.50%`** |
| `S3` Multilingual / ASCII→Non-ASCII | **GPU F2 top-16 exact match** | `69.48%` / `0.00%` | `65.46%` / `10.48%` | **`72.88%` / `19.81%`** |

- **Paired GPU F3 (`shortlist_paired_eval.json`):**
  - **In-Process `S E E S` (`3` Base blocks):** **`+1.740%`** (`95% CI [+1.37%, +2.11%]`; `+0.038 accept/rd`, `−0.164 ms/rd`; A/A nulls `−0.055%` and `+0.068%`).
  - **Branch ABBA (`2` Base + `1` Uncensored blocks):** **`+1.735%`** (`95% CI [+1.17%, +2.30%]`; Base `+1.96%, +1.74%`, Uncensored `+1.50%`), vs `G1` null calibration `+0.088%` (`95% CI [-0.92%, +1.09%]`).
  - **Isolated `select_lattice` median (`lattice_microbench.json`):** `5.75 ms → 5.64 ms` (`−0.193 ms` paired median).
  - **Full-Head (`200k`) Control (`fullhead-control-{base,uncensored}.json`):** Live `stock 65k` diverges from `full 200k` on `7/24` greedy prompts, and `full 200k` selects the exact `empirical 49k` token on all `7/7` (`6/7` bit-identical `0.0`-diff logits, including Uncensored `chat_memo` pos `163` at `1.88 ULP`).

---

## 3. Promotion, Live Verification & Hygiene

- **Promoted local commits in `mlx-dspark` (`main` = `658847c239c6b098b3d76c99ed96fff4b57b274`, clean working tree, no remote push):**
  - Fast-forwarded `fcc1d88 → 2ede57d` (`exp15f-hardening` `8daf9ce` + `exp15f-shortlist` `2ede57d`) with rollback tag `backup/pre-exp15f-20261211` at `fcc1d88`.
  - Added Carbon's follow-up doc commit `658847c` clarifying target-verified losslessness in `src/mlx_dspark/data/README.md` and `src/mlx_dspark/inkling_turbo.py` (`9/9` `test_selective_sync.py`, `6/6` `test_frspec_table.py`).
  - Verified `~/.local/share/inkling-mlx/bin/mlx-dspark-upgrade --check` (`2ebe3ed` = `SUBSUMED`, `6793828` recognized as imported).
- **Live Stack Verification (`AGENTS.md` Section 5, Dec 11):**
  1. `http://127.0.0.1:18129/health` (`pid: 31854`): `"status": "ok"`, `"mode": "dflash"`, `"turbo": {"enabled": true, "precision": "qvgo8", "mega_moe_v3": true, "frspec": true, "frspec_v": 49152, "frspec_table": "exp15f-empirical-v1", "dcut": true, "drafter_turbo": true}`.
  2. `MLXMonitor.app` (`pid: 91528`) active.
  3. `http://127.0.0.1:18128/health`: `"status": "ok"`, `"ready_backends": 1`, `Inkling-2-Mini-Uncensored` on `/v1/models`.
  4. T3 / T3-Voice: `models.json`, `pi --list-models`, and `orchestrator_capabilities(search="inkling")` expose `inkling-local/Inkling-2-Mini-Uncensored`.
  5. Smoke completion via `:18128` returned `32` tokens (`accept_len: 4.0`, `decode_tokens_per_sec: 115.6`); `:18129` returned idle (`active_requests: 0`).
- **Disk & Git Hygiene:**
  - Executed **Option 5A** on Experiment 14 binaries (`15G → 6.3G`, **`8.64 GiB`** / `9,059,164 KiB` reclaimed, `6.2G` [`teacher_cache`](../14-dflash2-drafter-alignment/runs/20261207T112711Z-exp14-run2/teacher_cache) preserved).
  - Ignored pinned HF dataset downloads `runs/**/sources/` (`~98 MB`) in [`.gitignore`](../../.gitignore).
  - Rollback command if ever needed: `git -C mlx-dspark reset --hard backup/pre-exp15f-20261211`, or instant runtime toggle `MLX_DSPARK_FRSPEC_TABLE=stock`.
