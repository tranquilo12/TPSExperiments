# Experiment 15F — Hardening bundle and empirical FR-Spec shortlist (stage report)

- **Run:** `20261210T174220Z-exp15f` (2026-12-10, 17:42 UTC start), Apple M3 Max, 128 GB, AC power.
- **Base:** `mlx-dspark` `fcc1d889d124d5c1f5036bfa963dd7adf3308eae` (`main`, not changed).
- **Branches (local refs in `mlx-dspark`, not pushed):**
  - `exp15f-hardening` = `8daf9ced871826211873dd6e09697795e2fa801b` (3 commits on `fcc1d88`)
  - `exp15f-shortlist` = `2ede57d0a1c7e668b366d8c8f90ad7b97eb2ebb9` (1 commit on `exp15f-hardening`)
- **Isolation:** all edits and tests ran in `/tmp` worktrees. Controls ran from a detached `fcc1d88` worktree. No test, benchmark or build ran from the live checkout (one orientation command imported `mlx_dspark` from it only to print its path). The live servers on `:18128` and `:18129` were not stopped or restarted.

## Summary

| Gate | Verdict | One-line evidence |
|---|---|---|
| G0 (hardening) | **PASS** | 0 new pytest failures on the Metal GPU (1,271 pass, same 8 pre-existing failures), 0 new ruff findings, sync check correct |
| G1 (hardening) | **PASS** (on the pre-registered confirmation block) | 24/24 prompts token-identical; Exp 11 suite throughput −0.73% (T=0) and +0.42% (T=1) over 8 passes, inside ±1%; block 1 alone was +1.02% at T=1 |
| F1 (coverage) | **PASS at 49,152 under the amended rule** (32,768 fails) | Empirical 49k covers more generated tokens than the live stock 65k list on chat, code and math. The literal pre-registered rule fails for every list, the live 65k list included (section 5) |
| F2 (top-16 agreement) | **PASS at 49,152** (32,768 fails) | Chat 92.68% vs 76.60%, code+math 88.29% vs 82.30% exact top-16 match with the full head |
| F3 (paired GPU A/B) | **NOT MET** | +1.74% decode TPS (in-process 95% interval [+1.37, +2.11]), but 9/24 greedy units differ (7 one-ULP ties, 2 two-ULP ties) |

1. The hardening bundle (patches 03, 01, 02) is runtime-neutral. It is ready for promotion review.
2. The winning shortlist is **49,152 rows**, not 32,768. The 32k list has a code shortfall. The 49k list beats the live 65k list on every gated set.
3. The empirical list mainly improves **candidate quality**, not head time. The live 65k list misses at least one full-head top-16 candidate in about 24% of chat drafting rows. The 49k list misses in about 7%.
4. The 49k list is **faster** (+1.74% decode TPS on both measurements), mostly from higher acceptance on chat. It is **not greedy-identical** to the live list. The pre-registered rule needs 0 greedy mismatches, so F3 is not met. Section 8 lists the decision that remains for the reviewer.

---

## 1. Branches and patches

| Commit | Content | Source |
|---|---|---|
| `c7a6ab8` | mlx-lm layout compatibility (`_mlx_lm_compat.py`, import redirects) | patch 03 |
| `0b2b0e2` | selective sync: `SUBSUMED` status for commits already in the tree | patch 01 |
| `8daf9ce` | `upstream(6793828)`: head launch threadgroup ceiling. Author ARahim3. Trailer `Upstream-Commit: 67938288434078d0b97ab96abaebede41dba7a8a` | patch 02 |
| `2ede57d` | empirical FR-Spec table (49,152 rows default) | new, this run |

Diff statistics:

```
git diff --stat fcc1d88..exp15f-hardening
 11 files changed, 262 insertions(+), 24 deletions(-)
git diff --stat exp15f-hardening..exp15f-shortlist
 pyproject.toml                              |   4 ++
 src/mlx_dspark/data/README.md               |  15 +++++
 src/mlx_dspark/data/frspec_empirical_v1.npz | Bin 0 -> 175600 bytes
 src/mlx_dspark/inkling_turbo.py             |  96 ++++++++++++++++++++++++++--
 tests/test_frspec_table.py                  |  88 +++++++++++++++++++++++++
 5 files changed, 198 insertions(+), 5 deletions(-)
```

- After patch 02, `inkling_kernels.py`, `skinny_qmm.py`, `tests/conftest.py`, `tests/test_inkling.py` and `tests/test_multirow_attn.py` are blob-identical to upstream `70dd076`.
- Exported patch: `patches/06-empirical-frspec-shortlist-49k.patch` (`git format-patch exp15f-hardening..exp15f-shortlist`, sha256 `50ebfa53…`). It also applies cleanly to `fcc1d88`.

## 2. Gate G0 — static checks, GPU test suite, sync tool

Evidence: `hardening_gates.json`, `g0-*.json`.

| Check | `fcc1d88` | `exp15f-hardening` | `exp15f-shortlist` |
|---|---|---|---|
| `compile()` of `src/mlx_dspark/*.py` + sync script | 44 files, 0 errors | 45 files, 0 errors | 45 files, 0 errors |
| ruff findings (file, rule, message) | 38 | 38 (0 new) | 38 (0 new) |
| pytest on Metal GPU: pass / fail / skip | 1,270 / 8 / 2 | 1,271 / 8 / 2 | 1,277 / 8 / 2 |
| New failures vs previous branch | — | 0 | 0 |

- The 8 failures are the same test ids on all three trees. They are pre-existing: a stale `docs/data/cli.json`, 2 DSpine sampled-greedy tests (`tree_rounds == 0` gets 6), 2 Inkling binding/target-bits tests, 1 batch hand-over, 1 stock race, 1 server swap test.
- The 7 `tree_gdn` tests that failed on the CPU in the audit **pass on the GPU** on all trees. The 2 DSpine tests fail identically on the GPU (pre-existing).
- A pytest plugin asserted the GPU device and the engine path at session start. pytest came from `/tmp/exp15f-pytest` (`--no-deps`), not from the venv.
- `unittest tests/test_selective_sync.py`: 9/9 pass on `exp15f-hardening`.
- Sync tool, literal `--check --repo /tmp/mlx-dspark-exp15f-staging`: `2ebe3ed` = `SUBSUMED`; `6793828` = `SKIP_HOTPATH`. The policy `local_branch` is `main`, so the literal run reads trailers from `main`. The literal run fetches `upstream`; it ran twice (once per branch), and `refs/remotes/upstream/main` stayed at `70dd076`.
- Sync tool through a wrapper with `local_branch = exp15f-hardening`, a scratch state file and no second fetch: `6793828` is recognized by its trailer and leaves the pending list; `2ebe3ed` = `SUBSUMED`; `required_invariants` pass; `verify_worktree` prints `SMOKE_OK /tmp/mlx-dspark-exp15f-staging/src/mlx_dspark/__init__.py`. The same checks pass on `exp15f-shortlist`.
- The live `upgrade-state.json` and `main` did not change.
- Packaging (`package_build_check.json`): `uv build --sdist --wheel` of `exp15f-shortlist` puts `mlx_dspark/data/frspec_empirical_v1.npz` (sha256 `be23b4f0…`, one entry) and `data/README.md` into both the wheel and the sdist. Neither contains the native `.so` symlink.

## 3. Gate G1 — runtime neutrality on the GPU

Evidence: `hardening_gates.json`, `g1-*.json`, `g1b2-*.json`, `g1-8pass-analysis.json`.

- **Greedy identity:** 12/12 Exp 14 held-out prompts on Base and 12/12 on Uncensored are token-identical between `fcc1d88` and `exp15f-hardening`, in every pass (24/24). All greedy rows also equal the archived Exp 14 pass-0 outputs (Base 96/96, Uncensored 24/24).
- **Same-seed T=1:** token ids and accept lengths are identical for every (prompt, seed) unit.
- **Turbo flags** (`enabled`, `qvgo8`, `mega_moe_v3`, `frspec`, `dcut`, `drafter_turbo`) are identical in every pass. The FR-Spec list sha256 is `f473cac2…` in every pass.
- **Throughput, Exp 11 4-prompt 256-token suite (Base):**

| Suite | Block 1 (A1 B1 B2 A2) | Block 2 (A3 B3 B4 A4) | 8-pass pool | Limit |
|---|---:|---:|---:|---|
| T=0 | −0.51% | −0.95% | −0.73% | ±1% |
| T=1 (seeds 42, 137, 999) | +1.02% | −0.17% | +0.42% | ±1% |

- Block 1 T=1 (+1.02%) was 0.02 pp outside the limit. All 12 T=1 rows of the first pass (A1) were 2–3% slower; the same code in A2 matched B1 and B2. The confirmation rule (`g1_confirmation_rule.json`) was written **before** block 2. Block 2 and the 8-pass pool are inside ±1%, so G1 passes.
- Patch 03 resolves each mlx-lm name once and caches it; no decode-path lookup was added.

## 4. Build corpus (Gate F1 input)

Evidence: `corpus_manifest.json`, `tokenizer_check.json`, `gen_prompts.json`, `gen_outputs.json`.

- **Tokenizer:** `tokenizer.json` (`7f332727…`) maps all 200,058 ids to the same bytes as `tiktoken/tokenizer.model` (`f170372d…`), 60 special ids included. Both Base snapshots and the Uncensored snapshot share these files. The corpus was tokenized with `tokenizer.json`, because the venv has no `tiktoken`.
- **Sources (build side only), 28.7 M tokens, 95,434 distinct ids:**

| Domain | Weight (`mix15`) | Tokens | Sources (license, revision) |
|---|---:|---:|---|
| chat_en | .306 | 5.14 M | openai/mrcr (MIT, `f4c69fae`), google/IFEval (Apache-2.0, `966cd895`) |
| tech_en | .068 | 2.43 M | TIGER-Lab/MMLU-Pro test + validation (MIT, `b189ec76`) |
| code_py | .1275 | 4.22 M | evalplus/mbppplus (Apache-2.0, `b2d74c91`), CPython 3.13.15 `Lib/*.py` (PSF-2.0) |
| code_js | .051 | 2.68 M | 121 npm packages, permissive licenses only |
| code_cpp | .0255 | 0.73 M | MLX 0.32.5 headers (MIT) |
| code_rust | .0255 | 3.38 M | 24 crates.io crates (MIT/Apache-2.0) |
| code_sh | .017 | 0.10 M | Homebrew (BSD-2-Clause), npm shell files |
| math | .1275 | 3.77 M | openai/gsm8k train (MIT, `740312ad`), EleutherAI/hendrycks_math train (MIT, `21a56338`) |
| json | .0595 | 0.47 M | npm JSON files, crate `Cargo.toml` |
| multi | .0425 | 5.83 M | openai/MMMLU test, **even rows only**, 12 languages (MIT, `325a01dc`) |
| onpolicy | .15 | 22,358 | Inkling-2-Mini Base outputs on 86 build-side prompts (Apache-2.0 model) |

- **Local source hashes:** `corpus_local_sources.json` lists path and sha256 for every local code file offered to the build (CPython 153, MLX headers 248, npm 3,404, crates 1,228, Homebrew 44; npm and crates include files that de-duplication or the character budget then skipped). A re-count from these files gives the same per-domain token totals as `corpus_counts.npz` (10/10 domains identical).
- **Excluded from the build:** Exp 14 `teacher_cache` and its prompts, the Exp 14 12 held-out prompts, the Exp 11 4 benchmark prompts and all Exp 11 outputs, gsm8k test, HumanEval+, MATH-500, MMMLU odd rows, wikitext (CC BY-SA), and LookAtMyQuant `shortlist_freq_32k.npy`.
- **Score:** `score(t) = Σ_d w_d · count_d(t) / N_d`. Pinned ids come first: ids < 256, ids ≥ 199,998, and ASCII digit/whitespace/punctuation-only tokens (1,688 ids).
- **Weight choice:** three configurations were declared before evaluation (`f1_f2_preregistration.json`). The dev split (40 base-model generations on build-side prompts) chose `mix15` (dev merged coverage at 32k: public 98.937%, mix15 99.113%, mix30 99.113%; tie goes to the lower on-policy weight).
- **Leakage audit (13-token windows, v2):** S1 0.18% (number lists only, all in generated text), S2 1.38% (float lists and generic code), S3 4.77% (MMMLU option layout and shared passage stems, all in prompts, 0 in generated text). Every match is listed in `shortlist_offline_eval.json`. v1 also hashed on-policy prompts; their chat template matched every eval prompt, so v1 is marked superseded.

## 5. Gate F1 — coverage on three sealed sets

Evidence: `shortlist_offline_eval.json`, `f1_stock_reproduction.json`.

- The stock numbers of the audit reproduce exactly: on S1, stock 65k gives 98.364% static and 98.578% with all prompt tokens.
- "Merged" emulates `prepare_frspec_prompt` exactly: prompt extras sorted and capped at 2,048, and the full head when more than 5% of the prompt ids are non-ASCII.

| Set (generated tokens) | Measure | stock 65k | stock 49k | empirical 32k | **empirical 49k** |
|---|---|---:|---:|---:|---:|
| S1 Exp 14 teacher cache (206,451) | static | 98.364% | 96.277% | 98.562% | **99.320%** |
| | merged | 98.581% | 97.069% | 98.756% | **99.394%** |
| S2 code+math (19,648) | static | 98.875% | 97.873% | 98.738% | **99.343%** |
| | merged | 99.114% | 98.575% | 99.354% | **99.695%** |
| S2 code alone | static | 99.174% | — | 98.645% | **99.413%** |
| | merged | 99.372% | — | 99.273% | **99.711%** |
| S3 multilingual (3,569) | merged | 91.762% | 90.698% | 93.500% | **95.909%** |

- S2 = Exp 11 tier-4 code/math/JSON outputs + Exp 11 v3 code replay + 32 fresh held-out generations (HumanEval+, MATH-500, gsm8k test, 8 new C++/JS/TS/Rust/Bash prompts). S3 = 24 MMMLU odd-row prompts in 12 languages + 6 ASCII prompts that ask for non-ASCII answers.
- **Amendment (`f1_f2_f3_amendment.json`, written after the sealed results, before F2):** the pre-registered clause "the fallback fires on every native prompt" failed for every list, the live list included (14/24), because it tests the runtime rule. It was replaced with "fallback decisions are identical between stock and candidate". Code alone became binding for F1 and F2. On the wired branch, `prepare_frspec_prompt` gives identical decisions for all 30 S3 prompts and all three lists (14 fall back in each).
- **Verdict:** 32,768 fails (S2 static and code alone). 49,152 passes all checks of the amended rule.
- **Known shortfall (not gated):** on the 4 JSON-output spans of S2 (698 tokens), empirical 49k covers less than stock 65k: static 98.997% vs 99.427% (7 vs 4 missed tokens), merged 99.570% vs 99.713% (3 vs 2 missed tokens). On the same spans, F2 favours 49k (76.33% vs 72.01% exact top-16 match).

## 6. Gate F2 — real drafter top-16 candidate agreement on the GPU

Evidence: `f2-s1-base.json`, `f2-s1-uncensored.json`, `f2-gens-base.json`, `f2_replay_validation.json`, `shortlist_offline_eval.json` (`F2`).

- **Method:** `MLX_DSPARK_FRSPEC=0`, so `_lattice` is the stock full-head path. One greedy-chain replay per span gives the drafter hidden rows; every head is scored on the same rows. S1 used the stored target taps of each target; S2 and S3 used a tapped prefill on Base.
- **Size:** 384,779 rows (S1 Base), 120,292 rows (S1 Uncensored), 38,108 rows (S2 + S3).
- **Numerics:** sub-head logits equal the full-head logits at every shared id (S1: 3,450 + 1,071 checks, S2/S3: 298 checks per list; max difference 0.0). Prompt-extra logits use `mx.quantized_matmul` and differ by at most 7.6e-6; they caused no set mismatch. Every mismatch is a true shortlist miss.
- **Replay validation:** with prompt-only taps, the replay's first anchor equals the real `dflash_generate` first `_lattice` call exactly (6/6 prompts, 7/7 rows, 16/16 ids).

| Exact top-16 match vs full head | stock 65k | stock 49k | empirical 32k | **empirical 49k** |
|---|---:|---:|---:|---:|
| S1 chat, both targets | 76.60% | — | 87.73% | **92.68%** |
| S1 Base / Uncensored | 75.93% / 78.73% | — | 87.60% / 88.13% | **92.76% / 92.40%** |
| S2 code+math | 82.30% | 70.11% | 81.85% | **88.29%** |
| S2 code alone | 83.46% | 70.20% | 81.63% | **88.72%** |
| S2 math | 80.96% | 70.79% | 83.31% | **88.50%** |
| S3 multilingual | 69.48% | 63.89% | 65.46% | **72.88%** |
| S3 ASCII prompt, non-ASCII answer | 0.00% | 0.00% | 10.48% | **19.81%** |

- **Verdict:** 32,768 fails (code alone and code+math). 49,152 passes on chat, code+math and code alone. **Winner: 49,152.**

## 7. Gate F3 — paired GPU benchmark

Evidence: `shortlist_paired_eval.json`, `f3-*.json`, `f3-inproc-base.json`, `f3-greedy-tie-audit-*.json`, `lattice_microbench.json`.

**Verdict: NOT MET.** The throughput parts pass. The pre-registered losslessness part (0 greedy mismatches) fails: 9 of 24 greedy units differ between the arms.

### 7.1 Design (amended before any F3 data, `f1_f2_f3_amendment.json`)

- **Arms:** A = `exp15f-hardening` (stock FR-Spec 65,536, list `f473cac2…`); B = `exp15f-shortlist` (empirical 49,152, list `d5478bb3…`). Both arms ran from the same staging worktree; the branch was switched between passes and recorded clean in every pass.
- **Branch ABBA:** one discarded warm-up pass per target, then Base 2 blocks (A B B A) and Uncensored 1 block. Units: Exp 11 anchor suite T=1 (3 seeds), the 12 Exp 14 held-out prompts at T=0, and held-out prompts at T=1 (seed 137); 256 tokens each.
- **In-process run:** one process on `exp15f-shortlist` holds both FR-Spec states and alternates them per generation, S E E S per unit, 3 blocks on Base. Precondition met: the stock state has list `f473cac2…` and reproduces the hardening-branch greedy tokens (12/12).
- **Statistic:** one pooled gain per block; 95% t-interval over blocks. A bootstrap over units was rejected because it gave intervals that exclude zero on bit-identical G1 work.

### 7.2 Throughput

| Measurement | Blocks (gain per block) | Mean | 95% interval | Rule |
|---|---|---:|---|---|
| In-process (decisive; Base only) | +1.89%, +1.59%, +1.75% | **+1.74%** | [+1.37, +2.11] | ≥ +0.5% and lower end > 0: **PASS** |
| Branch ABBA | Base +1.96%, +1.74%; Uncensored +1.51% | **+1.74%** | [+1.17, +2.30] | mean ≥ 0, no suite < −1%: **PASS** |
| Null calibration (same statistic on G1 blocks) | +0.26%, −0.38%, +0.38% | +0.09% | includes 0 | statistic is calibrated |
| In-process A/A (stock vs stock; empirical vs empirical) | — | −0.06% / +0.07% | both include 0 | — |

Branch ABBA by suite (pooled over blocks):

| Suite | Base gain | Base accept (A→B) | Uncensored gain | Uncensored accept (A→B) |
|---|---:|---|---:|---|
| Exp 11 anchor, T=0 | −0.55% | 3.894 → 3.864 | +1.63% | 3.821 → 3.850 |
| Exp 11 anchor, T=1 | −0.60% | 3.507 → 3.429 | +0.43% | 3.160 → 3.190 |
| Exp 14 direct + external, T=0 | +2.97% | 2.717 → 2.808 | −0.17% | 2.719 → 2.688 |
| Exp 14 direct + external, T=1 | +5.37% | 2.423 → 2.542 | +3.85% | 2.390 → 2.475 |
| Exp 14 held-out (12), T=0 | +1.93% | 3.044 → 3.110 | +0.35% | 3.025 → 3.006 |
| Exp 14 held-out, T=1 | +1.81% | 3.001 → 3.024 | +2.65% | 2.614 → 2.683 |

- **Where the gain comes from:** mostly acceptance on open chat (better top-16 candidates, section 6), plus a smaller head. In-process pooled: +0.038 accepted tokens per round and −0.16 ms per round.
- **Code anchor suite (Base):** negative in all three measurements (−0.55% T=0, −0.60% T=1; in-process T=1 −0.91%). All are inside the −1% limit that was applied for "no suite regression". This is **unresolved, not a proven regression**: on bit-identical work, G1 gave −0.73% for the same suite.
  - Per prompt at T=0 (branch ABBA): `long_code` +3.17% (accept 3.938 → 4.063), `math_reasoning` −0.42% (5.120 → 5.120), `short_code` −1.97% (3.879 → 3.765), `chat_prose` −2.61% (3.122 → 3.048). `short_code` diverges at token 182, so its last 74 tokens are different text in each arm.
  - Per (prompt, seed) at T=1 the deltas range from −12.0% to +9.4%, because each arm samples a different text.
- **Unit-level statistics:** `shortlist_paired_eval.json` also keeps the per-unit paired deltas and unit-bootstrap 95% CIs, as the task asked. They understate pass-level noise (they excluded zero on bit-identical G1 work), so the decision uses the block intervals above.
- **Isolated `select_lattice` latency** (one process, fixed 2,047-row window, arms rotated per call, 400 calls each): stock 65k 5.75 ms median; empirical 49k paired median −0.19 ms (IQR −0.46 to +0.06); empirical 32k −0.35 ms; full 200k head +1.08 ms.

### 7.3 Greedy (T=0) identity and tie audit

- Greedy tokens differ in **4/12 Base** and **5/12 Uncensored** units. The in-process run shows the same 4 Base units. Every arm is deterministic across its own passes.
- Cause: the shortlist changes the drafted tokens, so the verify tree and the D-Cut row mask change. The target's verify numerics then differ slightly, and a near-tied argmax flips. Runtime-neutral changes with identical drafts stay bit-identical (G1).
- Tie audit (method and criterion of Exp 14 `greedy_audit.py`: each live verifier picks its own argmax, and the peer token lies within one bf16 ULP):

| Target | Unit | Token index | Stock token / empirical token | Gap in stock replay (ULP) | Gap in empirical replay (ULP) | Verified tie |
|---|---|---:|---|---:|---:|---|
| Base | anchor/short_code | 182 | ` key` / ` mapping` | 0.72 | 0.11 | yes |
| Base | direct/chat_memo | 117 | `ation` / `y` | 0.70 | 0.46 | yes |
| Base | external/cold_glass | 64 | ` gent` / ` ` | 0.76 | 0.13 | yes |
| Base | external/neighbour | 121 | ` bother` / ` ` | 0.77 | 0.21 | yes |
| Uncensored | anchor/chat_prose | 214 | `~` / `e` | 0.13 | 0.12 | yes |
| Uncensored | anchor/long_code | 172 | ` by` / ` average` | 0.89 | 0.73 | yes |
| Uncensored | direct/chat_compare | 54 | ` modified` / ` accessed` | 0.04 | 0.02 | yes |
| Uncensored | direct/chat_memo | 163 | ` Higher` / ` Add` | **1.88** | 0.11 | **no** |
| Uncensored | direct/chat_tcp | 164 | ` ` / ` loss` | **1.97** | **1.72** | **no** |

- In all 9 cases, both replays reproduce their arm's tokens, and each live verifier selects its own argmax. Seven divergences are within one bf16 ULP (0.125 at logits near 26). Two late divergences (tokens 163 and 164) are within two ULP. They fail the Exp 14 criterion as written.
- The Base `short_code` divergence is at token 182, the same index as the Exp 11 v2/v3 divergence (` key` vs ` mapping`).

### 7.4 Full-head control (informs the reviewer; does not change F3)

Evidence: `fullhead_control_intent.json` (written before the run), `fullhead-control-{base,uncensored}.json`.

- Live stock FR-Spec 65k vs the full 200,058-row head (`MLX_DSPARK_FRSPEC=0`), 12 held-out prompts per target, T=0, in one process on `exp15f-shortlist`. The stock arm reproduces the G1 hardening tokens (12/12 per target).
- **The live configuration is not greedy-identical to the full head either:** 4/12 Base units and 3/12 Uncensored units differ.

| Target | Unit | Token index | Stock token / full-head token | Gap stock (ULP) | Gap full (ULP) | Same divergence as stock vs empirical |
|---|---|---:|---|---:|---:|---|
| Base | anchor/short_code | 182 | ` key` / ` mapping` | 0.72 | 0.11 | yes, same token pair |
| Base | direct/chat_memo | 117 | `ation` / `y` | 0.70 | 0.46 | yes |
| Base | external/neighbour | 121 | ` bother` / ` ` | 0.77 | 0.21 | yes |
| Base | external/cold_glass | 64 | ` gent` / ` ` | 0.76 | 0.13 | yes |
| Uncensored | anchor/long_code | 172 | ` by` / ` average` | 0.89 | 0.39 | yes |
| Uncensored | direct/chat_memo | 163 | ` Higher` / ` Add` | **1.88** | 0.11 | yes |
| Uncensored | direct/chat_compare | 54 | ` modified` / ` accessed` | 0.04 | 0.02 | yes |

- At all 7 positions, the full head picks the same token as the empirical 49k list. The empirical list differs from the stock list in 2 more Uncensored units (`chat_prose`, `chat_tcp`).
- The 1.88-ULP divergence at Uncensored `chat_memo` token 163 also occurs between the live list and the full head. The current production configuration therefore already fails a one-ULP rule against the full head.

### 7.5 Decision

| Rule part (amended, pre-registered) | Result |
|---|---|
| (a) 0 greedy token mismatches between arms | **FAIL** (9/24 units; 7 one-ULP ties, 2 two-ULP ties) |
| (b) in-process mean ≥ +0.5%, interval lower end > 0 | PASS (+1.74%, [+1.37, +2.11]) |
| (c) branch ABBA mean ≥ 0, no suite < −1.0% | PASS (+1.74%; worst suite −0.60%) |
| **F3** | **NOT MET** |

## 8. Recommendations and open decisions

1. **Promote the hardening bundle** (`exp15f-hardening`) after the critic audit. G0 and G1 pass, and its greedy output is bit-identical.
   - Wording note: the `exp15f-shortlist` commit message and `src/mlx_dspark/data/README.md` say "Lossless". That word has the repository's exact-arithmetic meaning (the target verifies every draft). Section 7.3 qualifies it: greedy output is not bit-identical between shortlists. The commit was not amended, so its SHA and patch 06 stay verified.
2. **Do not promote `exp15f-shortlist` under the current gate.** F3 fails its losslessness clause. Two decisions belong to the reviewer and the user:
   - Whether drafter-side changes can satisfy a strict "0 greedy mismatches" rule at all on this stack. Any change of the drafted tokens changes the verify numerics; Exp 11 (v2 vs v3) and Exp 14 showed the same class.
   - Whether to accept a tie criterion instead. The Exp 14 criterion (one bf16 ULP) fails here for 2 of 9 cases. A two-ULP bound would cover all 9, but that bound is **fitted to the observed maximum (1.97 ULP)**, so it is not a neutral option. Both cases that exceed one ULP came late (tokens 163 and 164), which suggests that drift grows with output length; a fixed bound may not hold for longer outputs.
3. The full-head control (section 7.4) measures how often the **live** configuration already differs from the full head. Use it as the reference when the reviewer sets a losslessness rule for drafter-side changes.
4. The empirical 49k list mainly fixes candidate quality: the live 65k list misses a full-head top-16 candidate in about 24% of chat drafting rows, and on ASCII prompts with non-ASCII answers it never matches (0%).

## 9. Isolation and contamination record

- `mlx-dspark` `main` stayed at `fcc1d889d124d5c1f5036bfa963dd7adf3308eae` with an empty status at every preflight and postflight. No commit, push or edit happened in `TPSExperiments` git history or in the live checkout.
- The venv was not changed: `find -newer preflight-g0-pytest.json` finds 0 files in `~/.local/share/inkling-mlx/venv`, and 0 files in the live `mlx-dspark` checkout outside `.git`. pytest ran from `/tmp/exp15f-pytest` (removed at the end).
- `~/.cache/mlx_dspark/calibration.json` and `~/.local/share/inkling-mlx/upgrade-state.json` kept their sha256 in every phase (workers read a run-local calibration copy).
- The live server received one `GET /health` idle check per GPU phase (always 0 active, 0 queued). `server.log` did not grow during any timed phase. It grew once, during the untimed generation pass (18:08 UTC): `memory guard: pressure WARN — freed 0.00 GB (prefix cache: rungs dropped (deepest 2 kept), slots kept)`. The server did not restart: the live PID was 80350 in all 10 preflight records (17:44 to 19:48 UTC).
- Swap use was 12.05 GB of 13.31 GB in every sample from the generation pass onward (it was first sampled after that pass's memory-guard line; earlier phases did not sample swap). All GPU phases ran on AC power with no thermal warning.
- The in-process run (section 7.2) has no `hw_telemetry` trace and no in-run host samples, only preflight and postflight records. The branch ABBA has both.
- The literal sync `--check` ran `git fetch upstream` twice (G0 on each branch); `refs/remotes/upstream/main` stayed at `70dd076`.
- Run folder size: 113 MB, mostly the pinned MMMLU downloads in `sources/`. Consider an ignore rule before any commit.

## 10. File index (this run folder)

| File | Content |
|---|---|
| `hardening_gates.json` | G0 and G1 evidence and verdicts |
| `shortlist_offline_eval.json` | F1 (literal and amended), F2, leakage audit, winner |
| `shortlist_paired_eval.json` | F3: branch ABBA, in-process, null calibration, micro-benchmark, tie audit, decision |
| `f1_f2_preregistration.json`, `g1_confirmation_rule.json`, `f1_f2_f3_amendment.json` | Decision rules, each written before the data it governs (the F1 amendment after the sealed F1 results, as stated in it) |
| `corpus_manifest.json`, `corpus_counts.npz`, `tokenizer_check.json`, `corpus_local_sources.json` | Build corpus provenance, licenses, hashes (datasets and local files), per-domain counts |
| `f3-greedy-tie-audit-*.json`, `fullhead_control_intent.json`, `fullhead-control-*.json` | Greedy divergence audit (stock vs empirical) and the full-head control |
| `lattice_microbench.json`, `package_build_check.json`, `f2_replay_validation.json` | `select_lattice` latency and fallback identity; sdist/wheel contents; F2 replay validation |
| `gen_prompts.json`, `gen_outputs.json` | Generation-pass prompts and outputs (build, dev, held-out splits) |
| `shortlists/` | Stock lists, empirical rankings, `is_ascii.npy` |
| `sources/` | Pinned downloads (MMMLU, hendrycks_math) with their cards |
| `g0-*`, `g1-*`, `g1b2-*`, `f2-*`, `f3-*`, `preflight-*`, `postflight-*`, `*-hardware.jsonl`, `*-runtime.json`, `*-worker.log` | Raw evidence |

Scripts: `experiments/15-upstream-and-drafter-audit/scripts/` (`exp15f_common.py`, `g0_gate.py`, `bench_worker.py`, `bench_run.py`, `paired_analysis.py`, `shortlist_corpus.py`, `gen_prompts.py`, `gen_worker.py`, `shortlist_eval.py`, `f2_worker.py`, `f2_validate.py`, `build_frspec_table.py`, `frspec_states.py`, `lattice_microbench.py`, `inproc_worker.py`, `tie_audit.py`, `fullhead_control.py`, `f3_analysis.py`, `corpus_audit.py`, `engine_stack.py`).
