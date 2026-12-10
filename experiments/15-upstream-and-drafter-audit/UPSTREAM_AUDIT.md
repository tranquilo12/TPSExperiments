# Experiment 15 — Upstream and Drafter Audit (Inkling-2-Mini / mlx-dspark)

- **Date:** 2026-12-10
- **Locked engine:** `mlx-dspark` `fcc1d889d124d5c1f5036bfa963dd7adf3308eae` (Turbo v3 `qvgo8` + MegaMoE v3 + D-Cut + FR-Spec + MLXMonitor). `git -C mlx-dspark status --short` was empty before and after this audit.
- **Hardware context:** Apple M3 Max (`g15`), `verify_tree` floor `34.25 ms` at `W=8` (Exp 12: MegaMoE `21.24 ms` = 62.0%, dense projections `4.41 ms` = 12.9%, short convs + attention core `3.67 ms` = 10.7%).
- **Isolation:** No edit, commit, or fetch in `mlx-dspark/`. No change to `~/.local/share/inkling-mlx/venv`. No GPU inference or benchmark. Tests ran on the MLX CPU device in a scratch clone. The live servers received one read-only `GET /health` on `:18129`. The LaunchAgent plist was read only.
- **Deliverables:** this report, five patches in [`patches/`](patches/), and evidence files in [`evidence/`](evidence/).

---

## Summary

1. **No audited upstream change gives a measurable decode TPS gain on our locked stack.** The audited set is the named `mlx-dspark` commits and PRs, the active forks, the 7 named mlx-vlm commits, and 8 of the 95 `mlx` `main` commits. Each one either has no effect on the Inkling `W=8` path or is still unreleased. The safe work is bookkeeping and protection against future breaks.
2. **A hard break is waiting in `mlx-lm` `main`.** The "New models layout" change (`ml-explore/mlx-lm#2082`) moves `initialize_rope`, `create_causal_mask`, and `qwen3.MLP`. Unpatched `fcc1d88` then fails at `import mlx_dspark.dflash_model`, so every DFlash head stops loading. Patch 03 fixes this with no behavior change on `mlx-lm 0.32.2` (verified).
3. **`2ebe3ed` is byte-identical in `fcc1d88` for all three runtime files.** The sync tool flags it because `fcc1d88` carries it without an `Upstream-Commit:` trailer. Patch 01 records such commits as `SUBSUMED`. The only remaining difference is one line in `tests/test_multirow_attn.py`, and that line is exactly the test hunk of `6793828`.
4. **`6793828` is bit-identical for Inkling.** For every head of at least 4096 rows (target head, FR-Spec 49k/65k), the launch plan does not change: 480 plans compared at `n >= 4096`, 0 changed. Over all 768 plans, the 216 changed plans are all at `n < 4096`. Patch 02 is the verbatim upstream commit.
5. **The RedHatAI DFlash2 drafter is compatible in principle, but its published acceptance is lower.** Capture semantics match ours exactly. Three real differences need loader support: `sample_from_anchor`, a bidirectional block, and the **raw** target embedding (not `embed_norm ∘ embed_tokens`). Patch 04 adds a default-off shim. Model-card acceptance is 2.3% to 16.3% lower than `incoai` on the five shared benchmarks (different harnesses).
6. **An empirical shortlist beats our FR-Spec ranking on the Exp 14 template corpus.** On its 206,451 generated tokens, LookAtMyQuant's 32k frequency list covers 98.95%. Our live 65k FR-Spec list covers 98.36%. This makes an empirical FR-Spec shortlist the best gated experiment in this audit.
7. **The `aibilitystudio-bot` prefill skip is safe and bit-exact, but it never fires on the live server.** The server always uses the prefix cache (`--prefix-cache-rungs 2048`), which disables the fast path. Patch 05 is optional.
8. **Any `mlx` `main` build needs a native rebuild.** `mlx` `main` changes the layout of `array::ArrayDesc` and `metal::CommandEncoder`. `_inkling_turbo_moe` must be rebuilt against the exact headers. The `Primitive` base class is unchanged, so `bridge.cpp` needs no source change.

The ranked priority table and the verification gates are at the end of this report, in [section 9](#9-ranked-priority-table) and [section 10](#10-verification-gates).

---

## 1. Sources and method

All findings come from primary sources at pinned revisions. The table gives each source.

| Source | Revision | Use |
|---|---|---|
| `ARahim3/mlx-dspark` | `main` = `70dd076` (`v0.21.4`), unchanged since the last sync | Commit and blob comparison against `fcc1d88` |
| `aibilitystudio-bot/mlx-dspark` | `main` = `e3b7928` (`70dd076` + `f98207c` + `e3b7928`) | Prefill-skip audit |
| `ARahim3/mlx-dspark` PR `#39` | head `add57d2`, state `OPEN`, `mergeable: CONFLICTING` | PR audit |
| `vllm-project/speculators` | `origin/main` `d8bf082`; RedHatAI training base `9a74c67` is an ancestor | DFlash2 model, config, masks, losses |
| `vllm-project/vllm` | `main` (2026-12-10) | Inkling2 capture code, DFlash2 drafter, embedding sharing |
| `RedHatAI/Inkling-2-Mini-speculator.dflash2` | `c7850bd1d133a5cf04af153df9c631ced4a838ee` | `config.json`, `config.py`, `README.md`, 3 eval CSVs, safetensors header (byte range only) |
| `incoai/Inkling-2-Mini-DFlash2` | `4f9088ea` (local Hugging Face cache) | Config, header, SGLang patch, model card |
| `Blaizzy/mlx-vlm` | `v0.8.1` (installed, blob-identical), `v0.8.4`, `main` `b62c1b58` | Diffs of the 7 named commits |
| `ml-explore/mlx` | `v0.32.5` (installed) .. `main` (95 commits) | Diffs of the 8 named PRs, headers for ABI |
| `ml-explore/mlx-lm` | `v0.32.2` (installed) .. `main` `3c5fda5` (26 commits) | Layout change `#2082` |
| `minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter` | `30f34e6` | 2DSD card and config |
| `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter` | `066145a` | `shortlist_freq_32k.npy` |

Patches were built and tested in a scratch worktree at `fcc1d88`. Tests used the installed venv interpreter with `PYTHONDONTWRITEBYTECODE=1`, the MLX CPU device, and `pytest` from a separate scratch folder. The full log is in [`evidence/verification_log.md`](evidence/verification_log.md).

---

## 2. Surface A — `ARahim3/mlx-dspark`, PR `#39`, and forks

### 2.1 `2ebe3ed` is already in `fcc1d88`

Result: the three runtime files of `2ebe3ed` are byte-identical in `fcc1d88`. The sync tool flags the commit for a bookkeeping reason only.

| File | Blob at `2ebe3ed` | Blob at `fcc1d88` | Same |
|---|---|---|---|
| `src/mlx_dspark/calibrate.py` | `15cd950a` | `15cd950a` | yes |
| `src/mlx_dspark/multirow_attn.py` | `9b181a62` | `9b181a62` | yes |
| `src/mlx_dspark/sdpa_split.py` | `f7775fb9` | `f7775fb9` | yes |
| `tests/test_sdpa_split.py` | `70a0be1c` | `70a0be1c` | yes |
| `tests/test_multirow_attn.py` | `d65c2567` | `93107cea` | 1 line |

- The one-line test difference is exactly the `tests/test_multirow_attn.py` hunk of `6793828`. `fcc1d88` applied the `2ebe3ed` diff to a tree without `6793828`.
- Root cause: `already_imported_shas()` reads only `Upstream-Commit:` trailers. `fcc1d88` (`local(turbo-v3): lock ...`) carries the blobs with no trailer. `classify_commit()` then returns `SKIP_HOTPATH`, because `multirow_attn.py` is a protected file. The `SKIP_EMPTY` check never runs for hot-path commits.

**Fix (patch 01, recommended).** [`01-selective-sync-record-subsumed-upstream-commits.patch`](patches/01-selective-sync-record-subsumed-upstream-commits.patch) adds `runtime_subsumed()`. Before classification, it compares each runtime blob of a pending commit with the worktree `HEAD`. If all runtime blobs are identical, the commit gets the status `SUBSUMED`. The state file then moves it from `skipped` to `applied` with `"subsumed": true`. Non-runtime files (tests, docs) are not compared and are not imported. The `reason` string names them, so that a reviewer can examine them (for `2ebe3ed`: `tests/test_multirow_attn.py`).

- Verified: `tests/test_selective_sync.py` passes 9/9 (8 existing tests and 1 new end-to-end test).
- Verified on the real history: `runtime_subsumed()` is `True` for `2ebe3ed` only. It is `False` for `6793828`, `b0f0210`, and the docs-only commits.

**Alternative with no code change (one time).** Add an empty commit with the trailer, and remove the `2ebe3ed` entry from `~/.local/share/inkling-mlx/upgrade-state.json` `"skipped"`:

```bash
git -C mlx-dspark commit --allow-empty \
  -m "upstream(2ebe3ed): Per-width multi-row attention thresholds (content already in fcc1d88)" \
  -m "Upstream-Commit: 2ebe3eda642c55e284dfe43c1110c09de2854b51"
```

Patch 01 is better, because it also prevents the next case of this kind.

### 2.2 `6793828` — head launch ceiling (`s_max`), bit-identical for Inkling

Upstream fix: `quantized_head_rows()` now asks `skinny_qmm.plan(..., s_max=8)`. A narrow head then cannot request 32 simdgroups (1,024 threads), which some GPUs refuse. `tests/conftest.py` adds an opt-in ceiling harness (`MLX_DSPARK_TEST_THREADGROUP_CEILING`), and two tests skip refused geometries.

- `geometry()` already returns `S=8` for any `n >= 4096`. Thus `s_max=8` changes nothing for Inkling heads.
- Measured: `plan()` with and without `s_max=8` for `n` in {201024, 200058, 65536, 49152, 4096, 2048, 1024, 512}, rows 5..16, bits {4, 8}, and `s_cap` in {32, 16, 14, 8}. Result: 768 plans, 552 identical and 216 changed. All 216 changes are at `n < 4096`. At `n >= 4096`, 480 of 480 plans are identical. The live FR-Spec shortlist is `65536` rows (`/health` `frspec_v`).
- No other caller of `skinny_qmm.plan()` exists in `src/`.
- After the patch, all five touched files are byte-identical to upstream `70dd076`. Future merges in `inkling_kernels.py` and `skinny_qmm.py` become simpler.

**Recommendation:** import it. [`02-upstream-6793828-head-launch-threadgroup-ceiling.patch`](patches/02-upstream-6793828-head-launch-threadgroup-ceiling.patch) is the verbatim `git format-patch` output. The better route is the sync tool, because it adds the `Upstream-Commit:` trailer and runs the health gate:

```bash
python3 mlx-dspark/scripts/selective_upstream_sync.py --check --allow-commit 6793828
python3 mlx-dspark/scripts/selective_upstream_sync.py --apply --allow-commit 6793828   # restarts local.inkling-mlx
```

### 2.3 `b0f0210` — Hadamard 2-bit packs (skip)

- It adds `hadamard_pack.py` for PrismML Ternary-Bonsai 2.5 (Qwen3.8-27B). It does nothing for Inkling.
- The `dflash_model.py` hunk is a `hasattr(src, "dense_rows")` guard. Inkling heads have no `dense_rows`, so the guard is inert.
- The `load.py` hunk does not apply to `fcc1d88`. It conflicts with the local `on_progress` loader hook.
- **Recommendation:** skip. Revisit only if a Ternary-Bonsai target becomes a goal.

### 2.4 PR `#39` — measured threadgroup ceiling (skip)

- State: open, `mergeable: CONFLICTING`. Files: `skinny_qmm.py` (+88/−4), `multirow_attn.py` (+7/−1), a new test.
- The owner fixed the same M1/M2 failure differently: `v0.20.3` (`set_s_cap()` step-down at calibration) and `6793828`. Both are in or proposed for our tree.
- The PR hard-codes `multirow_attn.MAX_SG = 14`. On M3 Max, 32 simdgroups launch, so the PR would shrink the multi-row attention threadgroups for no gain.
- **Recommendation:** skip. The PR is superseded.

### 2.5 `aibilitystudio-bot` `f98207c` + `e3b7928` — sliding-window prefill skip

What it does: on a cold prompt with an all-sliding drafter, `dflash_generate` skips the hidden-state tap on whole 512-row chunks that end before the drafter window (`keep_ctx = sliding_window - 1 = 2047`). It presets `trimmed["dropped"]` to the skipped rows.

**Safety and bit-exactness: confirmed.**

| Check | Result | Evidence |
|---|---|---|
| KV and conv caches | Identical | `Target.prefill(tap=None)` calls `lm.model(..., capture_layer_ids=None)`. Captures are references plus one concat, so the cache math is the same. |
| Drafter rope positions | Identical | Preset `S = floor((n - keep)/512)*512`, then `_Acc` trims `n - S - keep`. The total is `n - keep`, the old count. |
| First-draft context rows | Identical | The chunks that hold the last `keep` rows are always tapped. |
| Equivalence test, `n` = 100, 2047, 2048, 2559, 2560, 4096, 8191, 16384, 32768 | Pass | New test in patch 05: same `pending_ctx`, same cache offsets, fewer tapped rows. |
| Fork tests (`e3b7928`) on our tree | Pass | 81 passed on CPU with the prefix, context-window, DFlash2, and sampled-round suites. |
| Turbo v3 hooks | Not affected | Turbo replaces attention and layer classes. The capture loop stays in `inkling_fused._model_call` or stock mlx-vlm. |
| Batched path (`inkling_batch`) | Not affected | It has its own prefill code. |

**Why it does not help the live server.**

- The fast path needs `ctx_caches is None` and `on_prefill is None`.
- The LaunchAgent runs `serve --mode dflash --prefix-cache-rungs 2048` with the prefix cache on. `PrefixCache.acquire()` always returns a `DFlashCtxWindow`, and `wants_checkpoint()` sets `on_prefill`. So T3 and T3-Voice requests always take the old path.
- Where it fires (CLI, warmup, race, `--no-prefix-cache`), it saves the concat of 4 tapped states per skipped chunk (4 x 512 x 2304 bf16 = 9.4 MB). Estimate: less than 5 ms on a 32k cold prefill of about 94 s. This was not measured on the GPU.

**Recommendation:** skip for the locked stack. [`05-optional-fork-sliding-window-prefill-skip.patch`](patches/05-optional-fork-sliding-window-prefill-skip.patch) is ready if upstream adopts it. It excludes `FORK.md` and the Nemotron converter.

### 2.6 Learning from Surface A: unused drafter projections at rung marks

- With `--prefix-cache-rungs 2048`, `_mark()` runs `drafter.project_ctx()` over up to 2047 rows at each interior rung.
- `PrefixCache.rung()` stores only non-trimmable target-cache states. It does not store the drafter window. The window is rebuilt at the stable checkpoint.
- Estimate: about 87 GFLOP per rung mark (`2 x 2047 x 9216 x 2304`), so about 10 ms. A 32k cold prompt has 15 rung marks, so about 0.15 s of about 94 s (0.15%).
- This is a low-priority prefill item. It does not change decode TPS. A fix needs the server to tell `_mark()` which marks need the window.

---

### 2.7 Active forks

- `ARahim3/mlx-dspark` has 71 forks (GitHub API, 2026-12-10). Five forks were pushed after 2026-11-24: `aibilitystudio-bot`, `tranquilo12` (ours), `quang-Ivan`, `maxmilneaus`, and `miskakaskinen`.
- `quang-Ivan:main`, `maxmilneaus:main`, and `miskakaskinen:main` are 0 commits ahead of upstream `main` (11 behind).
- `aibilitystudio-bot:main` is 2 commits ahead (`f98207c`, `e3b7928`). Section 2.5 audits them.
- `quang-Ivan:feat/m5-multirow-attn` is 1 commit ahead (`cb89361`, multi-row attention for M5 `g17`). It is closed PR `#47`. The owner reworked it into `2ebe3ed`, which `fcc1d88` already contains. Skip.

## 3. Surface B — `RedHatAI/Inkling-2-Mini-speculator.dflash2` and `vllm-project/speculators`

### 3.1 Facts side by side

| Property | `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea`) | `RedHatAI/...speculator.dflash2` (`c7850bd1`) |
|---|---|---|
| Packaging | z-lab: flat config + `dflash_config` | speculators: `transformer_layer_config` + top-level fields |
| Tensors / parameters | 81 / 494,983,424 | 51 / 385,819,392 (names are a subset of `incoai`) |
| Parameters without gather-only codebooks | 392,059,136 | 282,895,104 (−27.8%) |
| Layers / Q heads / KV heads / FFN | 5 / 32 / 8 / 6912 | 3 / 24 / 8 / 9216 |
| Capture ids | `target_layer_ids [5, 23, 41, 48]` | `aux_hidden_state_layer_ids [0, 41, 42, 47, 48]` |
| `fc.weight` | `[2304, 9216]` (4 taps) | `[2304, 11520]` (5 taps) |
| `mask_token_id` | 200056 (`<\|unused_200056\|>`) | 200058 (first padded row; `unpadded_vocab_size` = 200058) |
| `rope_theta` | 10000.0 | 1000000.0 |
| Window / block attention | `sliding_window 2048`, `is_causal: false` | `sliding_window 1024`, `sliding_window_non_causal: true` |
| Softcap | `final_logit_softcapping 30.0`, `after_correction` | none declared |
| Drafted rows | `logits_start = 1`: rows 1..7, 7 drafts | `sample_from_anchor: true`: rows 0..7, 8 drafts |
| Block embedding | `embed_norm ∘ embed_tokens` (its SGLang patch) | raw `embed_tokens` table (section 3.5) |
| Selector / conv | rank 256, top 16; conv 2 taps, group 16 | same |

Evidence: [`evidence/redhat_speculator_dflash2_config_c7850bd.json`](evidence/redhat_speculator_dflash2_config_c7850bd.json), [`evidence/drafter_tensor_layout_redhat_vs_incoai.json`](evidence/drafter_tensor_layout_redhat_vs_incoai.json).

### 3.2 (a) Capture ids `[0, 41, 42, 47, 48]` — semantics match ours

Result: capture id `i` means the same tensor in vLLM/speculators and in all of our capture paths. **No shift is necessary.**

- **Target geometry.** `thinkingmachines/Inkling-2-Mini` has 24 layers and `loop_config {core_start 6, core_end 18, num_passes 3}`. That gives 6 + 12 x 3 + 6 = 48 layer visits.
- **vLLM** (`vllm/models/inkling2/nvidia/loop.py`). For visit `i`, it appends `stack[num_blocks]`, the partial block that **enters** visit `i`. At a pass restart, the partial resets to the prelude state before the capture. It returns `[*aux_hidden_states, out]`, and `out` is the final AttnRes mix plus the final norm. The non-loop file states: "layer id num_hidden_layers stands for the final-norm output".
- **speculators** (`f40d297`, "Support layer captures for looped verifiers") validates ids in `[0, logical depth]`, which is `[0, 48]` for Inkling. Its z-lab converter adds 1 only because z-lab ids name a layer's output.
- **`inkling_fused._model_call`** (lines 1591–1620): `captures[visit] = x` before the visit, after the pass-restart reset. `captures[48] = normalized`.
- **Stock mlx-vlm `0.8.1` `TextModel.__call__`** (prefill chunks): the same code, with the comment "DSpark taps the partial block entering the layer". `captures[48] = normalized`.
- **Turbo v3** (`install_turbo_target`) replaces only the attention and decoder-layer classes. It does not replace the model-level capture loop. So prefill, `verify`, and `verify_tree` all capture ids 0 and 48 in the same way.
- Id 0 is `embed_norm(embed_tokens(x))` in both vLLM (`stack[0] = inputs_embeds`) and our code (`self.embed(inputs)`).

### 3.3 (b) `sample_from_anchor` — trace through our code

Result: the lattice and the grouped convolution already have the correct semantics. Only the first drafted row and the draft count must change.

- **speculators** (`components.py` `BlockLayout`): "With `sample_from_anchor`, slot k predicts source token p+k+1". `_build_targets()` reads verifier logits at `block_positions`, not `block_positions - 1`.
- **Predecessors.** With `sample_from_anchor`, `predecessor_ids()` returns the block tokens, so slot 0's predecessor is the anchor. Without it, the result is `[a, a, b, c, ...]`, so slot 1's predecessor is the anchor. In both cases, the first drafted slot conditions on the anchor.
- **Our `CandidateSelector.lattice`** gives lattice row 0 the anchor as predecessor, and row `s` the candidates of row `s-1`. With `logits_start = 0`, lattice row 0 is block row 0, which matches speculators.
- **`DFlashGroupedConv`** zero-pads tap 1 at block row 0. speculators `grouped_dynamic_conv()` masks `positions % block_size < tap`. These are the same. The backbone math does not depend on `sample_from_anchor`. Only the rows that are read change.
- **Hard-coded values that must change:** `dflash_model.py:899` (`logits_start=1`), `inkling_turbo.py:2291` (`_frspec_lattice`), `generate.py:772` (`kdraft = bs - 1`), `generate.py:1097/1170` (DFlash 1 calls), and `calibrate.py:1493` (`max_cap`).
- **Tree and D-Cut.** `device_tree_dcut()` and `device_sampled_tree()` work on any `[cap, K, K]` lattice. With the default `tree=0`, the tree width equals `cap`. Thus `cap = 8` verifies 9 rows (`W=9`). `cap = 7` keeps `W=8` and ignores the 8th draft.

### 3.4 (c) Softcap, window, rope, mask id, geometry

- **Softcap.** speculators' `CandidateSelector.score_candidates()` returns `unary + transition` with no cap. vLLM's DFlash2 candidate `LogitsProcessor` applies `soft_cap` only when `dflash_config.final_logit_softcapping` exists. Thus no softcap must be applied. Our `_softcap_after` is `False` when `final_logit_softcapping` is `None`. `draft_logits()` already gives the raw head logits before the softcap.
- **Window.** speculators `create_anchor_block_mask_mod()`: block row `i` sees base positions `> p + i - W` and `< p`, which is `W - 1 - i` context rows. Our `DFlashAttention._block_mask()` gives the same count. Our `keep_ctx` and `ctx_window_rows` become 1023.
- **Causality.** speculators uses `transformer_layer_config.is_causal` if it is set. If not, it uses `sliding_window is not None and not sliding_window_non_causal`. RedHatAI therefore uses a bidirectional block. Our default (`block_causal=None`) would make sliding layers causal, so the loader must set `is_causal: false`.
- **Rope.** `rope_theta = 1e6` comes from `transformer_layer_config.rope_parameters`. `load_dflash()` already reads `rope_parameters`. `max_position_embeddings 32768` has no effect on default rope.
- **Mask id 200058.** This is the first padded row of the target embedding (201,024 rows; 200,058 real tokens). The row exists in both tables. The drafter was trained on the verifier's own row, so the same row must be used.
- **Geometry.** The test spec of 51 tensors equals the published safetensors header (byte-range read).

### 3.5 New finding: the RedHatAI head expects the raw embedding table

- **speculators** `_load_verifier_weights()` copies the verifier's `embed_tokens.weight` into the drafter, a raw table with no `embed_norm`. `prepare_backbone_inputs()` embeds the block with that table.
- **vLLM** `maybe_share_target_embed()` shares `target_inner.embed_tokens`. In `Inkling2Model`, that attribute is the raw table, because `embed_norm` runs only inside `embed_input_ids()`.
- **Our `dflash_bindings()`** binds `inner.embed`, which is `embed_norm ∘ embed_tokens`. That is correct for `incoai` (its SGLang patch uses `get_input_embeddings`). It is wrong for this head.
- Residual unknown: the RedHatAI model card mentions private "Inkling training patches". Gate B2 tests both embeddings offline.

### 3.6 Published acceptance (model cards; not a like-for-like comparison)

| Benchmark | RedHatAI (8 drafts, vLLM, H100, T=1, max effort) | incoai (7 drafts, SGLang, H200, T=1, default effort) | Difference |
|---|---:|---:|---:|
| GSM8K | 4.8453 | 4.96 | −2.3% |
| MATH-500 | 4.1592 | 4.97 | −16.3% |
| HumanEval | 4.2151 | 4.80 | −12.2% |
| MBPP | 4.2027 | 4.88 | −13.9% |
| MT-Bench | 3.2635 | 3.90 | −16.3% |

- The harnesses differ: serving engine, prompt format, reasoning effort, and the acceptance definition (pooled versus per-request mean). The RedHatAI head has one more draft slot and still reports lower values.
- RedHatAI reports strong long-context acceptance: MRCR 8-needle 4.225 (4K–8K) to 4.748 (128K–256K), and 4.481 over 800 requests up to 1,196,481 tokens. `incoai` publishes no long-context numbers.
- RedHatAI compares only against native DSpark (`native-7`), not against `incoai`. Its `final-7` speedup at concurrency 1 is 2.09x (MT-Bench) to 3.28x (HumanEval) on H100.
- Evidence: [`evidence/published_acceptance_redhat_vs_incoai.csv`](evidence/published_acceptance_redhat_vs_incoai.csv).

### 3.7 Cost on M3 Max (estimate, not measured)

- Exp 11 measured the isolated drafter at 3.37 ms per round. The RedHatAI head has 27.8% fewer compute weights. Upper bound of the saving: 0.278 x 3.37 ms = 0.94 ms per round, which is 2.7% of a 34.25 ms round. The real value is lower, because the FR-Spec head and the selector do not shrink.
- Thus the RedHatAI head breaks even only if its acceptance on our traffic is no more than about 2.7% below `incoai`. The model cards suggest a larger gap on short prompts. Long agentic contexts are the open question.
- Memory: about 218 MB less in bf16 (109M fewer parameters).

### 3.8 Loader shim (patch 04, gated experiment)

[`04-speculators-dflash2-loader-shim.patch`](patches/04-speculators-dflash2-loader-shim.patch) loads speculators `dflash2` heads. With the defaults, it leaves `incoai` and all Turbo v3 kernels unchanged.

| File | Change |
|---|---|
| `load.py` | `_translate_speculators_dflash2()` rewrites the config into the z-lab schema. Capture ids are copied as they are. `sliding_window_non_causal` becomes `is_causal: false`. `raw_target_embed` is set. |
| `dflash_model.py` | New fields `sample_from_anchor` and `raw_target_embed` (default `False`). New properties `logits_start` and `max_drafts`. `_lattice()`, `draft_width()`, and `bind()` use them. |
| `inkling_turbo.py` | `_frspec_lattice()` reads `logits_start`. |
| `generate.py` | `kdraft = drafter.max_drafts`. DFlash 1 calls read `logits_start`. |
| `calibrate.py` | DFlash `max_cap = drafter.max_drafts`. |
| `tests/test_speculators_dflash2.py` | 7 CPU tests: translation, published tensor layout, lattice rows, raw-embed bind, unchanged z-lab defaults, and full `dflash_generate` rounds with `sample_from_anchor=True`. |

Verification:

- On the real `incoai` config, the patched and unpatched loaders give identical values for every existing `DFlashConfig` field. Only the two new default-off fields are added. `logits_start = 1` and `max_drafts = 7` reproduce the old literals.
- End to end: with `sample_from_anchor=True`, `dflash_generate` output is token-identical to greedy decoding for a chain at cap 8 (verify width 9), a chain at cap 7, and tree rounds (`tree=0`).
- CPU suites: 165 passed / 9 failed on `fcc1d88`, and 172 passed / 9 failed with the patch. The failure sets are identical. Seven failures occur because `tree_gdn.eligible()` requires `mx.default_device() == mx.gpu` (`tree_gdn.py:165`) and the runner forces the CPU device. Two DSpine sampled tests assert `tree_rounds == 0` and get 6. Their cause was not diagnosed.
- ruff shows no new findings.

Known limits (each one is a gate in section 10):

- `bind()` turns on `share_block_window` for every Inkling-bound head. For this head, early block rows then see 1016 context rows instead of `1023 - i`. Use `MLX_DSPARK_DFLASH_BLOCK_WINDOW=0` for the A/B test.
- D-Cut `tau_t0 = 0.20` and `tau_t1 = 0.08` were tuned on `incoai`'s capped selector scores. This head's scores are not capped.
- The "full block" fallbacks in `server.py` and `cli.py` stay at `block_size - 1` = 7 drafts (`W=8`). Use `--max-draft 8` for `W=9`.
- No test ran a sampled (T>0) round with `sample_from_anchor=True`. Gate B1 covers it.

### 3.9 Training and architecture learnings

| Item | What RedHatAI did | Learning for us |
|---|---|---|
| Data | Five epochs on verifier-regenerated OpenPerfectBlend; 377,658 steps; `--total-seq-len 16384`; `--max-anchors 4096`; 4 x H100; online hidden-state extraction | Exp 14 used 532 rollouts and 194,036 tokens. Drafter quality comes from large on-policy corpora. This agrees with the Exp 14 NO-GO. |
| Initialization | "config-only DFlash2 initialization" | They trained from scratch, not from `incoai`. |
| Optimizer | `--optimizer muon --muon-lr 0.003 --lr 0.0003` | Muon for matrices, AdamW-scale rate for the rest. Not tried in Exp 14. |
| Loss weights | `--per-position-loss-weight dpace` | D-PACE weight of slot `k` = `Σ_{j≥k} Π_{i≤j} ((1−α)·q_i + α)`, with `q_i = exp(−CE_i)` detached and `α = 0.5`. This weighs each slot by its expected contribution to acceptance length. It is the training-time form of Exp 14's `selection_score`. |
| Selector misses | `--selector-miss-policy strict --selector-loss-alpha 1` | `strict` does not inject the gold token into the top-16 and masks the selector loss on misses. `replace` (the default) injects the gold token. `strict` trains the selector only on cases that it can win at inference. |
| Geometry | 3 layers, 24 heads, FFN 9216 (4x hidden), window 1024 | A shallower, wider head with a shorter window. Fewer weights per round, but lower published acceptance on short tasks. |
| `sample_from_anchor` | Anchor row drafts token `p+1` | One more draft per block for the same backbone cost. This is useful when `W=9` is affordable. |
| Captures | `[0, 41, 42, 47, 48]` | The embedding (id 0) and the coda layers replace `incoai`'s mid-depth taps `5, 23`. |
| Targets | `_build_targets()` applies `verifier_norm` to the last capture | For Inkling, the last capture is already final-normed. If the private patches do not change this, the teacher logits pass through two norms. This is a possible quality limit. It is not verified. |

---

## 4. Surface C — other drafters and papers

### 4.1 `SqueezeAILab/2DSD` (`minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter`)

- The drafter targets `thinkingmachines/TML-d24-varloop-research` (`base_model`), not `thinkingmachines/Inkling-2-Mini`. Its config pins `target_checkpoint ...@657b53ba`.
- The 2DSD README lists only "Inkling-2-Mini (variable-loop)" with R = 3, 4, 5, and "2DSD scheduling only, without KV sharing".
- The method drafts from early-loop readouts (loop `r1`), then verifies with the last loop. Our target has `is_varloop: False`. Its loop-1 readouts were not trained to be useful.
- On M3 Max, each partial-loop readout streams the core expert weights again. Our verify is weight-bandwidth-bound (MegaMoE 62%), so extra readouts cost almost as much as they save.
- Note: the task brief calls the standard target "2-loop". Its `config.json` says `loop_config.num_passes: 3` (48 layer visits).
- **Conclusion:** 2DSD does not transfer to the standard `inkling2_loop` checkpoint. It requires `TML-d24-varloop-research` and a new drafter. Skip.

### 4.2 `ShinMegamiBoson/lookatmyquant` — empirical shortlist and `--codec latin`

- The drafter is a 4-bit **DSpark** head (179 MB) for LookAtMyQuant packs. It is not a DFlash 2 head. It ships `shortlist_freq_32k.npy` (32,768 unique ids, special tokens first).
- `--codec latin` removes 81,562 non-Latin rows from the **target** head. This changes the target distribution for sampled and non-Latin output. It breaks our lossless verify rule. Skip.
- The shortlist is drafter-side, like our FR-Spec. FR-Spec ranks ids by tiktoken order and `successor_codebook` norm. LookAtMyQuant ranks ids by empirical frequency.

Measured coverage on Exp 14's sealed teacher cache (680 generated spans, 206,451 tokens):

| Shortlist | Rows | Coverage of generated tokens | With prompt tokens added |
|---|---:|---:|---:|
| LookAtMyQuant `shortlist_freq_32k` | 32,768 | 98.95% | 99.15% |
| FR-Spec (ours) at 32k | 32,768 | 92.52% | 94.44% |
| FR-Spec (ours) at 49k (code default) | 49,152 | 96.28% | 97.06% |
| FR-Spec (ours) at 65k (live) | 65,536 | 98.36% | 98.58% |
| Union LookAtMyQuant 32k + FR-Spec 32k | 46,613 | 99.31% | 99.47% |

- Overlap: LookAtMyQuant 32k and FR-Spec 32k share 18,923 ids. LookAtMyQuant 32k and FR-Spec 65k share 28,611 ids.
- Caveat: the corpus is English chat and data tasks from a template grid. It contains no code and no multilingual text.
- Caveat: the Hugging Face drafter repository declares no license. The GitHub repository is MIT. Rebuild an empirical list from our own held-out data. Do not copy the file.
- Estimate: a 32k head instead of 65k removes about 76 MB of q8 head rows per round. With the FR-Spec docstring rate (1.1 ms per 408 MB), that is about 0.2 ms per round (0.6%).
- Evidence: [`evidence/frspec_vs_lamq_shortlist_coverage.json`](evidence/frspec_vs_lamq_shortlist_coverage.json).

### 4.3 `Tencent/DSpine` for Inkling-2-Mini

- No DSpine checkpoint for Inkling-2-Mini exists on Hugging Face. The search for `dspine` returns heads for Qwen3-8B, Qwen3.5-4B, Qwen3.8-27B, Qwen3.8-Flash-Next, and Ternary-Bonsai 2.5 only (`tencent/Qwen3-8B-DSpine-b16`, `tencent/Qwen3.8-27B-DSpine-b16`, and community copies).
- Other Inkling-2-Mini drafter repositories exist and were not audited: `strata-engine/Inkling-2-Mini-DFlash2`, `diffbot/Inkling-2-Mini-DFlash2-DGX-Spark`, `mlx-community/Inkling-2-Mini-oQ4e-mtp`, and `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed`.

---

## 5. Surface D — `Blaizzy/mlx-vlm` (`0.8.1` installed → `0.8.4` / `main`)

Result: no breaking change for our imports or monkey-patches, and no immediate win on our path. The installed files are blob-identical to the `v0.8.1` tag. `v0.8.4` requires `mlx>=0.32.4` (we have `0.32.5`).

| Commit | In `v0.8.4` | What changes | Effect on our stack |
|---|---|---|---|
| `e46fb77` Fix Inkling 2 quantized KV attention | yes | `Attention.__call__` routes **packed** K/V to `scaled_dot_product_attention(..., sinks=)`; quantized SDPA learns sinks; `turboquant.py` packed attention | None at bf16 KV. The float branch keeps the same mask, sink, and `mx.fast.scaled_dot_product_attention` calls. Our sink caches are local classes in `inkling_cache.py`. |
| `ad04e0c` More Inkling 2 Mini variants | yes | `sanitize()` aliases for early MLX exports of message controllers | Load-time only. Our checkpoints load already. |
| `478bef6` Inkling response formatting | yes | `processing_inkling2.py` | None. Our server does not use the mlx-vlm processor for responses. |
| `409267f` DFlash2 omits `num_target_layers` | yes | mlx-vlm's own DFlash2 drafter config | None. We use `dflash_model.py`. |
| `b1d2a15` DFlash2 sliding attention and target depth | yes | Same file | None. mlx-vlm `main` still has no speculators `dflash2` reader. |
| `9d38eb8` `moe_offload` repack for Inkling 2 | no (`main`) | `moe_offload.py` | None. We do not use `moe_offload`. |
| `b864df1` short offload prefill, checkpoint quantization | no (`main`) | `SparseMoE` NVFP4 masked path gets `isinstance(self.switch_mlp, SwitchGLU)` | None. Turbo MoE replaces `SparseMoE` at 1..16 rows. Prefill chunks have 512 rows. |

Cross-check of every coupling point:

- `inkling_fused.py` copies `Attention.__call__`, `DecoderLayer.__call__`, and `TextModel.__call__` and falls back to `base.__call__`. Only `Attention.__call__` changes, in its packed branch.
- `lang.banded_additive_mask` and `lang._cache_padding_mask` come from `models/inkling/language.py`. They are unchanged.
- `models/base.py` `create_attention_mask` has the same signature.
- `models/cache.py`: `AttentionSinkKVCache.meta_state` now returns strings. Our replacement caches already use strings.
- `inkling2/grouped_experts.py` and `speculative/cache_state.py` are unchanged.

**Recommendation:** no upgrade is necessary. Upgrade to `0.8.4` at the next planned stack refresh, behind gate E2.

---

## 6. Surface E — `ml-explore/mlx` and `ml-explore/mlx-lm`

All eight `mlx` PRs merged after `v0.32.5` and are only on `main`. PyPI's newest releases are `mlx 0.32.5` and `mlx-lm 0.32.2`. Scope: this audit inspected these 8 of the 95 `mlx` `main` commits. Other changes on `main`, for example the new `GroupedMM` primitive in `primitives.h`, were not examined.

A check against the `v0.32.5` source confirms that `gemv_wide` already exists there (`matmul.cpp`: `gemv_wide_config()`, the `!transpose_a && transpose_b` dispatch, the f16/bf16-only guard, and `passes = (M + 4) / 5`). Thus bf16 projections at `M = 8` (for example `krs = x @ krs_w.T`) already use it on our stack.

| PR | Fires on M3 Max for Inkling `W=8`? | Effect on the 34.25 ms floor | Notes |
|---|---|---|---|
| `#4962` depthwise conv1d for padded / flipped convs | No | 0 | Stock prefill `ShortConv` calls `mx.conv1d(..., groups=C)` with zero padding and no flip, which already used the depthwise kernel. Verify uses our Metal kernels. The drafter conv uses `mx.pad`. |
| `#4961` 32x32 Steel GEMM tiles, `M ≤ 32` | No | 0 | Only dense GEMMs with `16 ≤ M ≤ 32` reach it (`M ≤ 15` bf16 goes to `gemv_wide`). It can fire for batched `B x W = 16` rounds (Exp 13) and 16-row lookup verifies. |
| `#4977` FP32 `gemv_wide` for small M | No | 0 | Our fp32 router is `gate @ x[rows, K, 1]` (`N = 1`), so it stays on `gemv`. No other fp32 `x @ W.T` at `M = 8` exists in verify. |
| `#5018` `gemv_wide` dtype fix | — | — | Hazard: `#4977` alone has `(d != f16) \|\| (d != bf16) \|\| (d != f32)`, which is always true. A build between the two merges disables `gemv_wide` for bf16 too. That removes the small-M path behind `v0.21.4`'s gain. |
| `#5101` SDPA fallback `isnan` instead of `nan_to_num` | No | 0 or slightly negative | `#4989` (also only on `main`) adds `isnan` and `any(mask)` passes. `#5101` removes part of that. `main` is still heavier than `0.32.5` where the fallback runs. Our attention uses fused or custom kernels. |
| `#5087` reuse final merge buffer in sort | Only at T>0 with `top_p < 1` | < 0.05 ms per round | `truncate_probs()` sorts `[W, 200058]`. One 6.4 MB copy goes away. |
| `#5066` NVFP4 `global_scale` in `quantized_matmul` | No | 0 | Turbo v3 default is MXFP8. NVFP4 global factors are applied in native MegaMoE (`K.global_factor`). `ops.h` gains an optional `global_scale` argument. |
| `#4953` compiler fusion (horizontal + vertical) | Yes, every `mx.compile` graph | Expected small; unknown sign | Our graphs: `_gated`, D-Cut and sampled-tree builders, `tree.py`; mlx-vlm: `l2_clip`, `_softcapped_swiglu`, `_route`, `_combine_routes`, `_attention_residual`. The PR says the gain is mainly for backward. New fusion groups can change rounding, and our load-time bit-exact self-tests would then turn off fused paths. |

**Native ABI (`_inkling_turbo_moe`).**

- `mlx/array.h` adds `bool is_backward` to `ArrayDesc`.
- `mlx/backend/metal/device.h` changes seven `CommandEncoder` members from `std::unordered_set` to `SmallUnorderedSet`.
- `bridge.cpp` uses `mx::metal::get_command_encoder()`, `set_compute_pipeline_state()`, and array accessors, and it subclasses `mx::Primitive`. A binary built against `0.32.5` is therefore unsafe with `main`.
- `mx::Primitive` gains no virtual method (`primitives.h` adds only `GroupedMM`, `SignBit`, and set-type changes). So `bridge.cpp` needs a rebuild only, not a source change. The rebuild was not run here.
- `selective_upstream_sync.py` triggers the rebuild only when `.mlx-version` differs from `mx.__version__`. Confirm that a source build reports a new version string.

**`mlx-lm` `main` (26 commits).**

- `2d4df8d` "New models layout (#2082)" is a **breaking change** for us. Section 6.1 gives the details.
- The other commits change the mlx-lm server, other model families, LoRA, and kernels for other models. Our Inkling path imports only helpers from `mlx_lm`.

### 6.1 `mlx-lm` `#2082` breaks `mlx_dspark` imports (patch 03)

| Import in `src/` | `mlx-lm 0.32.2` | `mlx-lm` `main` |
|---|---|---|
| `mlx_lm.models.rope_utils.initialize_rope` (`dflash_model.py:93`, `nanbeige_lm.py:25`) | present | moved to `mlx_lm.layers.rope` |
| `mlx_lm.models.base.create_causal_mask` (`dflash_model.py:91`) | present | moved to `mlx_lm.layers.attention` |
| `mlx_lm.models.qwen3.MLP` (`dflash_model.py:92`) | present | moved to `mlx_lm.models.qwen3.layers.MLP` (identical class) |
| `mlx_lm.models.activations.swiglu` (`nanbeige_lm.py:22`) | present | moved to `mlx_lm.layers.common` |
| `mlx_lm.models.base.{create_attention_mask, scaled_dot_product_attention, create_ssm_mask}` | present | moved to `mlx_lm.layers.attention` / `layers.recurrent` |
| `mlx_lm.models.gated_delta.{compute_g, gated_delta_update}` (`target.py`, lazy) | present | moved to `mlx_lm.layers.recurrent` |

- Measured: unpatched `fcc1d88` with `mlx-lm` `main` `3c5fda5` first on `sys.path` gives `ImportError: cannot import name 'create_causal_mask' from 'mlx_lm.models.base'`.
- `pyproject.toml` allows `mlx-lm>=0.31.3`. `scripts/install.sh` uses `--no-deps` when `mlx`, `mlx_lm`, and `mlx_vlm` already import, so the current venv keeps `0.32.2`. A fresh install (or a rebuilt venv) resolves to the newest `mlx-lm`, so the next release that contains `#2082` breaks it.
- [`03-mlx-lm-layout-compat-imports.patch`](patches/03-mlx-lm-layout-compat-imports.patch) adds `_mlx_lm_compat.py`. It resolves each name lazily (PEP 562), and it tries the old location first.
- Verified on `0.32.2`: all nine names are the **same objects** as the old imports. Verified on `main`: the patched tree imports, and `MLP` comes from `mlx_lm.models.qwen3.layers`.
- Out of scope: `import mlx_lm.models.nemotron_h as nmod` (Nemotron targets only) is a package on `main`.

---

## 7. Deliverables

| File | Content |
|---|---|
| [`patches/01-selective-sync-record-subsumed-upstream-commits.patch`](patches/01-selective-sync-record-subsumed-upstream-commits.patch) | `SUBSUMED` status for commits whose runtime blobs are already local (+1 test) |
| [`patches/02-upstream-6793828-head-launch-threadgroup-ceiling.patch`](patches/02-upstream-6793828-head-launch-threadgroup-ceiling.patch) | Verbatim upstream `6793828` (`git am`-compatible) |
| [`patches/03-mlx-lm-layout-compat-imports.patch`](patches/03-mlx-lm-layout-compat-imports.patch) | `_mlx_lm_compat.py` and import redirects |
| [`patches/04-speculators-dflash2-loader-shim.patch`](patches/04-speculators-dflash2-loader-shim.patch) | speculators `dflash2` loader (+7 tests) |
| [`patches/05-optional-fork-sliding-window-prefill-skip.patch`](patches/05-optional-fork-sliding-window-prefill-skip.patch) | Fork prefill skip with its tests and one equivalence test |
| [`evidence/verification_log.md`](evidence/verification_log.md) | Test counts, plan equivalence, import checks, config identity |
| [`evidence/frspec_vs_lamq_shortlist_coverage.json`](evidence/frspec_vs_lamq_shortlist_coverage.json) | Shortlist coverage on Exp 14 tokens |
| [`evidence/published_acceptance_redhat_vs_incoai.csv`](evidence/published_acceptance_redhat_vs_incoai.csv) | Model-card acceptance comparison |
| [`evidence/drafter_tensor_layout_redhat_vs_incoai.json`](evidence/drafter_tensor_layout_redhat_vs_incoai.json) | Tensor and parameter counts, RedHatAI shapes |
| [`evidence/redhat_speculator_dflash2_config_c7850bd.json`](evidence/redhat_speculator_dflash2_config_c7850bd.json) | RedHatAI `config.json` at `c7850bd1` |

Apply one patch on a session branch of `mlx-dspark`:

```bash
git -C mlx-dspark apply --check ../experiments/15-upstream-and-drafter-audit/patches/03-mlx-lm-layout-compat-imports.patch
git -C mlx-dspark apply ../experiments/15-upstream-and-drafter-audit/patches/03-mlx-lm-layout-compat-imports.patch
```

---

## 8. Open items

- The RedHatAI private "Inkling training patches" are not public. The embedding choice (section 3.5) and the target norm (section 3.9) are therefore not fully confirmed. Gate B2 settles the embedding choice by measurement.
- All M3 Max cost values for Surface B, Surface C, and the rung marks are estimates. This audit ran no GPU benchmark.
- The native rebuild against `mlx` `main` was not compiled. The claim "rebuild, no source change" comes from header diffs only.
- `mlx-lm` `main` was checked for import compatibility only. Its runtime behavior with `mlx-dspark` needs the full test suite.
- `strata-engine/Inkling-2-Mini-DFlash2` and `diffbot/Inkling-2-Mini-DFlash2-DGX-Spark` were found but not audited.

---

## 9. Ranked priority table

Ranks run across all three groups (1 = do first). Each row names its gates from [section 10](#10-verification-gates).

### 9.1 Safe quick wins

| Rank | Item | Expected effect | Patch / action | Gates |
|---:|---|---|---|---|
| 1 | `mlx-lm` layout compatibility | Prevents a hard break of all DFlash loading on the next `mlx-lm` release. No runtime change today. | Patch 03. Until it lands, pin `mlx-lm==0.32.2` for fresh installs in `scripts/install.sh` (an owned path). | G0, G1 |
| 2 | Sync bookkeeping for subsumed commits | `2ebe3ed` stops showing as `SKIP_HOTPATH`. Future lock commits are handled. No runtime change. | Patch 01 | G0 |
| 3 | Import upstream `6793828` | Bit-identical for Inkling. Upstream parity for 5 files. Adds a CI ceiling harness. | `selective_upstream_sync.py --apply --allow-commit 6793828` (or patch 02) | G0, G1 |

### 9.2 High-upside gated experiments

| Rank | Item | Expected effect | Patch / action | Gates |
|---:|---|---|---|---|
| 4 | Empirical FR-Spec shortlist (LookAtMyQuant method, our own held-out data) | Same or better coverage with half the head rows. Estimate: about −0.2 ms per round (0.6%) plus fewer shortlist misses. | New work; no patch | G0, F1–F3 |
| 5 | RedHatAI DFlash2 head A/B, long agentic contexts first (low prior on short chat) | Up to −0.94 ms per round, one more draft slot, about −218 MB. Model cards show 2.3%–16.3% lower acceptance on short tasks. | Patch 04 | G0, B1–B4 |

### 9.3 Skip or wait for release

| Rank | Item | Reason | Patch / action | Gates if revisited |
|---:|---|---|---|---|
| 6 | `mlx` `main` build (`#4953`, `#4961`, `#5087`, ...) | Unreleased. No expected gain at `W=8`; possible small gain for batched `M = 16..32`. The native module needs a rebuild. | Wait for the next `mlx` release | G0, E1–E5 |
| 7 | mlx-vlm `0.8.4` / `main` | No effect on our path | Upgrade at the next stack refresh | G0, E2 |
| 8 | Fork prefill skip (`f98207c` + `e3b7928`) | Never fires on the live server. Less than 5 ms per 32k cold prefill elsewhere (estimate). | Patch 05 (optional) | G0, G1 |
| 9 | Rung-mark `project_ctx` | About 10 ms per rung mark of cold prefill (estimate). No decode change. Needs a server/generate design. | Defer | G0, G1 |
| 10 | Future drafter retrain with D-PACE, `strict` misses, Muon, `sample_from_anchor` | Wait for a large on-policy corpus; Exp 14 showed that small-corpus self-distillation fails | Learnings in 3.9 | Exp 14 Option 6A / 9A |
| 11 | `b0f0210` Hadamard packs | No Inkling effect; `load.py` conflict | None | — |
| 12 | PR `#39` and `quang-Ivan:feat/m5-multirow-attn` | Superseded by `v0.20.3`, `6793828`, and `2ebe3ed`; PR `#39` would shrink M3 Max threadgroups | None | — |
| 13 | 2DSD | Needs the varloop checkpoint; poor fit for bandwidth-bound verify | None | — |
| 14 | LookAtMyQuant `--codec latin` | Lossy (target head slicing) | None | — |
| 15 | DSpine for Inkling-2-Mini | No checkpoint exists | None | — |

---

## 10. Verification gates

Apply every patch on a session branch, never on the live checkout. Patches 01–05 apply cleanly to `fcc1d88` one by one and in order 01→05.

**G0 — every change.**

1. Run `git apply --check <patch>` against a clean tree at `fcc1d88`.
2. Run `python -m py_compile` on `src/mlx_dspark/*.py` and `scripts/selective_upstream_sync.py`.
3. Run ruff. Accept no new findings compared with `fcc1d88`.
4. Run the full GPU test suite on the owner machine. Compare the failure set with `fcc1d88`. Accept no new failures.
5. Run the import smoke check of `selective_upstream_sync.py` (`SMOKE_OK`).
6. Run `selective_upstream_sync.py --check` and confirm `required_invariants`.

**G1 — runtime-neutral changes (patches 02, 03, 05).**

1. Run greedy decoding (T=0) on the 12 Exp 14 held-out prompts for both targets. Require token-identical output with `fcc1d88` (0 mismatches).
2. Confirm that `/health` `turbo` flags do not change: `enabled`, `qvgo8`, `mega_moe_v3`, `frspec`, `dcut`, `drafter_turbo`.
3. Require decode tok/s within ±1% of `fcc1d88` on the Exp 11 harness, on AC power.

**B — RedHatAI head (patch 04).**

1. **B1 losslessness:** greedy output with the head must equal plain decoding (0 mismatches). T=1 must pass the existing sampled-tree losslessness tests.
2. **B2 embedding and window:** on the Exp 14 validation split (32 rollouts), compare raw against full embedding and `block_window` on against off. Use top-1 agreement and `selection_score`. Keep the best setting.
3. **B3 paired benchmark:** use the Exp 14 protocol (Base and Uncensored; anchor, direct, external; T=0 and T=1). Compare with `incoai` at `cap 7` (`W=8`) and `cap 8` (`W=9`). Sweep D-Cut `tau`. Add 16k and 32k agent prompts.
4. **B4 decision:** ship only if open-chat tok/s improves by at least +3%, no suite loses more than 1.5%, greedy output is bit-exact, and memory does not grow.

**F — empirical FR-Spec shortlist.**

1. **F1:** build the list from a corpus that is disjoint from the evaluation corpus. Include code and non-English text. On held-out data, coverage must be at least the live 65k list.
2. **F2:** the drafter top-16 candidate sets must match the full head at least as often as the live list.
3. **F3:** a paired TPS A/B must show at least +0.5% with 0 greedy mismatches.

**E — `mlx`, `mlx-lm`, or mlx-vlm upgrade.**

1. **E1:** rebuild `_inkling_turbo_moe` against the exact MLX headers. Record `.mlx-version`.
2. **E2:** all load-time bit-exact self-tests must pass (fused attention, MoE route, head kernels, compiled graphs). No fused path may fall back.
3. **E3:** run the Exp 11 quality tiers 1–4 (KL at most 0.005, perplexity change at most 0.5%).
4. **E4:** re-run the Exp 12 `verify_tree` ladder. Require at most 1% above the 34.25 ms floor.
5. **E5:** run a paired TPS A/B. Accept no regression above noise.

---

**Final state:** `git -C /Users/shriramsunder/Projects/MLResearch/TPSExperiments/mlx-dspark status --short` is empty at `fcc1d889d124d5c1f5036bfa963dd7adf3308eae`.
