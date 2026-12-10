# Experiment 15 verification log (scratch worktree at fcc1d889d124d5c1f5036bfa963dd7adf3308eae, 2026-12-10)

## CPU pytest: baseline fcc1d88 (test_dflash2, test_dspine, test_dflash_ctx_window, test_dflash_prefix, test_sampled_round, test_tree)
FAILED tests/test_dspine.py::test_dflash_generate_with_a_dspine_head_reproduces_greedy[dense]
FAILED tests/test_dspine.py::test_dflash_generate_with_a_dspine_head_reproduces_greedy[hybrid]
FAILED tests/test_tree.py::test_the_kernel_fixture_takes_the_tree_kernel - as...
FAILED tests/test_tree.py::test_tree_gated_delta_matches_the_stock_kernel_along_every_path[tree0]
FAILED tests/test_tree.py::test_tree_gated_delta_matches_the_stock_kernel_along_every_path[tree1]
FAILED tests/test_tree.py::test_tree_gated_delta_matches_the_stock_kernel_along_every_path[tree2]
FAILED tests/test_tree.py::test_tree_gated_delta_eligibility - assert False
FAILED tests/test_tree.py::test_static_tree_never_calibrates_just_to_price_a_tree
FAILED tests/test_tree.py::test_tree_kernel_live_reflects_the_recurrence_path
9 failed, 165 passed in 6.76s

## CPU pytest: patch 04 alone (+ tests/test_speculators_dflash2.py, 7 tests incl. full dflash_generate rounds with sample_from_anchor=True)
9 failed, 172 passed in 6.95s

## CPU pytest: patches 01-05 applied in order (same files + 10 new tests)
9 failed, 175 passed in 7.07s
failure set identical to baseline: yes. 7 test_tree failures: tree_gdn.eligible() requires mx.default_device() == mx.gpu (tree_gdn.py:165) and the runner forces the CPU device. 2 test_dspine sampled tests: assert tree_rounds == 0, got 6; cause not diagnosed.

## tests/test_selective_sync.py with patch 01: Ran 9 tests, OK
## runtime_subsumed() on real history at fcc1d88: 2ebe3ed=True; 6793828, b0f0210, 54ec050, 61feb25, 19dd7d9, 1052292=False

## patch 02 (6793828): skinny_qmm.plan() with vs without s_max=8, s_cap in {32,16,14,8}, rows 5..16, bits {4,8}
768 plans: 552 identical, 216 changed; all 216 changes at n < 4096; at n >= 4096, 480/480 identical (Inkling heads: 201024, 200058, FR-Spec 65536 / 49152)
after patch 02: inkling_kernels.py, skinny_qmm.py, tests/conftest.py, tests/test_inkling.py, tests/test_multirow_attn.py == upstream 70dd076 blobs

## patch 03 import checks (venv python, CPU)
mlx-lm 0.32.2: 9/9 compat names are the same objects as the old imports
mlx-lm main 3c5fda5, unpatched fcc1d88: ImportError: cannot import name 'create_causal_mask' from 'mlx_lm.models.base'
mlx-lm main 3c5fda5, patched: import OK (MLP from mlx_lm.models.qwen3.layers, initialize_rope from mlx_lm.layers.rope)

## patch 04 config identity on the real incoai/Inkling-2-Mini-DFlash2 config (4f9088ea)
2,3c2,3
<  "_logits_start": "n/a",
<  "_max_drafts": "n/a",
---
>  "_logits_start": 1,
>  "_max_drafts": 7,
30a31
>  "raw_target_embed": false,
33a35
>  "sample_from_anchor": false,
(only new default-off fields differ; logits_start=1, max_drafts=7)
test RH_SHAPES == published RedHatAI safetensors header (51 tensors): True

## import smoke (sync-tool form) on patches 01-05: SMOKE_OK
## mlx-dspark git status --short after all work: empty

## Active forks (GitHub API, 2026-12-10)
71 forks. Ahead of upstream main: aibilitystudio-bot:main (+2: f98207c, e3b7928) and quang-Ivan:feat/m5-multirow-attn (+1: cb89361, closed PR #47, reworked upstream as 2ebe3ed). quang-Ivan:main, maxmilneaus:main, miskakaskinen:main: 0 ahead, 11 behind.

## mlx v0.32.5 gemv_wide check
`git show v0.32.5:mlx/backend/metal/matmul.cpp | grep -c gemv_wide` = 12 (gemv_wide_config, !transpose_a && transpose_b dispatch, f16/bf16 guard, passes = (M + 4) / 5).
