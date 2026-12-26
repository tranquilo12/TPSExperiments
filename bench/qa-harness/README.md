# Inkling-2-Mini Prompt/Response QA & Quality Regression Harness (`inkling_qa`)

Self-contained, dataset-backed evaluation harness for measuring whether **every step of the Inkling-2-Mini throughput optimization journey** — from Unsloth GGUF baselines (`b12629`, `b12651`) through pure `stock_mlx_bf16`, Fused Metal, DSpark, DFlash 2, Turbo Candidates A/B/C, Turbo v2, Turbo v3, opt-in `KV8`/`NVFP4`, and negative controls — preserves downstream task accuracy, exact response trajectories, full-vocab logit distributions, and clean-room Stock Oracle log-likelihood.

---

## 1. Public Datasets & Profiles

All benchmarks are frozen into deterministic, SHA-256-verified JSONL manifests under `manifests/`:

| Category | Dataset (HuggingFace ID) | Grader | `smoke` (36) | `standard` (300) | `full` (1,923) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Coding | `evalplus/humanevalplus` (`test`) | Isolated Python sandbox (`check(...)`) | 4 | 32 | 164 |
| Coding | `evalplus/mbppplus` (`test`) | Isolated Python sandbox (`test` + `test_list`) | 4 | 32 | 378 |
| Math | `HuggingFaceH4/MATH-500` (`test`) | Canonical `\boxed{...}` / exact rational / numeric | 4 | 40 | 500 |
| Math | `openai/gsm8k` (`main/test`) | Canonical numeric `FINAL_ANSWER:` | 4 | 30 | 300 |
| Knowledge | `TIGER-Lab/MMLU-Pro` (`test`) | Stratified 10-way MCQ (`A–J`) | 8 | 70 | 420 |
| Instruction | `google/IFEval` (`train`) | All 25 deterministic constraint verifiers | 8 | 60 | 541 |
| Long Context | `zai-org/LongBench-v2` (`data.json`) | Multi-domain long-doc MCQ (`<=75k` / `<=96k` chars) | 2 | 20 | 80 |
| Long Context | `openai/mrcr` (`2needle_0` + `4needle_0`) | Multi-turn prefix + `SequenceMatcher` (`<=96k` chars) | 2 | 16 | 40 |
| **KL Corpus** | `Salesforce/wikitext` (`wikitext-2-raw-v1/test`) + held-out HumanEval+ & MATH-500 solutions | Full-vocab fp32 `KL(P_ref ∥ P_cand)` at `M=1,8` | ~1k tok | ~8k tok | ~16k tok |

---

## 2. Four Analytical Lenses

1. **Downstream Task Accuracy (`Pass@1` + Continuous Scores):** Exact paired McNemar two-sided & one-sided degradation $p$-values plus 10,000-sample paired bootstrap 95% CIs against `stock_mlx_bf16` (default non-inferiority margin: `−2.0 pp`).
2. **Surface & Trajectory Response Differences:** Exact text/token match rate, exact greedy token prefix match length, `SequenceMatcher` character similarity, token-level ROUGE-L F1, extracted-answer match rate, length ratio, and 4-gram repetition rate.
3. **Full-Vocab Distributional Fidelity (KL & Perplexity):** Exact CPU float32 `KL(P_stock ∥ P_cand)`, relative perplexity delta, top-1 / top-5 overlap, and large-margin flips (`> 0.50` nats) across chunk verify widths (`M=1, 8`).
4. **Clean-Room Stock Oracle (`worker_oracle.py`):** Imports **only `mlx_vlm`** (`mlx_dspark` prohibited) to score deduplicated generated token trajectories on unmodified `bf16` weights at both `T=0.0` and `T=1.0`.

---

## 3. Optimization Lineage (`arms.py`)

- `00` `stock_mlx_bf16` — Pure unmodified `mlx_vlm` released `bf16` reference anchor
- `01` `gguf_b12629_ud_q4km_ngram` — `llama.cpp b12629` (`Inkling-2-Mini-UD-Q4_K_M`, `q4_0` KV, `ngram-mod`)
- `02` `gguf_b12651_ud_q4km_dspark` — `llama.cpp b12651` (`UD-Q4_K_M` + fused Q8 DSpark `n_max=2`)
- `03` `fused_bf16_no_draft` — `mlx-dspark` Fused Metal (`bf16`, no drafter)
- `04` `fused_bf16_dspark` — Fused Metal (`bf16`) + DSpark (`cap=5`)
- `05` `fused_bf16_dflash2` — Fused Metal (`bf16`) + DFlash 2 (`cap=7`, `tree=0`)
- `06` `turbo_cand_a_bf16` — Turbo Candidate A (`bf16` + MegaMoE + QRSG + sampled tree)
- `07` `turbo_cand_b_head8` — Turbo Candidate B (`head8` gs64)
- `08` `turbo_cand_c_qvgo8` — Turbo Candidate C (`head8` + `qvgo8` gs32, `k_proj` bf16)
- `09` `turbo_v2` — Turbo v2 (`qvgo8` + Q8 drafter + flat D-cut + calibrations)
- `10` `turbo_v3` — **Current Live Runtime** (`FR-Spec 65k` + 1-launch Metal tree + MegaMoE v3 + depth D-cut)
- `11` `turbo_v3_kv8` — Opt-in Vein 4b (`--kv-bits 8`)
- `12` `turbo_v3_nvfp4` — Opt-in Vein 4c (L20–23 MXFP8→NVFP4, lossy)
- `90` `ctrl_naive_tb8` — Negative control (`target_bits=8`)
- `91` `ctrl_cand_c_kproj8` — Negative ablation control (Cand C + 8-bit `k_proj`)
- `92` `ctrl_gguf_b12629_uncensored` — Optional Exp 10 Uncensored GGUF reference

---

## 4. Usage Commands

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
export PYTHONPATH="$(pwd)/bench/qa-harness"

# 1. Inspect arm definitions & local checkpoint/binary readiness
"$PY" -m inkling_qa list-arms --suite full

# 2. Freeze deterministic manifests (caches HuggingFace datasets locally)
"$PY" -m inkling_qa prepare --profile smoke
"$PY" -m inkling_qa prepare --profile standard

# 3. Dry-run preflight plan without loading model weights
"$PY" -m inkling_qa run --profile standard --suite full --dry-run

# 4. Run smoke QA check (stop live servers on :18128-:18130 before timed GPU runs)
"$PY" -m inkling_qa run --profile smoke --suite endpoints --temperatures 0.0

# 5. Run full standard 300-item QA sweep across the complete optimization journey
"$PY" -m inkling_qa run --profile standard --suite journey --temperatures 0.0

# 6. Regenerate comparative HTML/MD/JSON reports from any completed run directory
"$PY" -m inkling_qa analyze --run-dir bench/qa-harness/runs/<run-id>
```

### Resume an interrupted run

Repeat the original command with `--resume <run-dir>` in place of `--run-dir <run-dir>`.
Keep the original manifest, KL corpus, arm settings, token limit, reasoning effort, and evaluation options.
You can add arms, temperatures, seeds, or KL widths if you keep all original values.

The runner checks the settings and input hashes in `run_config.json` before it starts a worker.
If an older run lacks these records, use a new directory.
The `analyze` command can still read the older results.
