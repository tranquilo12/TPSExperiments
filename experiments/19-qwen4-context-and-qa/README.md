# Experiment 19 · Qwen4 stacked champion, context scaling, and 4-tier QA

Closes out the Qwen4-35B-A3B M3 Max track after Experiment 18 locked `confirm` (`stock-m1` vs `bf16-frspec-m6`, `1.704×` primary geo-mean) and `turbo` (`bf16-m6` vs `turbo-bf16-m6`, `1.295×` primary geo-mean).

## Stages

Run from the repository root with the zero-`mlx` host venv:

```sh
PY="$HOME/.local/share/tps-suite/venv/bin/python"
export PYTHONPATH="$PWD/bench/tps-suite"
```

| Stage | Command | Purpose |
| --- | --- | --- |
| `check` | `"$PY" experiments/19-qwen4-context-and-qa/scripts/run_exp19.py check` | Preflight + read-only GPU guard check |
| `ablations` | `"$PY" experiments/19-qwen4-context-and-qa/scripts/run_exp19.py ablations` | Guarded Probe 1 (`8-bit` vs `bf16` drafter, 9 blocks) and Probe 2 (`DynamicCut`, 9 blocks) |
| `scaling` | `"$PY" experiments/19-qwen4-context-and-qa/scripts/run_exp19.py scaling` | Prefill hygiene A/B (`16K`, `32K`) and `512..32K` scaling (`stock-m1` vs stacked champion) |
| `champion` | `"$PY" experiments/19-qwen4-context-and-qa/scripts/run_exp19.py champion` | Full `35/35` counterbalanced ABBA + `5` A/A controls (`stock-m1` vs stacked champion) |
| `quality` | `"$PY" experiments/19-qwen4-context-and-qa/scripts/run_exp19.py quality` | Full 4-tier quality contract (Tier 1 42 tests, Tier 2 KL/PPL, Tier 3 oracle NLL, Tier 4 visible math + 36-item `inkling_qa` smoke suite) |
| `summary` | `"$PY" experiments/19-qwen4-context-and-qa/scripts/run_exp19.py summary` | Aggregate latest valid runs into `runs/exp19_summary.json` (CPU-only) |

## Guardrails & Promotion Rules

- `gpu_guard.py` (`IDLE_GPU_PCT = 5.0`), `runner.py` (`MAX_DRIFT_PCT = 2.0`), and `mlx-dspark` HEAD pin remain unchanged.
- `ablations` promotes `8bit` or `dcut` iff `geo_mean_ratio >= 1.03` and bootstrap `ci95_low > 1.00`.
- `prefill_hygiene` sets QSA `kv_cache.step = 4096` and `idx_cache.step = 4096` for prompts `>= 2048` tokens and trims prefill tap capture to the trailing `2047` tokens (`DFlash 2` window).
- Tier 4 uses pure-stdlib exact binomial McNemar tests and deterministic 10,000-sample paired bootstrap 95% CIs (zero `scipy` in the host venv), grading strictly visible answers stripped of `<think>` blocks.
