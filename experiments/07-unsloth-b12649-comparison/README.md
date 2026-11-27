# Experiment 07 — Unsloth `llama.cpp` `b12649-mix-c7059d6` Metal Comparison

- **Date:** 2026-11-26
- **Thread:** [Benchmark Unsloth Inkling Throughput](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/cff77e77-2cb4-4c35-b8a3-312d24368162)
- **Verdict:** **KEEP `mlx-dspark` Turbo (`qvgo8`) as primary runtime** (~2.7× faster decode on M3 Max). Unsloth `b12649` improved 4k prefill by **16%** on Metal, but its Inkling-2 decode fusion PRs (`#400–#418`) are CUDA-only (`ggml-cuda`).

## Summary of Results (Apple M3 Max)

Evaluated `llama-server` `b12649-mix-c7059d6` (commit `189f431bf`, Darwin arm64) with `AtomicChat/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` and both cached DSpark drafters while `local.inkling-mlx` was stopped (`90%` free memory, AC power):

| Workload / Mode | `b12631` (DSpark) | `b12649` (DSpark Off) | `b12649` (DSpark `fused`, `n_max=2`) | `b12649` (DSpark `f_rnn`) | MLX Turbo `qvgo8` (Exp 06) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Parent Run 1 Short Code (T=0, 192 tok) | 37.9 tok/s | 28.44 tok/s | **40.99 tok/s** (`+8.2%`) | 35.44 tok/s | ~96–130 tok/s |
| `inkling-bench` 4-prompt T=0 mean | — | — | **38.40 tok/s** | — | **105.45 tok/s** |
| `inkling-bench` 4-prompt T=1 mean | — | — | **34.80 tok/s** | — | **90.11 tok/s** |
| 4,347-token prefill latency | 14.55 s | — | **12.21 s** (`-16%`) | 11.82 s | — |

- Both `fused` (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`, 384 MB) and AtomicChat `f_rnn` (`dspark-Inkling-2-Mini-Q8_0.gguf`, 481 MB — previously broken on `b12629`) loaded with zero errors and full Metal offload (`25/25` target + `4/4` drafter layers).
- Draft length sensitivity on `b12649` Metal (`short_code` T=0): `n_max=2` (`35.66`) > `n_max=3` (`34.22`) > `n_max=4` (`33.26`) > `n_max=7` (`28.81`).

## Artifacts (`runs/`)
- `unsloth_b12649_m3max.json` — Full trial data, sensitivity probe, quiet-host rechecks, binary & model SHAs, and telemetry
- `unsloth_b12649_chart.html` — Comparison chart (`b12631` vs `b12649` vs MLX Turbo)

## Reproduce

1. Download the `b12649-mix-c7059d6` macOS arm64 release archive from `unslothai/llama.cpp` to a temp directory (never overwrite live Unsloth Desktop or `local.inkling-mlx`).
2. Stop competing GPU services (`launchctl bootout gui/$(id -u)/local.inkling-mlx`) before timing.
3. Launch `llama-server` with `--n-gpu-layers all --n-gpu-layers-draft all --spec-draft-n-max 2` using the cached `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` and `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (exact flags and model SHAs are recorded in `runs/unsloth_b12649_m3max.json`), run 3-trial medians on Parent Run 1 + `inkling-bench` prompts, and restore `local.inkling-mlx` afterward.
