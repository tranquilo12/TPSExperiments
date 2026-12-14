# Experiment 18 · Qwen4 kernel checks and paired measurements

The next step is a parity check on Metal. The previous Turbo tests found numerical differences.
Keep the existing tolerances. Do not use throughput alone to accept a change.

## Start from the repository root

Use the local TPS host environment and Qwen4 MLX worker on the M3 Max.
The target is the 43 GB checkpoint from `orcarouter/Qwen4-35B-A3B-abliterated-MLX`.

```sh
experiments/18-qwen4-kernel-fusion/scripts/qwen4
```

The default command checks the model, host, telemetry and runtime. It leaves the Inkling service in operation.
Append one stage name to this command. Each invocation stops after that stage.

| Stage | Action |
| --- | --- |
| `replay` | Recalculate the three Experiment 17 comparisons from the saved trials. This stage does not use the GPU. |
| `parity` | Run the GPU correctness tests only. Inspect `parity.json`, `parity.log` and `guard.json`. |
| `confirm` | Run the checks for the standard worker. Compare stock against BF16 with FR-Spec at width 6. |
| `turbo` | Run all entry checks. Compare BF16 at width 6 with and without Turbo. Both configurations disable FR-Spec. |

Wait for approval before GPU work. The guard checks host activity and AC power.
It stops the Inkling service if necessary and attempts to restore it on exit.
A failed or incomplete guard check invalidates the timings.

## Read the evidence

Each stage except the default check writes to `runs/<UTC>-<stage>/`.
The replay keeps the original data intact. Experiment 17 selected FR-Spec but measured BF16 without FR-Spec against stock.
Use `blocks.latest.html` for that direct comparison. Use `ab_frspec_rows.latest.html` for the separate FR-Spec comparison.

Each measurement stage uses five A/A controls and 35 A/B/B/A blocks.
Each workload has one greedy run, five sampled seeds and one unrestricted sampling run per configuration and repeat.
The token limit is 1,024 for math and 256 for other workloads.
The runner rejects drift above 2% in either configuration or telemetry coverage below 95%.

The runner updates `paired.latest.html` and `paired.latest.json` after each accepted block, outside the measurement window.
It saves numbered copies every five blocks. Show these plots in T3 at each fifth block and at stage exit.
If a stage stops early, inspect the last plot and the log. Start the next attempt in a fresh run directory.

The primary mean uses the five sampled seeds for each of four workloads. The plot reports chat separately.
Check visible math answers as well as decode speed. The prefill estimate uses the stored prompt time.
The speed test requires a gain of at least 3% that exceeds the largest A/A difference.
Both 95% lower confidence limits must exceed 1.00×. Each primary workload must retain at least 98% of the reference speed.
Check `comparison.json` and `guard.json` together. All four quality tiers remain necessary before release.
