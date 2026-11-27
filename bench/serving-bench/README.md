# Apple Silicon Local LLM Serving Benchmark Harness

Reusable concurrent serving benchmark harness and rootless IOReport GPU telemetry collector (migrated from the [Local LLM Serving Performance](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/0ae15b94-1c46-4205-96ec-bb7573be7c51) thread).

## Components

- `benchmark.py` — Runs 6 scenarios (`S1` single-replica c=1 cold, `S2` single-replica c=2 serial queue, `S3` 2-replica router c=2 cold, `S4` 2-replica c=4 saturation, `S5` 2-replica c=2 warm >2,048-token sticky prefix, `S6` open-loop Poisson λ=0.60 req/s) across 3 repeats with 10-point Apple Silicon benchmark hygiene checks. Also exports `TelemetryCollector`, `build_cold_prompt`, and `run_closed_loop_round` for downstream A/B drivers such as Experiment 09.
- `hw_telemetry.swift` — Rootless Swift sampler recording GPU power (W), integrated energy (J), GPU frequency (MHz), `ProcessInfo.thermalState`, memory pressure, and swap I/O at ~2 Hz.

## Build & Run

```bash
# 1. Compile the rootless hardware telemetry binary (if missing or modified)
swiftc -O bench/serving-bench/hw_telemetry.swift -o bench/serving-bench/hw_telemetry

# 2. Verify router (:18128) and both replicas (:18129, :18130) are idle and healthy
curl -fsS http://127.0.0.1:18128/health

# 3. Run all 6 scenarios into a fresh timestamped run directory
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
"$PY" bench/serving-bench/benchmark.py \
  --out-dir "experiments/08-serving-concurrency-bench/runs/$(date +%Y-%m-%d-%H%M%S)-pool2-6scenarios"
```
