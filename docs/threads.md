# T3 Code Thread Lineage — Inkling Throughput Experiments

All original Inkling throughput investigations were conducted across a root thread and six forked side chats in the `Research` project (plus one early smoke-test thread in `No project`). Because T3 Code does not expose a tool to reassign existing threads to a different project, they remain in place and are indexed here for direct navigation.

## Lineage Map

```text
[Increase Inkling Model Throughput]  (Nov 23–25, root — 5 runs)
└── [Why Inkling MLX Throughput Improved]  (Nov 25–26, main fork — 26 runs + 21 subagents)
    ├── [Meaning of a Drafter]  (Nov 25, side chat — 3 runs)
    ├── [Fused Gate and Up Projections]  (Nov 25–26, side chat — 11 runs)
    ├── [Export Thread as Shareable Markdown]  (Nov 25, side chat — 2 runs)
    ├── [Mac Menu Bar Model Performance Monitor]  (Nov 25, side chat — 2 runs)
    ├── [Benchmark Unsloth Inkling Throughput]  (Nov 26, side chat — 1 run)
    └── [Local LLM Serving Performance]  (Nov 26–27, side chat — 7 runs + 2 Inkling subagents)

Standalone earlier smoke test (No project):
└── [Read T3 Inkling Check File]  (Nov 22 — 1 run)

Current organization thread (TPSExperiments):
└── [Organize Throughput Experiments]  (Nov 27)
```

## Detailed Thread Index

| Thread | Project | Dates | Runs | Scope & Mapped Artifacts |
| :--- | :--- | :--- | ---: | :--- |
| [Increase Inkling Model Throughput](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/4af4c9e5-d239-417d-b2d0-94e75ede19ba) | `Research` | Nov 23–25 | 5 | Baseline Unsloth Desktop GGUF (`25–27 tok/s`) vs GGUF+DSpark (`37.9 tok/s`) vs `mlx-dspark` (`68.8–72.5 tok/s`); installed `local.inkling-mlx` LaunchAgent and Unsloth Desktop custom connection. → [Experiment 01](../experiments/01-baseline-gguf-vs-mlx/README.md) |
| [Why Inkling MLX Throughput Improved](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/f12eac18-711c-4409-9022-4083dd8178e1) | `Research` | Nov 25–26 | 26 | Core R&D thread: DFlash 2 upgrade, `inkling-bench` testbench, Council run (adaptive cap, 8b drafter, expert tiles), fixed-grid Rust/C++/Metal verifier, selector diagnostic & `K=32`, fused gate+up projections, **Turbo Candidate C** (L2-MegaMoE + `qvgo8` + GPU sampled tree), and publishing `tranquilo12/mlx-dspark` with selective upstream sync. Full exported transcript (through Run 22): [why-inkling-mlx-throughput-improved-thread.md](reports/why-inkling-mlx-throughput-improved-thread.md). → [Experiments 01–06](../README.md#experiment-ledger) |
| [Meaning of a Drafter](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/8c0a4a53-d08d-454c-b25c-d6727c668320) | `Research` | Nov 25 | 3 | Conceptual breakdown of speculative drafters (DSpark vs DFlash 2) and speedup attribution (~73.5%–75.0% from optimized fused GPU kernels, remainder from speculative drafting). |
| [Fused Gate and Up Projections](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/5011c51e-1a85-4feb-a434-6bc1551a9f41) | `Research` | Nov 25–26 | 11 | Evolved into Liquid Glass `MLXMonitor` UI polish, query snippet copy menu, dynamic multi-replica pool router (`mlx_router.py` on `:18128`), `fan_control.py`, T3 `models.json` auto-sync, and 2-replica parallel serving test prompt. Synced into `mlx-dspark/apps/MLXMonitor/`. |
| [Export Thread as Shareable Markdown](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/b0ea190f-740e-4a0f-94f2-4e49a35f20a3) | `Research` | Nov 25 | 2 | Exported [why-inkling-mlx-throughput-improved-thread.md](reports/why-inkling-mlx-throughput-improved-thread.md) (26 runs / 151 messages) and published unlisted GitHub Gist (`01eb25335ac43d7920eadfeef10c4407`). |
| [Mac Menu Bar Model Performance Monitor](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/4cebda19-b987-4286-a489-e0ba5fe8d8bb) | `Research` | Nov 25 | 2 | Built initial Swift `MLXMonitor.app` (`local.inkling-mlx.monitor`) and non-blocking boot progress hook (`on_progress`, `/health` loading telemetry) in `mlx-dspark`. |
| [Benchmark Unsloth Inkling Throughput](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/cff77e77-2cb4-4c35-b8a3-312d24368162) | `Research` | Nov 26–30 | — | Benchmarked Unsloth `llama.cpp` `b12649-mix-c7059d6` (`AD-Q4_K` + `fused` and `f_rnn` DSpark drafters) on M3 Max Metal vs `b12631` and MLX Turbo. → [Experiment 07](../experiments/07-unsloth-b12649-comparison/README.md). The later runs compared Turbo v2 and v3 on four workloads. See [Experiment 11](../experiments/11-m3max-turbo-v2-v3/README.md). |
| [Local LLM Serving Performance](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/0ae15b94-1c46-4205-96ec-bb7573be7c51) | `Research` | Nov 26–27 | 7 | Ran 2 parallel Inkling delegated subagents, built the 6-scenario serving benchmark harness (`bench/serving-bench/`), caught silent thermal throttling, and ran the 4-block + idle-start 60% fan-policy A/B experiment. → [Experiments 08–09](../experiments/08-serving-concurrency-bench/README.md) |
| [Read T3 Inkling Check File](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/300a13ed-da38-4032-b238-f438e77b9459) | `No project` | Nov 22 | 1 | Early smoke test verifying T3's `pi_inkling_local` provider against `llama.cpp` `b12629` on `:18128`. |
| [Organize Throughput Experiments](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/7700138d-9e6d-4e05-88ef-c5539f882e54) | `TPSExperiments` | Nov 27 | — | Consolidated `mlx-dspark`, harnesses, 9 bifurcated experiments, reports, and notes into `TPSExperiments`. |

## Technical Reports & Notes

- [Inkling Metal verification kernels](reports/Inkling%20Metal%20verification%20kernels.md)
- [Inkling Metal interface contract](reports/Inkling%20Metal%20interface%20contract.md)
- [Why Inkling MLX Throughput Improved (Full Transcript)](reports/why-inkling-mlx-throughput-improved-thread.md)
- Research notes: [environment.md](notes/inkling-metal-verification-kernels/environment.md) · [methods.md](notes/inkling-metal-verification-kernels/methods.md) · [routing.md](notes/inkling-metal-verification-kernels/routing.md)
