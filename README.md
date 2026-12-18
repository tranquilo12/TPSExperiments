<div align="center">

# TPSExperiments

**113+ tok/s local LLM inference on Apple Silicon — Metal kernel research, a native macOS Liquid Glass menu bar HUD, and reproducible throughput benchmarks.**

<p>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/M3_Max_Decode-113.05_tok%2Fs-0969da?style=flat-square&labelColor=1f2328" alt="113.05 tok/s on M3 Max"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Apple_Silicon-M1_%E2%80%93_M4-3d444d?style=flat-square&labelColor=1f2328" alt="Apple Silicon M1-M4"></a>
  <a href="#mlxmonitor-ui"><img src="https://img.shields.io/badge/MLXMonitor-macOS_26%2B_SwiftUI-3d444d?style=flat-square&labelColor=1f2328" alt="MLXMonitor macOS 26+ SwiftUI"></a>
  <a href="#running-models-and-clients"><img src="https://img.shields.io/badge/APIs-OpenAI_%2B_Anthropic-3d444d?style=flat-square&labelColor=1f2328" alt="OpenAI and Anthropic APIs"></a>
  <a href="#technical-monograph"><img src="https://img.shields.io/badge/Papers-3--Part_SHA--256_Locked-3d444d?style=flat-square&labelColor=1f2328" alt="3-Part SHA-256 Locked Papers"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#mlxmonitor-ui">MLXMonitor UI</a> &nbsp;·&nbsp;
  <a href="#running-models-and-clients">Run a Model</a> &nbsp;·&nbsp;
  <a href="#verified-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#interactive-3d-metal-kernel-explorer">3D Kernel Viz</a> &nbsp;·&nbsp;
  <a href="#technical-monograph">Papers</a> &nbsp;·&nbsp;
  <a href="#experiment-ledger">Experiment Ledger</a> &nbsp;·&nbsp;
  <a href="#troubleshooting">Troubleshooting</a>
</p>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/throughput-ladder-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/throughput-ladder-light.png">
  <img alt="Inkling-2-Mini Throughput Ladder on Apple M3 Max: 29.82 tok/s GGUF and 30.20 tok/s Stock MLX up to 113.05 tok/s Greedy and 105.60 tok/s Sampled with Turbo v3" src="docs/assets/throughput-ladder-light.png" width="920">
</picture>

</div>

---

## Overview

`TPSExperiments` pairs a **production local Apple Silicon inference stack** with **15+ isolated, quality-gated kernel experiments** that pushed [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) from `30.20 tok/s` (stock MLX) to **`113.05 tok/s` greedy / `105.60 tok/s` sampled** (`3.74×` speedup, plus `+1.74%` paired gain from the `49k` empirical shortlist) on an Apple M3 Max — with **zero** regression across a 4-tier quality suite.

| Component | What It Gives You | Location |
| :--- | :--- | :--- |
| **Inference Runtime (`mlx-dspark`)** | Native C++/Metal `MegaMoESConvOp v3`, `qvgo8` mixed precision, `DFlash 2` speculative decoding, `49k` empirical FR-Spec shortlist, and lossless One-Sync GPU Sampled Tree | [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark) (`mlx-dspark/`) |
| **macOS Menu Bar HUD (`MLXMonitor.app`)** | Native SwiftUI Liquid Glass menu bar monitor with live `t/s` trace, draft acceptance pips, GPU power/utilization chart, Unified Memory bar, `+ Parallel` spawning, and one-click snippet copy | `mlx-dspark/apps/MLXMonitor/` |
| **Pool Router (`mlx-pool-router`)** | Local `:18128` OpenAI + Anthropic proxy with auto-discovery (`:18129+`), prefix-sticky routing, multi-replica fan guard, and T3 Code / T3-Voice model sync | `mlx-dspark/apps/MLXMonitor/router/` |
| **3D Metal Kernel Explorer (`turbo-3d`)** | Interactive Three.js visualization of all 7 optimization mechanisms with an 11-chapter Guided Story Mode and provenance-tagged telemetry | [`viz/turbo-3d/`](viz/turbo-3d/README.md) |
| **Papers & Experiment Ledger** | 3-part SHA-256-locked monograph (`MD` + `PDF`), raw run logs, quality gates, and reproducible `KEEP / REJECT` verdicts | [`docs/paper/`](docs/paper/README.md) · [`experiments/`](#experiment-ledger) |

---

## Quick Start

Go from a fresh Apple Silicon MacBook to a running `113 tok/s` local OpenAI/Anthropic server and macOS menu bar HUD in under three minutes.

### Prerequisites

| Requirement | Minimum | Recommended | Notes |
| :--- | :--- | :--- | :--- |
| **Hardware** | Apple Silicon (M1 / M2 / M3 / M4) | M3 Max / M4 Max (30–40 GPU cores) | Metal unified memory architecture |
| **Unified Memory** | `32 GB` (1 Inkling-2-Mini replica, `~21 GB` active) | `64–128 GB` (`2+` parallel replicas) | Spawning `+ Parallel` requires `≥ 26 GB` free RAM |
| **macOS** | macOS 15+ (server + router) | **macOS 26+** (includes `MLXMonitor.app`) | Older macOS skips the Swift 6.2 Liquid Glass HUD cleanly |
| **CLI Tools** | `git`, `uv`, Xcode Command Line Tools | + `cmake` (`brew install uv cmake`) | `cmake` compiles native C++/Metal `_inkling_turbo_moe`; Python fused fallback runs if absent |

> [!NOTE]
> **How `TPSExperiments` and `mlx-dspark` fit together:** `mlx-dspark/` is a standalone Git repository ([`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark), gitignored inside `TPSExperiments`) so the daily selective upstream upgrader always operates on a clean runtime working tree. Clone both below for the full research + runtime workspace, or clone `mlx-dspark` alone if you only want the local server and menu bar UI.

### Step 1 · Clone & Install the Server, Metal Kernels, and Menu Bar UI

```bash
# Option A — Full workspace (runtime + UI + benchmarks + 3D explorer + papers)
git clone https://github.com/tranquilo12/TPSExperiments.git
cd TPSExperiments
git clone https://github.com/tranquilo12/mlx-dspark.git mlx-dspark

# Install isolated Python 3.13 venv, build native Metal MegaMoE, start :18129 LaunchAgent, and launch MLXMonitor.app
./mlx-dspark/scripts/install.sh
```

<details>
<summary><strong>Option B — Runtime &amp; Menu Bar UI only</strong> (no research archive) &amp; installer flags</summary>

```bash
git clone https://github.com/tranquilo12/mlx-dspark.git ~/.local/share/inkling-mlx/src/mlx-dspark
cd ~/.local/share/inkling-mlx/src/mlx-dspark
./scripts/install.sh
```

**Useful `install.sh` flags:**

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--model <REPO>` | `thinkingmachines/Inkling-2-Mini` | Hugging Face repo or local MLX checkpoint (e.g. `OpenUncensored/Inkling-2-Mini-Uncensored`) |
| `--precision <MODE>` | `qvgo8` | `qvgo8` (Turbo v3 default), `head8` (only `lm_head` 8-bit), or `bf16` (strict released weights) |
| `--port <PORT>` | `18129` | Primary server port |
| `--context-window <N>` | `65536` | Maximum context window tokens |
| `--reasoning-effort <LVL>` | `high` | Reasoning effort (`low`, `medium`, `high`) |
| `--offline` | off | Sets `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` when weights are already cached |
| `--no-ui` | off | Installs the server only without building `MLXMonitor.app` |
| `--no-auto-upgrade` | off | Skips installing the daily `04:15` selective upstream upgrade LaunchAgent |

</details>

### Step 2 · Start the Pool Router (`:18128`)

The pool router auto-discovers every running `mlx-dspark serve` process (`:18129`, `:18130`, …), keeps multi-turn conversations sticky to warm prefix caches, balances parallel requests, and syncs T3 Code's `Inkling Local` provider automatically.

```bash
./mlx-dspark/apps/MLXMonitor/router/install_router.sh
```

### Step 3 · Verify Everything Is Healthy

Wait for the initial model download/load (you can watch live download & warmup progress directly in the `MLXMonitor` menu bar item `● MLX 64%`), then verify:

```bash
# 1. Primary Metal worker (:18129) — confirm status="ok", mode="dflash", precision="qvgo8"
curl -s http://127.0.0.1:18129/health | python3 -m json.tool

# 2. Pool router (:18128) — confirm ready_backends >= 1 and active model ID
curl -s http://127.0.0.1:18128/health | python3 -m json.tool
```

<details>
<summary>Expected healthy response from <code>http://127.0.0.1:18129/health</code></summary>

```json
{
  "status": "ok",
  "model": "Inkling-2-Mini",
  "mode": "dflash",
  "drafter": "incoai/Inkling-2-Mini-DFlash2",
  "max_draft": "6",
  "context_window": 65536,
  "turbo": {
    "enabled": true,
    "precision": "qvgo8",
    "mega_moe_v3": true,
    "qrsg": true,
    "strided_p2": true,
    "frspec": true,
    "frspec_v": 49152,
    "frspec_table": "exp15f-empirical-v1",
    "dcut": true,
    "drafter_turbo": true
  }
}
```

</details>

### Local Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-spine-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-spine-light.png">
    <img alt="Local Apple Silicon Runtime Architecture: Clients connect to Pool Router on :18128, routing to Primary mlx-dspark worker on :18129 and on-demand Parallel replicas on :18130+, monitored by MLXMonitor.app and maintained by Selective Upgrader" src="docs/assets/architecture-spine-light.png" width="920">
  </picture>
</p>

---

## MLXMonitor UI

`MLXMonitor.app` is a zero-bloat native SwiftUI + AppKit menu bar HUD (`~/.local/share/inkling-mlx/MLXMonitor.app`, managed by `local.inkling-mlx.monitor`). It uses a zero-SwiftUI AppKit status bar renderer at idle (virtually 0% CPU) and opens a two-tile Liquid Glass popover when clicked or pinned floating on your desktop.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlxmonitor-showcase-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mlxmonitor-showcase-light.png">
    <img alt="MLXMonitor macOS Menu Bar UI showing Live Turbo v3 Detailed HUD on the left (113.1 t/s, draft pips 4.1/6, 2x2 engine spec grid, M3 Max GPU trace, Unified Memory bar) and 2x Parallel Pool with One-Click Query Snippets on the right" src="docs/assets/mlxmonitor-showcase-light.png" width="920">
  </picture>
</p>

<br>

<p align="center">
  <img src="docs/assets/mlxmonitor-live.gif" alt="Animated walkthrough of MLXMonitor.app: idle ready state, prompt prefill progress, live Turbo v3 speculative decoding at 113 t/s with animated draft pips and GPU trace, and one-click curl and Claude Code snippet drawer" width="440">
</p>
<p align="center"><sub><i>Live inference lifecycle in <code>MLXMonitor.app</code>: idle ready → prompt prefill → live Turbo v3 streaming with draft acceptance pips → one-click <code>curl</code> / <code>Claude</code> snippet drawer.</i></sub></p>

### Menu Bar States & Controls

| Surface | What You See / Do |
| :--- | :--- |
| **Menu Bar Readout** | `● MLX 21G` (ready idle) · `● 113 t/s` (live decode) · `● pf 78%` (prefilling) · `● 2× 214 t/s` (parallel pool) · `● MLX 64%` (downloading / loading) · `○ MLX` (stopped) |
| **Live Telemetry & Pips** | Real-time scrubbable `t/s` curve, per-round speculative `DRAFT` acceptance pips (`4.1 / 6`), and Apple Silicon GPU utilization (`%`) or power (`W`) trace |
| **One-Click Query Snippets** | Click the copy icon on any instance to reveal and copy ready-to-run **`curl`**, **`Python`**, **`URL`**, or **`Claude`** (`ANTHROPIC_BASE_URL`) commands |
| **`+ Parallel` Spawning** | Launches an independent replica on `:18130+` (gated on `≥ 26 GB` free RAM & normal memory pressure); automatically joins the `:18128` router pool and arms thermal fan policy |
| **Instance & HUD Controls** | `Compact / Detailed` density toggle (reveals 2×2 drafter/context/kernel/cache grid), `Pin` floating HUD window, `Eject` (unload weights, free RAM), `Restart`, open server log, and `Quit` |

To rebuild or restart `MLXMonitor.app` without touching the running inference server:

```bash
./mlx-dspark/apps/MLXMonitor/build_app.sh
```

---

## Running Models and Clients

Always point clients at the **Pool Router (`http://127.0.0.1:18128`)** so requests automatically pick up active models, warm prefix caches, and parallel replicas.

### Recommended Models

| Model | Hugging Face Repo | Active RAM | Turbo v3 + DFlash 2 | Notes |
| :--- | :--- | ---: | :---: | :--- |
| **Inkling-2-Mini (Base)** | `thinkingmachines/Inkling-2-Mini` | `~21 GB` | Yes | Default installed by `install.sh`; pairs automatically with `incoai/Inkling-2-Mini-DFlash2` |
| **Inkling-2-Mini (Abliterated)** | `OpenUncensored/Inkling-2-Mini-Uncensored` | `~21 GB` | Yes | Pure directional abliteration with identical native `modelopt` layout (`1,244` tensors); full Turbo v3 stack |
| **Other MLX Registry Models** | e.g. `mlx-community/Qwen3.8-27B-4bit`, `mlx-community/Qwen3-14B-8bit`, `mlx-community/gemma-4-12B-it-8bit`, `LiquidAI/LFM2.5-8B-A1B-MLX-bf16` | Varies | Auto-paired drafter | Auto-resolves DFlash 2 / DSpark drafters from `mlx-dspark`'s registry (`safetensors`/MLX only — not GGUF) |

### Switching Models Cleanly

When swapping models on `:18129`, cleanly unload the existing GPU process first so macOS `launchctl` never hits bootstrap error 5 during teardown:

```bash
UID_NUM="$(id -u)"
launchctl bootout "gui/$UID_NUM/local.inkling-mlx" 2>/dev/null || true
while launchctl print "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1; do sleep 0.5; done

# Example: switch to the abliterated Inkling-2-Mini checkpoint (add --offline once cached)
./mlx-dspark/scripts/install.sh --model OpenUncensored/Inkling-2-Mini-Uncensored
```

### Connect Your Client

#### `curl` (OpenAI Chat Completions · Streaming)

```bash
curl http://127.0.0.1:18128/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain why keeping K in BF16 prevents attention routing flips."}],
    "stream": true
  }'
```

*(Replace `"Inkling-2-Mini"` with `"Inkling-2-Mini-Uncensored"` if you loaded the abliterated checkpoint — check `curl -s http://127.0.0.1:18128/v1/models` for the exact active model ID.)*

#### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18128/v1", api_key="local")
stream = client.chat.completions.create(
    model="Inkling-2-Mini",
    messages=[{"role": "user", "content": "Write a minimal Metal reduction kernel."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

#### Claude Code (Native Anthropic `/v1/messages` API)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18128 claude
```

#### T3 Code / T3-Voice (`Inkling Local`)

No manual configuration is needed once the router is running on `:18128`: `local.inkling-mlx.router` automatically updates `~/.local/share/inkling-t3/agent/models.json` with every ready model ID, exposing `inkling-local/<model-id>` directly in T3 Code and T3-Voice.

---

## Verified Benchmarks

All headline figures were measured on an **Apple M3 Max** (16-core CPU, 40-core GPU, 128 GB unified memory, AC power, quiet host) and SHA-256-locked in [`docs/paper/publication.lock.json`](docs/paper/publication.lock.json).

| Configuration | `T = 0` Mean | `T = 0` Chat | `T = 1` Mean | Round Time (`T = 0`) | 4-Tier Quality Gate | Source |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| Unsloth GGUF (`llama.cpp b12629` + `ngram-mod`) | `29.82 tok/s` | — | `26.48 tok/s` | — | Reference GGUF | [Exp 10](experiments/10-unified-single-stream-baseline/README.md) |
| Stock MLX (`bf16`, no drafter) | `30.20 tok/s` | — | `30.21 tok/s` | `33.13 ms` | Exact baseline | [Exp 10](experiments/10-unified-single-stream-baseline/README.md) |
| Fused Metal (no drafter) | `46.94 tok/s` | — | `46.77 tok/s` | `21.32 ms` | Bit-exact | [Exp 10](experiments/10-unified-single-stream-baseline/README.md) |
| Fused Metal + DSpark (cap 5) | `74.41 tok/s` | — | `67.70 tok/s` | `41.06 ms` | Bit-exact | [Exp 10](experiments/10-unified-single-stream-baseline/README.md) |
| Fused Metal + DFlash 2 (cap 7) | `96.52 tok/s` | — | `80.69 tok/s` | `45.92 ms` | Tiers 1–3 PASS | [Exp 10](experiments/10-unified-single-stream-baseline/README.md) |
| Turbo v1 · Candidate C (`qvgo8` + MegaMoE + Tree) | `105.98 tok/s` | `84.63 tok/s` | `92.48 tok/s` | `40.39 ms` | **4/4 PASS** (`KL=0.00239`, `22/22` T4) | [Exp 06](experiments/06-turbo-megamoe-qvgo8/README.md) · [Exp 10](experiments/10-unified-single-stream-baseline/README.md) |
| **Turbo v3 (`qvgo8` + MegaMoE v3 + D-Cut)** | **`113.05 tok/s`** | **`93.82 tok/s`** | **`105.60 tok/s`** | **`35.48 ms`** | **4/4 PASS** (`KL≤0.00242`, `PPL≤0.262%`, `22/22`) | [Exp 11](experiments/11-m3max-turbo-v2-v3/README.md) |
| **+ `49k` Empirical FR-Spec Shortlist (Shipped)** | **`+1.74%`** | **`+5.37%` ext `T=1`** | **`[+1.17%, +2.30%]` ABBA** | `−25%` sub-head | **PASS** (`92.68%` vs `76.60%` chat top-16) | [Exp 15](experiments/15-upstream-and-drafter-audit/README.md) |

### Why Every Shipped Optimization Must Clear All 4 Quality Tiers

Throughput alone never ships a kernel in this repository. Every candidate must clear:
1. **Tier 1 — Kernel & Distribution Fidelity:** Bit-exact Metal parity (`max_abs = 0.0`) for lossless kernels, and KL divergence checks on mixed-precision packs.
2. **Tier 2 — Held-Out Perplexity:** Must stay within `≤ +0.50%` perplexity across 32 held-out excerpts (`PPL_TEXTS`).
3. **Tier 3 — Sampled NLL Non-Inferiority (`T = 1`):** Monte Carlo unbiasedness + 12-rollout stock-NLL bound (`≤ +0.05`).
4. **Tier 4 — End-to-End Task Suite:** Full `22/22` pass on visible code, math, reasoning, and chat probes.

> **Two findings that paid for the discipline:**
> - **Keep `k_proj` in BF16 (`qvgo8` vs naive 8-bit):** Quantizing attention keys (`k_proj`) to 8-bit spiked position-4 KL divergence by **`14.9×`** and flipped next-token choices (`compose` → `coding`). Leaving `K` in BF16 while packing `Q, V, Gate, O` at 8-bit `gs32` held `KL = 0.00239` and `22/22` Tier 4.
> - **Faster rounds can mean slower generation (Exp 12):** Quantizing layers `20–23` from `MXFP8 → NVFP4` saved `1.91 GB` RAM and trimmed round latency by `3.4%` (`35.74 → 34.53 ms`), yet net throughput **dropped `−6.13%`** (`108.94 → 102.26 tok/s`) because drafter acceptance fell `−9.3%` and Tier 2 PPL failed (`+0.532%`). Rejected as default.

---

## Interactive 3D Metal Kernel Explorer

Explore every Metal kernel optimization in 3D inside [`viz/turbo-3d/`](viz/turbo-3d/README.md) — tensors render as machined 3D volumes sliced along mathematical axes (`experts`, `output tiles`, `L2 scratch slabs`, `KV heads`, `vocabulary shortlists`) synchronized to a real `35.48 ms` speculative round timeline.

<p align="center">
  <img src="docs/assets/turbo3d-tour.gif" alt="Animated 4-scene tour of viz/turbo-3d: Expert Cube route sorting, MegaMoESConvOp v3 L2 scratch buffer, selective 8-bit qvgo8 attention packing, and 1-pass packed KV attention" width="900">
</p>

```bash
cd viz/turbo-3d
npm install
npm run dev      # Opens interactive 3D explorer at http://127.0.0.1:5317
```

| Key | Scene | Question Answered |
| :---: | :--- | :--- |
| `0` | **Pipeline** | Where does a `35.48 ms` round spend its time across `Draft → 48 layer visits → lm_head verify`? |
| `1` | **Expert cube** | How does `turbo_route` compact 40 routes into ~22 shared `run_tile<V≤4>` passes across 32 persistent grid slots? |
| `2` | **L2 scratch** | How do 6 dispatches share one `741,376 B` scratch buffer — and why did shared-input Exp 05 lose? |
| `3` | **qvgo8** | Why can `Q, Gate, V, O` drop to 8-bit `gs32` while `K` must stay 16-bit BF16? |
| `4` | **Packed attention** | How do `R` verify rows sweep the KV cache in 1 shared pass instead of `3R` vector SDPA passes? |
| `5` | **lm_head** | How do 8-bit head sharing (`−521 MB`), `49k` frequency shortlists, and GPU D-Cut prune the `201k`-row head? |
| `6` | **Speed ceiling** | Why did `NVFP4` on layers `20–23` make rounds faster (`34.53 ms`) yet output slower (`102.26 tok/s`)? |

Press **`G`** for the 11-chapter Guided Story Mode, **`Space`** to play/pause, **`B`** for Before/After kernel diff, **`E`** to explode volumes, and **`T`** to toggle Dark/Light theme.

<details>
<summary>View full-resolution <code>viz/turbo-3d</code> Retina screenshot (Dark &amp; Light adaptive)</summary>

<br>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/turbo3d-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/turbo3d-light.png">
    <img alt="viz/turbo-3d Scene 1 Expert Cube in Retina resolution" src="docs/assets/turbo3d-light.png" width="920">
  </picture>
</p>

</details>

---

## Technical Monograph

The complete Inkling-2-Mini engineering record is published as a three-part technical series under [`docs/paper/`](docs/paper/README.md). Every figure and claimed metric is deterministically extracted from raw runs and verified against [`publication.lock.json`](docs/paper/publication.lock.json) (zero GPU required to verify).

| Part | Title | Coverage | Formats |
| :---: | :--- | :--- | :--- |
| **I** | **Chasing 100 TPS on Metal** | Unified `29.8 → 105.98 tok/s` sweep, kernel fusion vs drafter ablation, `qvgo8` KL spotlight, rejected shortcuts (Exp 01–10) | [Markdown](docs/paper/chasing-100-tps-on-metal.md) · [PDF](docs/paper/chasing-100-tps-on-metal.pdf) |
| **II** | **Turbo v2/v3, D-Cut, and 16k Scaling on Metal** | `MegaMoESConvOp v3`, cumulative GPU D-Cut, `107.84 → 113.05 tok/s` (`+4.83%`), KV8 & 16k context scaling (Exp 11) | [Markdown](docs/paper/m3max-turbo-v2-v3.md) · [PDF](docs/paper/m3max-turbo-v2-v3.pdf) |
| **III** | **Finding the Ceiling on Metal** | L20–23 NVFP4 quality ceiling, batched MoE expert union limits, `ste_bf16` distillation audit, `49k` empirical FR-Spec shortlist (Exp 12–15) | [Markdown](docs/paper/m3max-ceilings-and-shortlists.md) · [PDF](docs/paper/m3max-ceilings-and-shortlists.pdf) |

Verify all manuscripts, figures, and extracted metrics against the lock file:

```bash
cd docs/paper && python3 publish.py verify && python3 -m unittest test_publication
```

---

## Experiment Ledger

Every experiment is self-contained under `experiments/NN-<slug>/` with its hypothesis, exact reproduction command, raw artifacts, quality gates, and final verdict.

### Inkling-2-Mini Series (`01–15` · Published)

| # | Experiment | Date | Headline Result (M3 Max) | Quality Gate | Verdict | Report |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | Baseline: Unsloth GGUF vs `mlx-dspark` (`bf16`, DSpark, DFlash 2, `tb8`) | Nov 23–25 | `bf16` + DFlash 2: **`102.44 tok/s`** `T=0` (`129.67` code, `70.53` chat) vs `56.75` DSpark & `25–38` GGUF; `tb8` fell to `88.97` | `bf16` T1–3 **PASS** (`20/22` T4); `tb8` **FAIL** T2 | **KEEP** `bf16` + DFlash 2; **REJECT** `tb8` | [Read](experiments/01-baseline-gguf-vs-mlx/README.md) |
| **02** | Council: Adaptive Cap, 8-bit Drafter, Larger Expert Tile | Nov 25 | Adaptive cap `+1.6%` (CI crossed 0); larger tile **`+16.7–19.5%` slower**; 8b drafter `+1.2%` / `−3.0%` math | `22/22` T4, NLL `+0.0144` | **REJECT** all three; **KEEP** cap 7 + 4b DFlash 2 | [Read](experiments/02-council-adaptive-cap-and-tiles/README.md) |
| **03** | Fixed-Grid Metal Verifier (Rust planner + 32-slot schedule) | Nov 25 | Saved `1.64%–2.47%` width-8 verify time (missed `3%` gate) | Bit-exact logits & `24/24` pairs | **REJECT** (keep 64-slot) | [Read](experiments/03-fixed-grid-metal-verifier/README.md) |
| **04** | Chat Selector Ceiling & DFlash 2 Width `K=16` vs `K=32` | Nov 25 | `K=16` optimistic replay `52–75 tok/s`; `K=32` real decode `47–72 tok/s` | `K=32` NLL `+0.058` (**FAIL** `> 0.05`) | **KEEP** `K=16`; **REJECT** `K=32` | [Read](experiments/04-chat-selector-and-k32/README.md) |
| **05** | Fused Expert Gate & Up Metal Projections | Nov 25 | Shared-input & split-SIMD **slower**; joined-grid flat (`−0.3%` to `+2.0%`, missed `3%` gate) | Bit-exact & `36/36` pairs | **REJECT** | [Read](experiments/05-fused-gate-up-projections/README.md) |
| **06** | Turbo MegaMoE + `qvgo8` + One-Sync GPU Sampled Tree | Nov 25 | Cand C: **`105.45 tok/s`** `T=0` (`+9.2%`, `40.76 ms/rd`), **`90.11 tok/s`** `T=1` (`+9.0%`) | T1–4 **PASS** (`KL=0.00239`, `0` large, `22/22`) | **SHIPPED** in `mlx-dspark` | [Read](experiments/06-turbo-megamoe-qvgo8/README.md) |
| **07** | Unsloth `llama.cpp b12649` Metal Benchmark (`AD-Q4_K` + DSpark) | Nov 26 | `40.99 tok/s` short code (`+8.2%`), `38.40 / 34.80` `inkling-bench`; 4k prefill `−16%` | Both drafters loaded cleanly | **KEEP** MLX Turbo (`2.7×` faster) | [Read](experiments/07-unsloth-b12649-comparison/README.md) |
| **08** | 2-Replica Parallel Serving Concurrency & Power (`S1–S6`) | Nov 26 | Warm `>2k` sticky pool: **`69.48 tok/s`**, `535 ms` TTFT p50, `4.36 tok/J`; caught thermal downclocking | `100%` OK; 10-pt hygiene PASS | **INFORMATIVE** (prefix cache + thermals dominate) | [Read](experiments/08-serving-concurrency-bench/README.md) |
| **09** | 60% Pre-Armed Fan Policy Sustained Thermal A/B | Nov 27 | `56.77` policy vs `55.43 tok/s` auto (`+2.4%`); macOS reclaimed fans at `22.5 s` past `85 °C` | `256/256` OK, 0 cached tok | **REJECT** as sustained fix | [Read](experiments/09-fan-policy-thermal-ab/README.md) |
| **10** | Unified Single-Stream Baseline Sweep (`b12629` → Cand C) | Nov 27 | `T=0 / T=1`: `29.8 / 26.5` → `30.2 / 30.2` → `74.4 / 67.7` → **`105.98 / 92.48`** | Pos-4 KL: `0.193` naive 8b vs `0.0045` Cand C | **PAPER ANCHOR (Part I)** | [Read](experiments/10-unified-single-stream-baseline/README.md) |
| **11** | Inkling Turbo v2 & v3 on M3 Max | Nov 28–29 | Turbo v3: **`113.05 tok/s`** `T=0` (`+4.83%`), **`105.60 tok/s`** `T=1` (`+4.16%`) vs v2; chat `93.82` | T1–4 **PASS** (`KL≤0.00242`, `PPL≤0.262%`, `22/22`) | **KEEP** Turbo v3 (`fcc1d88`) | [Read](experiments/11-m3max-turbo-v2-v3/README.md) |
| **12** | NVFP4 (`L20–23`) Quality Bench & 100%-Accounted Verify Floor | Dec 1 | NVFP4 saved `1.91 GB` RAM but slowed decode (`−6.13%` `T=0`, `−3.29%` `T=1`); verify reconciled `0.11–1.17%` | NVFP4 **FAIL** T2 (`+0.532%`) & T4 (`21/22`) | **REJECT** NVFP4 default | [Read](experiments/12-nvfp4-and-chat-probes/README.md) |
| **13** | Batched Speculation & MoE Expert-Union Micro-Probe | Dec 1 | Mixed `B=4` hit `46.1–51.5` distinct experts (`95.8% > 32`), clearing `0/144` clean configs | `slots_cap=32` bit-exact (`0.0` diff) | **ARCHIVE** Exp 13A; **KEEP** Turbo v3 | [Read](experiments/13-turbo-v3-batched-spec/README.md) |
| **14** | DFlash 2 Dual-Target Drafter Alignment (`ste_bf16` Runs 1–3) | Dec 7–10 | Base vs Uncensored gap only `0.0204 tok/rd`; Run 3 peaked `2.3171` vs `2.3200` stock (`12/12` below) | Halted at Stage 4 gate; `0` train/val overlap | **ARCHIVE** Exp 14; **KEEP** stock DFlash 2 | [Read](experiments/14-dflash2-drafter-alignment/README.md) |
| **15** | Upstream & Drafter Audit + `49k` Empirical FR-Spec (`15F`) | Dec 10–11 | `49k` shortlist (`−25%` sub-head): **`+1.74%`** paired TPS (`[+1.17%, +2.30%]` ABBA; `+5.37%` ext `T=1`) | G0/G1/F1/F2 **PASS** (`92.68%` vs `76.60%` chat) | **PROMOTED** in `mlx-dspark` (`658847c`) | [Read](experiments/15-upstream-and-drafter-audit/README.md) |

### Active Frontier (`16–19` · Qwen4-35B-A3B)

Work is actively underway porting the same paired-measurement, Metal parity, and 4-tier quality discipline to `orcarouter/Qwen4-35B-A3B-abliterated-MLX` (baseline & tap selection in `16`, DFlash 2 chain calibration in `17`, Metal kernel fusion parity & paired A/B/B/A in [`18-qwen4-kernel-fusion`](experiments/18-qwen4-kernel-fusion/README.md), and context/QA scaling in `19`).

---

## Selective Upstream Sync & Maintenance

`mlx-dspark` includes an automated selective upstream sync tool (`mlx-dspark-upgrade`) that evaluates new upstream commits from [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark) one by one in an isolated Git worktree — importing safe fixes automatically while protecting Turbo hot-path kernels and `MLXMonitor` hooks.

```bash
mlx-dspark-upgrade --check                     # Dry-run triage of new upstream commits
mlx-dspark-upgrade --apply                     # Apply safe commits, verify, and restart server
mlx-dspark-upgrade --status                    # Branch, MLX ABI version, sync log, live /health
mlx-dspark-upgrade --rollback                  # Atomic rollback to latest backup/pre-upgrade-* tag
mlx-dspark-upgrade --rebuild-native            # Rebuild _inkling_turbo_moe after an MLX update
```

### Verification & Test Commands

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"

# 1. Runtime sync invariants & router fan-control unit tests
"$PY" -m unittest mlx-dspark/tests/test_selective_sync.py -v
PYTHONPATH="mlx-dspark/apps/MLXMonitor/router" "$PY" -m unittest mlx-dspark/apps/MLXMonitor/router/test_fan_control.py -v

# 2. Model-free inkling-bench unit tests
TEST_DEPS=$(mktemp -d)
uv pip install --python "$PY" --target "$TEST_DEPS" pytest==9.0.2
PYTHONPATH="bench/inkling-bench:$TEST_DEPS" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest -q bench/inkling-bench/tests

# 3. Rust ABI tests for the fixed-grid verifier planner
rustc --edition=2021 --test bench/inkling-bench/native/fixed_grid/planner.rs -o "$TMPDIR/inkling-grid-tests" && "$TMPDIR/inkling-grid-tests"

# 4. Viz unit & type checks
(cd viz/turbo-3d && npm test && npm run typecheck)
```

---

## Repository Map

```text
TPSExperiments/
├── README.md                              # Onboarding guide, benchmarks & master ledger
├── docs/
│   ├── assets/                            # Dark/Light charts, MLXMonitor screenshots & GIFs
│   ├── paper/                             # 3-part monograph (MD + PDF), figures & SHA-256 lock
│   ├── reports/                           # Metal verification contract & engineering reports
│   ├── notes/                             # Reading list & architecture notes
│   └── threads.md                         # T3 Code research thread lineage
├── viz/
│   └── turbo-3d/                          # Interactive Three.js Metal kernel explorer (7 scenes)
├── bench/
│   ├── inkling-bench/                     # Kernel/drafter benchmarks, 4-tier quality suite & tests
│   ├── serving-bench/                     # 6-scenario concurrent serving & rootless IOReport power
│   ├── qa-harness/                        # Visible-answer QA evaluation harness
│   └── tps-suite/                         # Paired A/B/B/A measurement & GPU parity framework
├── experiments/
│   ├── 01-baseline-gguf-vs-mlx/  ...  15-upstream-and-drafter-audit/
│   └── 16-qwen4-baseline-and-tap/ ... 19-qwen4-context-and-qa/
└── mlx-dspark/                            # Nested standalone git repo (tranquilo12/mlx-dspark)
    ├── src/mlx_dspark/                    # Turbo v3 runtime (inkling_turbo.py, tree_sampling.py)
    ├── native/turbo_moe/                  # Native C++/Metal MegaMoE (_inkling_turbo_moe)
    ├── apps/MLXMonitor/                   # SwiftUI Liquid Glass menu bar HUD + router/
    └── scripts/                           # install.sh, uninstall.sh, selective_upstream_sync.py
```

### Live Local Paths (After Installation)

| Role | Path / Endpoint |
| :--- | :--- |
| Isolated Python venv (editable install) | `~/.local/share/inkling-mlx/venv` |
| Native Menu Bar App | `~/.local/share/inkling-mlx/MLXMonitor.app` (`local.inkling-mlx.monitor`) |
| Server / Router / Monitor LaunchAgents | `~/Library/LaunchAgents/local.inkling-mlx{,.router,.monitor,.upgrade}.plist` |
| Pool Router (OpenAI + Anthropic APIs) | `http://127.0.0.1:18128` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`) |
| Primary & Parallel Workers | `http://127.0.0.1:18129` (primary) · `http://127.0.0.1:18130+` (parallel) |
| Logs | `~/.local/share/inkling-mlx/{server,router,monitor,upgrade-launchd}.log` |

---

## Troubleshooting

<details>
<summary><strong><code>MLXMonitor.app</code> was skipped during install</strong></summary>

`MLXMonitor.app` targets the macOS 26 Liquid Glass SDK (`Swift 6.2+`). On macOS 15 or earlier, `install.sh` automatically skips the menu bar UI and still installs the full Turbo v3 server and native Metal kernels. You can interact with the server over `http://127.0.0.1:18128` identically.

</details>

<details>
<summary><strong><code>launchctl bootstrap</code> error 5 when switching models</strong></summary>

Large GPU processes can take 1–2 seconds to release unified memory after `launchctl bootout`. Always wait until `launchctl print "gui/$(id -u)/local.inkling-mlx"` exits non-zero before re-running `./mlx-dspark/scripts/install.sh` (see [Switching Models Cleanly](#switching-models-cleanly)).

</details>

<details>
<summary><strong><code>cmake not found</code> warning during install</strong></summary>

Install CMake via `brew install cmake` and re-run `./mlx-dspark/scripts/install.sh` (or `mlx-dspark-upgrade --rebuild-native`) to compile the native C++/Metal `_inkling_turbo_moe` extension. Without CMake, the server falls back to fused Python Metal kernels automatically.

</details>

<details>
<summary><strong><code>+ Parallel</code> button is disabled in <code>MLXMonitor</code></strong></summary>

Spawning a second `Inkling-2-Mini` replica requires at least **`26 GB` of free unified memory** and **`Normal` macOS memory pressure** so your Mac stays responsive. Close memory-heavy apps or eject unused models to enable parallel spawning.

</details>

<details>
<summary><strong>Daily <code>mlx-dspark-upgrade</code> refuses to run</strong></summary>

The selective upgrader requires a clean Git working tree inside `mlx-dspark/` before evaluating upstream commits. Check `git -C mlx-dspark status` and stash or commit any local runtime changes.

</details>

---

## Uninstall

```bash
# Stop and remove LaunchAgents (server, monitor, upgrader) while preserving venv and logs
./mlx-dspark/scripts/uninstall.sh

# Stop and remove the pool router LaunchAgent as well
launchctl bootout "gui/$(id -u)/local.inkling-mlx.router" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"

# Full cleanup (also removes ~/.local/share/inkling-mlx including venv, logs, and MLXMonitor.app)
./mlx-dspark/scripts/uninstall.sh --purge
```

---

## Adding a New Experiment

1. Create `experiments/NN-<short-slug>/{README.md,runs/}` (plus `scripts/` if custom drivers are needed).
2. Always write new runs to a **fresh timestamped folder or filename** under `runs/` — never overwrite archived baselines.
3. Record exact `mlx-dspark` git SHA, power/thermal/host state, exact command, 4-tier quality gate outcome, and a clear **KEEP / REJECT** verdict in `README.md`, then add a row to the [Experiment Ledger](#experiment-ledger).

---

## Credits & License

The production Apple Silicon runtime (`mlx-dspark/`) builds directly on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark) (MIT License) with Metal MegaMoE, `qvgo8`, D-Cut, `49k` empirical FR-Spec, and `MLXMonitor` extensions maintained at [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark).
