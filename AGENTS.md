# TPSExperiments — Agent Instructions

This repository (`tranquilo12/TPSExperiments`) is the companion **research archive, benchmark suite, 3-part SHA-256-locked monograph, and 3D Metal kernel explorer** for [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark).

- **End users only wanting to run models + `MLXMonitor.app` locally** should start directly from [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark) (`35 MB`).
- **Researchers and contributors working in this workspace** keep `mlx-dspark/` as a nested standalone Git checkout (`gitignored` here) via `./scripts/bootstrap.sh`.

---

## 1. Local Runtime & MLX UI (`mlx-dspark/`)

For all local model installs, model swaps, `MLXMonitor.app` builds, Pool Router (`:18128`) management, and verification procedures, follow **`mlx-dspark/AGENTS.md`** as the single source of truth.

Quick summary from the workspace root:

| Task | Command |
| :--- | :--- |
| Clone / check nested `mlx-dspark/` checkout | `./scripts/bootstrap.sh` |
| Install server + native MegaMoE + router + `MLXMonitor.app` + live verify | `./mlx-dspark/scripts/install.sh --model OpenUncensored/Inkling-2-Mini-Uncensored --verify` |
| Interactive zero-prereq MacBook quickstart | `./mlx-dspark/scripts/quickstart.sh` |
| Rebuild/restart `MLXMonitor.app` UI only | `./mlx-dspark/apps/MLXMonitor/build_app.sh` |
| Run full live verification gate (`:18129`, `:18128`, HUD, streaming `tok/s`) | `python3 mlx-dspark/scripts/doctor.py` |

### Canonical Inkling-2-Mini Checkpoints (Turbo v3 `qvgo8` + `DFlash 2`)
- **Base model:** `thinkingmachines/Inkling-2-Mini` (`~21 GB` active RAM)
- **Abliterated default:** `OpenUncensored/Inkling-2-Mini-Uncensored` (`~21 GB`, identical native `modelopt` layout, pairs automatically with `incoai/Inkling-2-Mini-DFlash2`)
- Never pass `.gguf` targets to `mlx-dspark`; it loads `safetensors`/MLX checkpoints only.

### T3 / T3-Voice Local Provider (`Inkling Local`)
Once `:18129/health` reports `"status": "ok"`, `local.inkling-mlx.router` (`:18128`) automatically updates `$HOME/.local/share/inkling-t3/agent/models.json` with the active model ID, exposing `inkling-local/<model-id>` to T3 Code and T3-Voice (`pi_inkling_local`).

---

## 2. Research & Verification Conventions

1. **Experiment isolation:** Every new experiment lives in `experiments/NN-<slug>/{README.md,runs/}`. Always write new runs to fresh timestamped paths — never overwrite archived baseline files.
2. **4-Tier Quality Discipline:** Throughput alone never promotes a kernel. Every shipped change must pass Tier 1 (bit-exact / KL), Tier 2 (held-out PPL `<= +0.50%`), Tier 3 (sampled NLL non-inferiority `<= +0.05`), and Tier 4 (`22/22` visible task suite).
3. **Monograph verification (`docs/paper/`):**
   ```bash
   (cd docs/paper && python3 publish.py verify && python3 -m unittest test_publication)
   ```
4. **3D Metal kernel explorer (`viz/turbo-3d/`):**
   ```bash
   (cd viz/turbo-3d && npm test && npm run typecheck)
   ```
5. **Model-free benchmark & Rust ABI tests:**
   ```bash
   PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
   rustc --edition=2021 --test bench/inkling-bench/native/fixed_grid/planner.rs -o "$TMPDIR/inkling-grid-tests" && "$TMPDIR/inkling-grid-tests"
   ```

---

## 3. Repository Guardrails

- `mlx-dspark/` is a separate Git repository (`tranquilo12/mlx-dspark`, gitignored inside `TPSExperiments`). Commit each repository separately, and always leave `mlx-dspark/` clean so `local.inkling-mlx.upgrade` (`selective_upstream_sync.py`) runs cleanly.
- Do not commit machine-specific paths or credentials into `AGENTS.md`.
