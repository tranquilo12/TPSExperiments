# turbo-3d

An interactive Three.js visualization of the Metal kernel optimizations that accelerated Inkling-2-Mini + DFlash 2 from `30.20` to `113.05` tokens per second on Apple Silicon (M3 Max). Tensors are rendered as machined 3D volumes sliced along mathematical axes (experts, output tiles, K-reduction blocks, quantization groups, KV heads, and vocabulary blocks) and driven by a unified round timeline (`Draft → 48 layer visits → Head verify`).

## Getting Started

```bash
cd viz/turbo-3d
npm install
npm run dev        # http://127.0.0.1:5317
npm test           # Vitest suite checking ground-truth math, D-Cut, packing & registry
npm run typecheck  # Strict TypeScript check
npm run build      # Type check + static bundle into dist/
```

## Guided Phases

The explorer starts with the clock at rest in Phase 1. Stock MLX produces one token per step at `30.20 tok/s` on the M3 Max.

| Key | Phase | Lenses |
| --- | --- | --- |
| `1` | Overhead | Overview and dispatches |
| `2` | Weight reuse | Draft tree and expert weights |
| `3` | Target fusion | Scratch buffer and packed attention |
| `4` | Precision | Attention and the shared output head |
| `5` | Draft cost | Vocabulary and draft round |
| `6` | Speed ceiling | Speed equation and the link between layers and output |

Each phase pairs a question with two views of the 3D stage. The comparison buttons select a reference run, a candidate, or a rejected change.
The card shows the measurement session and the source of each value. If you change a control, the reference values still describe the original run.
The token strip in **Draft tree** and **Draft round** shows one example. Its token count can differ from the measured mean.

- Select a slice in the architecture map at the top right. Select it again to cycle through the related phases.
- Use `[` and `]` to change phases. Press `B` to compare Before and After with the same camera, lens controls, and playback state.
- Use the arrow keys, `Home`, or `End` on the comparison buttons to select other runs.
- Open **Equation, evidence & inspect** for the live equation, test limits, camera views, and object list.
- Select **–** to fold the card. On screens up to 820 px wide, select **Card** to open the drawer.
- Press `Space` to start or pause playback. Use `←` and `→` to move one step. Press `?` for all shortcuts.
- Press `S` to switch between Guided Phases and Full Sandbox. Sandbox keeps the current scene and settings. The return restores the phase comparison.

## Share a view

**Share** copies a link with the current time. A link with `t` pauses the clock, including at `t=0`.
The scene limits playback to its time window. The inspector can pin an object if the scene contains that object.

- Guided example — `#mode=phase&phase=4&side=k8&lens=attn&t=10.5&pin=slabs:3`. The phase, run (`side`), and lens supply the defaults.
- Sandbox example — `#scene=pipeline&preset=turbo-v3&explode=0.35&ab=after&theme=light`. Existing scene links open Full Sandbox.
- Both formats support `theme`, `proj`, `speed`, camera index `v`, time in milliseconds `t`, and object `pin=field:index`.
- Guided links omit default settings. Overrides include `R`, `wl`, `dcut`, `attn`, `sl`, `l20`, `explode`, and scene options such as `o.packed-attn.keys=1024`.

## Full Sandbox views and shortcuts

| Key | View | Question & Mechanism |
| --- | --- | --- |
| `0` | Pipeline | Where does a round spend its time? Drafter + shortlist + cumulative D-Cut `row_mask`, the 48-visit looped spine (`0–5 → 6–17 ×3 → 18–23`), and shared 8-bit `lm_head` verification |
| `1` | Expert cube | Why does sorting routes cut memory traffic? `up_proj [128 × 1152 × 2304]`: `turbo_route`, `run_tile<V≤4>` multi-route passes (`Σ ceil(count/4)`), dynamic persistent grid slots (`8..32`), NVFP4 (`g_e/2688`) vs MXFP8 (`6/11` byte depth), and the interactive **Toy `2×3` stepper** (`scale=toy`) |
| `2` | L2 scratch | How do 6 dispatches share 1 scratch buffer—and why did shared-x Exp 05 lose? `MegaMoESConvOp v3` `1,478,656 B` buffer (`741,376 B` / `724 KiB` at `R=8`), 5 barrier steps, and the Exp 05 regression |
| `3` | qvgo8 | Why can `Q, Gate, V, O` drop to 8-bit `gs32` while `K` must stay 16-bit BF16? `_build_qrsg_pack` (20 sliding layers on pass 1 vs passes 2–3 / global), `"compose"` / `"coding"` (`"couple"` ground truth), and `14.9×` pos-4 KL spike |
| `4` | Packed attention | How do `R` rows sweep the KV cache in one shared pass instead of `3R` vector SDPA passes? Fused 4-tap `sconv` (`K` L2-clip `22.63`, `V` RMSNorm) on sliding layers vs `DynamicShortConvolution` (`/3`) on global layers |
| `5` | lm_head | Why does an 8-bit shortlist cut drafter logit work (`67.24%` at `65,536`, `75.43%` at `49,152`) without changing verified output? Full 201,024-row head share (`521.05 MB`), frequency-ranked shortlists (`9/24` greedy tie-shift caveat), and exact cumulative D-Cut pruning |
| `6` | Speed ceiling | Why did quantization of layers 20–23 (`MXFP8 → NVFP4`) make rounds faster (`35.74 → 34.53 ms`) yet output slower (`108.94 → 102.26 tok/s`)? Acceptance drop (`−9.3%`) + `+0.532%` PPL gate failure |

**Controls:** `0`–`6` select scene · `[` / `]` prev/next scene · `G` toggle 11-chapter **Guided Story Mode** · `Space` play/pause · `←` / `→` step across all 50 round events (`Draft + 48 visits + Verify`) or scene substeps (`1..6` in Toy `2×3` mode) · `E` explode · `B` before/after · `O` perspective/isometric snap · `R` reset camera · `T` light/dark theme · `H` hide/show HUD · `?` shortcuts & glossary · `Esc` unpin inspector or close drawers/modals. State—including exact timeline `t` (`String(s.tMs)`), view index `v`, and pinned inspector `pin`—persists in the URL hash (`#scene=...&preset=...&t=...&v=...&pin=...`).

## Provenance Tags & Operating Regimes

Every datum displays one of five provenance tags and operates inside three explicit regimes in the telemetry bar:

| Tag | Meaning |
| --- | --- |
| `measured` | Recorded directly from `docs/paper/publication.lock.json`, raw experiment JSONs, or the Part I–III papers |
| `derived` | Computed from tensor headers, `config.json`, or kernel sources (`bridge.cpp`, `inkling_kernels.py`, `inkling_turbo.py`) |
| `modelled` | Explicit roofline delta around the selected milestone at `329.1 GB/s`, or Exp 12 acceptance ratio for paired L20–23 edits |
| `brief` | Requested illustrative framing or qualitative narrative not independently logged as a hardware counter |
| `unmeasured` | Suppressed when hardware runs are absent (for example modifying `R`, `workload`, or `dcut` switches throughput to `—` rather than extrapolating impossible `tok/s`) |

**Operating regimes:**
1. **Recorded run:** All parameters match the selected milestone preset (`Stock`, `Fused`, `DFlash 2`, `Turbo v1`–`v3`, `Exp 12 · MXFP8 ref`, `Exp 12`); benchmark session and prompt scope (`long_code 4,528 vs 6,214 tok`, `PPL_TEXTS`: 32 held-out excerpts) stay visible.
2. **Visual diff:** Only `Before / After` changed from the preset's native tier; scene geometry contrasts baseline vs optimized kernels while preserving the reference preset context.
3. **What-if roofline:** Parameters diverge from recorded presets; weight traffic and roofline delta update cleanly, while unsupported `tokens/rd`, `tok/s`, and `Quality gate` become `— (unmeasured)` / `Not tested` (or `Caution (untested)` / `Risk (untested)` when inheriting a failing/caveat component such as `k8`, `broad8`, `l2023=nvfp4`, or `shortlist=49152`).

## Key Reconciled Source Facts

- **Unified `RoundModel` (`src/data/roundModel.ts`):** Every scene reads from one immutable snapshot per state change: canonical 16-node draft tree, exact `T=0` cumulative D-Cut (`i <= 1 || cumP >= tau`, ancestor-closed, Exp 11 `dcut_telemetry_0325.json`), 48 layer visits, `Σ ceil(run.count / 4)` template passes (`run_tile<V=1..4>` with 2-row NVFP4 worked dot-product arithmetic in Scene 1), `_build_qrsg_pack` pass-1 vs passes 2–3 rules, and `drafterQ8` (`BF16` `783.88 MB` on `turbo-v1`, `8-bit gs64` `429.43 MB` on `turbo-v2`/`v3`/`exp12`).
- **Paired sessions & corrected records:** `m3max_turbo2_final.json` (28 Nov) recorded `112.17 tok/s` in `35.84 ms/rd`; telemetry anchors on 29 Nov (`107.84 tok/s`, `35.80 ms/rd`) for the paired comparison against Turbo v3 (`113.05 tok/s`, `35.48 ms/rd`, `4.015 tok/rd`). `exp12-mxfp8` records the paired `MXFP8` control arm (`108.94 tok/s`, `35.74 ms/rd`, `3.894 tok/rd`) against `exp12` (`NVFP4`, `102.26 tok/s`, `34.53 ms/rd`, `3.531 tok/rd`). `unified_m3max.json` records `head8` at `21.6258% / 12.5681%` and `broad8` (`naive_tb8` `gs64` on `Q/K/V/Gate/O`, keeping `R/Sink` in BF16).
- **Kernels & dispatches:** `DISPATCH_COUNTS` tracks `16` (stock single) / `~22` (stock verify) / `8` (fused Metal) / `6` in `5` barrier-separated steps (`MegaMoESConvOp v3`). Reference baseline attention executes `3R` vector SDPA sweeps (`24` at `R=8`), while `R > 12` switches to the MLX batched GEMM path and global layers (`5, 11, 17, 23`) use `DynamicShortConvolution` (`/3`) + `fused_head_prep_strided`.

## Architecture, Accessibility & Diagnostics

```text
src/core      engine (ACES tone mapping, 3-pt lighting, idle GPU sleep, panel-aware auto-refit, WebGL fallback),
              BoxField (chamfered instanced boxes + dirty-tracked edges & recolor-only fast path),
              LineBatch (Float32-compared dirty tracking), labels (nudging + zero reflow),
              state (validated URL hash incl. t/v/pin + SSR/Node safety), theme (WCAG-AA CSS variables), SceneHost
src/data      phases (6 phases, 17 state options, 12 lenses), facts, presets, profiles (declarative control schemas), roundModel, telemetry
src/scenes    manifest (lazy code-split loaders), registry, routing, types, plus 7 modular scene files
src/ui        PhaseShell (comparison card, architecture map, playback), Sandbox HUD (keyboard-navigable radiogroups, focus-trapped modal, object jumper, WebGL-free fallback), & CSS
src/__tests__ Vitest ground-truth, scientific validity, and BoxField/LineBatch/state unit tests
```

- **Resilience & Accessibility:** Textual explanations, live telemetry, equations, glossary, custom `timeDisplay`, and inspectable object lists (`describeObject`) remain usable—and WebGL-free timeline playback continues—across all 7 scenes even if WebGL is unavailable or context-lost. Honors `prefers-reduced-motion` on initial state and keeps Arrow/Space isolated inside sliders/radiogroups.
- **Diagnostics (`?debug=1` or dev mode):** `window.__viz` exposes `info()`, `setMode()`, `setPhase()`, `setSide()`, `setLens()`, `set()`, `preset()`, `startStory()`, `stopStory()`, `storyIndex()`, `mount()`, `matrixVersions()`, `lineVersions()` (with `dropped` overflow count), `pickAt()`, `pickField()`, `tick(n)`, `labels()`, and `probe()`. Because browsers throttle `requestAnimationFrame` in hidden tabs and `BoxField` / `LineBatch` sleep at rest, use `__viz.tick(n)` in headless checks.
