#!/usr/bin/env python3
"""Generate Part II Tufte figures (CSS-themed SVG + Riso PDF) from Exp 11 JSONs.

Reads directly from:
  - experiments/11-m3max-turbo-v2-v3/runs/m3max_turbo2_final.json
  - experiments/11-m3max-turbo-v2-v3/runs/m3max_turbo3_final.json
  - experiments/11-m3max-turbo-v2-v3/runs/dcut_telemetry_0325.json
  - context-scaling & ceiling benchmarks recorded in m3max_optimization_roadmap_graph.html
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_figures as _gf  # noqa: E402
from generate_figures import c, esc, save_pair, svg_wrap  # noqa: E402

TPS_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
EXP11_RUNS = TPS_ROOT / "experiments/11-m3max-turbo-v2-v3/runs"


# ==============================================================================
# PART II, FIGURE 1: Directed Optimization Graph (Veins 1-4) + Shared Scale
# ==============================================================================
def build_part2_fig1_roadmap(t2: dict[str, Any], t3: dict[str, Any], *, themed: bool) -> str:
    c0, c1 = t2["t0"]["base_mean_tps"], t2["t1"]["base_mean_tps"]
    v2_0, v2_1 = t3["t0_summary"]["turbo2_tps"], t3["t1_summary"]["turbo2_tps"]
    v3_0, v3_1 = t3["t0_summary"]["turbo3_tps"], t3["t1_summary"]["turbo3_tps"]
    v2_ms0, v2_ms1 = t3["t0_summary"]["turbo2_ms_rd"], t3["t1_summary"]["turbo2_ms_rd"]
    v3_ms0, v3_ms1 = t3["t0_summary"]["turbo3_ms_rd"], t3["t1_summary"]["turbo3_ms_rd"]
    g0, g1 = t3["t0_summary"]["gain_pct"], t3["t1_summary"]["gain_pct"]
    cum0 = (v3_0 / c0 - 1.0) * 100.0
    cum1 = (v3_1 / c1 - 1.0) * 100.0

    W, H = 704, 654
    p: list[str] = []
    p.append(
        f'  <text x="0" y="16" font-family="{_gf.FONT_SERIF}" font-size="12.5" font-weight="600" fill="{c("ink", themed)}">'
        f'1 · Directed Optimization Roadmap (Veins 1–4)</text>'
    )
    p.append(
        f'  <text x="{W}" y="16" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.4" fill="{c("muted", themed)}">'
        f'● shipped  ·  ◉ live v3  ·  ○ opt-in  ·  × rejected</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    # Column headers
    p.append(f'  <text x="128" y="42" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">T=0 / T=1 tok/s</text>')
    p.append(f'  <text x="164" y="42" font-family="{_gf.FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">Stage / Vein Intervention</text>')
    p.append(f'  <text x="418" y="42" font-family="{_gf.FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">Measured Effect on M3 Max</text>')
    p.append(f'  <line x1="0" y1="49" x2="{W}" y2="49" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # Spine lines
    p.append(f'  <line x1="146" y1="68" x2="146" y2="200" stroke="{c("ink", themed)}" stroke-width="1.4"/>')
    p.append(f'  <line x1="146" y1="212" x2="146" y2="298" stroke="{c("ink", themed)}" stroke-width="1.1"/>')
    for sy in (248, 273, 298):
        p.append(f'  <line x1="146" y1="{sy}" x2="162" y2="{sy}" stroke="{c("ink", themed)}" stroke-width="1.0"/>')

    p.append(f'  <line x1="146" y1="298" x2="146" y2="404" stroke="{c("muted", themed)}" stroke-width="0.9" stroke-dasharray="2,2"/>')
    for ry in (338, 360, 382, 404):
        p.append(f'  <line x1="146" y1="{ry}" x2="162" y2="{ry}" stroke="{c("muted", themed)}" stroke-width="0.9" stroke-dasharray="2,2"/>')

    p.append(f'  <line x1="146" y1="404" x2="146" y2="546" stroke="{c("muted", themed)}" stroke-width="1.0" stroke-dasharray="4,3"/>')

    # Main shipped nodes
    nodes = [
        (68,  "~42",                     "Stock mlx-vlm (bf16, mlx 0.32.5)", "~7,000 launches/step · 1.85 GB fp32 head", False),
        (100, "~88",                     "mlx-dspark Fused + DFlash 2",      "run_qmv · packed_attention · GPU tree verify", False),
        (132, f"{c0:.2f} / {c1:.2f}",    "Candidate C (Part I anchor)",      f"{t2['t0']['base_mean_ms_rd']:.1f} ms/rd · qvgo8 · MegaMoE v1 · sampled tree", False),
        (166, f"{v2_0:.2f} / {v2_1:.2f}","Turbo v2 (paired baseline)",       f"{v2_ms0:.1f} / {v2_ms1:.1f} ms/rd · MegaMoE v2 · Q8 drafter", False),
        (206, f"{v3_0:.2f} / {v3_1:.2f}",f"Turbo v3 — Live (+{g0:.1f}% / +{g1:.1f}%)", f"{v3_ms0:.1f} / {v3_ms1:.1f} ms/rd · lossless (0.0 diff · χ²=26.5)", True),
    ]
    for ny, met, lbl, eff, hi in nodes:
        if hi:
            p.append(f'  <circle cx="146" cy="{ny}" r="6.8" fill="none" stroke="{c("teal", themed)}" stroke-width="1.5"/>')
            p.append(f'  <circle cx="146" cy="{ny}" r="3.6" fill="{c("teal", themed)}"/>')
            col, wt = c("teal", themed), "600"
        else:
            p.append(f'  <circle cx="146" cy="{ny}" r="3.6" fill="{c("ink", themed)}"/>')
            col, wt = c("ink", themed), ("600" if "v2" in lbl else "400")
        p.append(f'  <text x="128" y="{ny + 3.5}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="9.5" font-weight="{wt}" fill="{col}">{esc(met)}</text>')
        p.append(f'  <text x="164" y="{ny + 3.5}" font-family="{_gf.FONT_SERIF}" font-size="10.5" font-weight="{wt}" fill="{col}">{esc(lbl)}</text>')
        p.append(f'  <text x="418" y="{ny + 3.5}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="9.2" fill="{c("muted", themed)}">{esc(eff)}</text>')

    p.append(
        f'  <text x="164" y="224" font-family="{_gf.FONT_MONO}" font-size="8.2" fill="{c("muted", themed)}">'
        f'vs. Cand C: +{cum0:.1f}% T=0 · +{cum1:.1f}% T=1 · chat T=0 +9.6% (85.6→93.8) · long_code T=1 +11.1%</text>'
    )

    veins = [
        (248, "−1.46 ms/rd", "Vein 1 · FR-Spec 65k + Metal tree",  "Draft head 1.60→0.69 ms · tree 2.7–5.2× faster"),
        (273, "0.0 diff",    "Vein 2 · MegaMoE v3 + fusions",       "rows 1..16 (−3.15 ms @ W=12) · res/ctrl/strided"),
        (298, "+9.6% / +7.0%", "Vein 3 · Depth-aware D-Cut τ(d)",   "T=0 τ=0.20 · T=1 τ=0.08, γ=1.35 (chat +7.0%)"),
    ]
    for vy, met, lbl, eff in veins:
        p.append(f'  <circle cx="166" cy="{vy}" r="2.8" fill="{c("ink", themed)}"/>')
        p.append(f'  <text x="128" y="{vy + 3}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.8" fill="{c("muted", themed)}">{esc(met)}</text>')
        p.append(f'  <text x="176" y="{vy + 3}" font-family="{_gf.FONT_SERIF}" font-size="10.0" fill="{c("ink", themed)}">{esc(lbl)}</text>')
        p.append(f'  <text x="418" y="{vy + 3}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="9.0" fill="{c("muted", themed)}">{esc(eff)}</text>')

    # Silicon-rejected branches
    p.append(f'  <line x1="0" y1="316" x2="{W}" y2="316" stroke="{c("rule", themed)}" stroke-width="0.6"/>')
    p.append(f'  <text x="0" y="332" font-family="{_gf.FONT_MONO}" font-size="8.0" font-weight="600" fill="{c("crimson", themed)}">REJECTED</text>')
    rejected = [
        (338, "× Wide trees W=10–12 (T=0 & T=1)",         "+11.2% MoE+row cost > +5.9% accept (W=8 optimal)"),
        (360, "× FP4 LUT, BLOCK=512, ping-pong L2",       "+1.2 to +3.3 ms (const stall · reg spill · L2 thrash)"),
        (382, "× Smart lookup copy (min_n=8, W≤16)",      "−1.7 to −16.5 tok/s (DFlash 2 already 5.82 accept)"),
        (404, "× Direct per-thread KV8 V-dequant",        "+2.1 ms @ 16k vs. cooperative kstage + vstage"),
    ]
    for ry, lbl, eff in rejected:
        p.append(f'  <text x="164" y="{ry + 3}" font-family="{_gf.FONT_SERIF}" font-size="9.8" fill="{c("crimson", themed)}">{esc(lbl)}</text>')
        p.append(f'  <text x="418" y="{ry + 3}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="9.0" fill="{c("muted", themed)}">{esc(eff)}</text>')

    # Opt-in & Ceilings
    p.append(f'  <line x1="0" y1="422" x2="{W}" y2="422" stroke="{c("rule", themed)}" stroke-width="0.6"/>')
    p.append(f'  <text x="0" y="438" font-family="{_gf.FONT_MONO}" font-size="8.0" font-weight="600" fill="{c("muted", themed)}">OPT-IN &amp; CEILINGS</text>')
    opt_nodes = [
        (450, "−31% KV RAM",   "Vein 4b · Global-layer KV8 (--kv-bits 8)", "800→552 MB @ 16k · 0.0 kernel parity · 100% top-1", False),
        (482, "120.8 / 106.9", "Vein 4c · Opt-in MXFP8 → NVFP4",          "L20–23 · −1.5 ms/rd · KL=0.00047 · 99.4% top-1", True),
        (514, "~130–145",      "Recalibrated M3 Max practical ceiling",   "Needs higher-acc drafter or ~28 ms/rd engine", False),
        (546, "~204",          "Theoretical 400 GB/s silicon wall",       "20.1 ms/rd (8.05 GB ÷ 400 GB/s) · zero overhead", False),
    ]
    for oy, met, lbl, eff, bold in opt_nodes:
        p.append(f'  <circle cx="146" cy="{oy}" r="3.6" fill="{c("paper", themed)}" stroke="{c("ink" if bold else "muted", themed)}" stroke-width="1.3"/>')
        p.append(f'  <text x="128" y="{oy + 3.5}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="9.2" font-weight="{"600" if bold else "400"}" fill="{c("ink" if bold else "muted", themed)}">{esc(met)}</text>')
        p.append(f'  <text x="164" y="{oy + 3.5}" font-family="{_gf.FONT_SERIF}" font-size="10.2" font-weight="{"600" if bold else "400"}" fill="{c("ink" if bold else "muted", themed)}">{esc(lbl)}</text>')
        p.append(f'  <text x="418" y="{oy + 3.5}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="9.0" fill="{c("muted", themed)}">{esc(eff)}</text>')

    # Section 2: Shared horizontal scale (0..210 tok/s)
    p.append(f'  <line x1="0" y1="572" x2="{W}" y2="572" stroke="{c("rule", themed)}" stroke-width="0.9"/>')
    p.append(f'  <text x="0" y="588" font-family="{_gf.FONT_SERIF}" font-size="11.5" font-weight="600" fill="{c("ink", themed)}">2 · Progress on One Shared Scale (T = 0.0, tokens / sec)</text>')
    p.append(f'  <text x="{W}" y="588" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.4" fill="{c("muted", themed)}">Turbo v3 = 55.4% of 400 GB/s wall · Opt-in NVFP4 = 59.2%</text>')

    ax0, ax1 = 16.0, 688.0

    def sx(v: float) -> float:
        return ax0 + (v / 210.0) * (ax1 - ax0)

    ay = 616.0
    p.append(f'  <line x1="{ax0}" y1="{ay}" x2="{ax1}" y2="{ay}" stroke="{c("rule", themed)}" stroke-width="1.0"/>')
    p.append(f'  <line x1="{ax0}" y1="{ay}" x2="{sx(v3_0):.1f}" y2="{ay}" stroke="{c("ink", themed)}" stroke-width="2.0"/>')
    p.append(f'  <line x1="{sx(v3_0):.1f}" y1="{ay}" x2="{sx(140.0):.1f}" y2="{ay}" stroke="{c("teal", themed)}" stroke-width="1.4" stroke-dasharray="4,3"/>')

    for tick in (0, 50, 100, 150, 200):
        tx = sx(tick)
        p.append(f'  <line x1="{tx:.1f}" y1="{ay}" x2="{tx:.1f}" y2="{ay + 4.5}" stroke="{c("muted", themed)}" stroke-width="0.8"/>')
        p.append(f'  <text x="{tx:.1f}" y="{ay + 15}" text-anchor="middle" font-family="{_gf.FONT_MONO}" font-size="8.2" fill="{c("muted", themed)}">{tick}</text>')

    for val, lbl, dy, anch in [
        (42.0, "Stock ~42", -12, "middle"),
        (88.0, "Fused ~88", -12, "middle"),
        (140.0, "Ceiling ~140", -12, "middle"),
    ]:
        p.append(f'  <circle cx="{sx(val):.1f}" cy="{ay}" r="2.8" fill="{c("ink", themed)}"/>')
        p.append(f'  <text x="{sx(val):.1f}" y="{ay + dy}" text-anchor="{anch}" font-family="{_gf.FONT_MONO}" font-size="8.1" fill="{c("muted", themed)}">{esc(lbl)}</text>')

    p.append(f'  <circle cx="{sx(c0):.1f}" cy="{ay}" r="2.8" fill="{c("ink", themed)}"/>')
    p.append(f'  <text x="{sx(c0) - 4:.1f}" y="{ay + 29}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.1" fill="{c("muted", themed)}">Cand C {c0:.1f}</text>')

    p.append(f'  <circle cx="{sx(v3_0):.1f}" cy="{ay}" r="4.4" fill="{c("teal", themed)}"/>')
    p.append(f'  <text x="{sx(v3_0):.1f}" y="{ay - 12}" text-anchor="middle" font-family="{_gf.FONT_MONO}" font-size="9.0" font-weight="600" fill="{c("teal", themed)}">v3 {v3_0:.2f}</text>')

    p.append(f'  <circle cx="{sx(120.8):.1f}" cy="{ay}" r="3.2" fill="{c("paper", themed)}" stroke="{c("ink", themed)}" stroke-width="1.3"/>')
    p.append(f'  <text x="{sx(120.8):.1f}" y="{ay + 29}" text-anchor="start" font-family="{_gf.FONT_MONO}" font-size="8.1" fill="{c("ink", themed)}">NVFP4 120.8</text>')

    p.append(f'  <line x1="{sx(204):.1f}" y1="{ay - 8}" x2="{sx(204):.1f}" y2="{ay + 8}" stroke="{c("muted", themed)}" stroke-width="1.1" stroke-dasharray="2,2"/>')
    p.append(f'  <text x="{ax1}" y="{ay + 29}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.1" fill="{c("muted", themed)}">400 GB/s wall ~204</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="Part II directed optimization roadmap and shared progress scale",
        desc="Directed optimization graph covering Candidate C, Turbo v2, live Turbo v3 (113.1/105.6 tok/s), Veins 1-3, four silicon-rejected branches, opt-in KV8/NVFP4, and the 400 GB/s silicon wall.",
    )


# ==============================================================================
# PART II, FIGURE 2: Width-Latency Ladder & D-Cut GPU Masking vs. Host Truncation
# ==============================================================================
def build_part2_fig2_dcut(dcut: dict[str, Any], *, themed: bool) -> str:
    lad = dcut["ladder_ctx128"]
    chain_ms = {int(k): v for k, v in lad["chain_ms"].items()}
    comp = lad["components_m8_ms"]
    moe_ext = {m: comp[f"moe48_extrouter_M{m}"] for m in range(1, 9)}
    lm_ms = {m: comp[f"lm_head_M{m}"] for m in (1, 4, 6, 8)}

    sw0 = dcut["dcut_telemetry"]["t0"]["sweep"]
    sw1 = dcut["dcut_telemetry"]["t1"]["sweep"]
    auc0 = dcut["dcut_telemetry"]["t0"]["node_accept_auc"]
    auc1 = dcut["dcut_telemetry"]["t1"]["node_accept_auc"]

    W, H = 704, 248
    p: list[str] = []
    p.append(
        f'  <text x="0" y="16" font-family="{_gf.FONT_SERIF}" font-size="13.0" font-weight="600" fill="{c("ink", themed)}">'
        f'Why Pruning Tail Draft Rows Works: Width-Latency Ladder &amp; Zero-Sync D-Cut</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    # Panel A: Width M=1..8 vs Verify & MoE latency
    p.append(f'  <text x="0" y="42" font-family="{_gf.FONT_MONO}" font-size="8.4" font-weight="600" fill="{c("ink", themed)}">A · TARGET LATENCY VS. VERIFY WIDTH (M=1..8, CTX=128)</text>')
    ax0, ax1, ay0, ay1 = 44.0, 326.0, 60.0, 198.0

    def lx(m: int) -> float:
        return ax0 + ((m - 1) / 7.0) * (ax1 - ax0)

    def ly(ms: float) -> float:
        return ay1 - (ms / 32.0) * (ay1 - ay0)

    for yt in (0, 10, 20, 30):
        yy = ly(yt)
        p.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{c("rule", themed)}" stroke-width="0.5"/>')
        p.append(f'  <text x="{ax0 - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{yt}</text>')

    p.append(f'  <line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{c("ink", themed)}" stroke-width="0.8"/>')
    for m in range(1, 9):
        p.append(f'  <text x="{lx(m):.1f}" y="{ay1 + 12}" text-anchor="middle" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">M={m}</text>')

    # Total verify curve & MoE48 curve & lm_head flat curve
    pts_tot = " ".join(f"{lx(m):.1f},{ly(chain_ms[m]):.1f}" for m in range(1, 9))
    pts_moe = " ".join(f"{lx(m):.1f},{ly(moe_ext[m]):.1f}" for m in range(1, 9))
    pts_lm = " ".join(f"{lx(m):.1f},{ly(lm_ms[m]):.1f}" for m in (1, 4, 6, 8))
    p.append(f'  <polyline fill="none" stroke="{c("ink", themed)}" stroke-width="1.6" points="{pts_tot}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("teal", themed)}" stroke-width="1.6" points="{pts_moe}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("muted", themed)}" stroke-width="1.2" stroke-dasharray="3,2" points="{pts_lm}"/>')
    for m in range(1, 9):
        p.append(f'  <circle cx="{lx(m):.1f}" cy="{ly(chain_ms[m]):.1f}" r="2.4" fill="{c("ink", themed)}"/>')
        p.append(f'  <circle cx="{lx(m):.1f}" cy="{ly(moe_ext[m]):.1f}" r="2.4" fill="{c("teal", themed)}"/>')

    p.append(f'  <text x="{lx(1) + 2:.1f}" y="{ly(chain_ms[1]) + 13:.1f}" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("ink", themed)}">{chain_ms[1]:.1f} ms</text>')
    p.append(f'  <text x="{lx(8) - 2:.1f}" y="{ly(chain_ms[8]) - 8:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" font-weight="600" fill="{c("ink", themed)}">Total {chain_ms[8]:.2f} ms</text>')
    p.append(f'  <text x="{lx(5) + 4:.1f}" y="{ly(moe_ext[5]) + 19:.1f}" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("teal", themed)}">MoE48 {moe_ext[1]:.1f}→{moe_ext[8]:.1f} ms</text>')
    p.append(f'  <text x="{lx(8) - 2:.1f}" y="{ly(lm_ms[8]) - 6:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="7.8" fill="{c("muted", themed)}">lm_head flat ({lm_ms[1]:.2f}→{lm_ms[8]:.2f} ms)</text>')

    # Divider
    p.append(f'  <line x1="354" y1="36" x2="354" y2="{H - 8}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # Panel B: D-Cut threshold sweep (GPU Mask vs Host Truncation)
    rx0, rx1, ry0, ry1 = 398.0, 692.0, 60.0, 198.0
    p.append(f'  <text x="370" y="42" font-family="{_gf.FONT_MONO}" font-size="8.4" font-weight="600" fill="{c("ink", themed)}">B · D-CUT SIMULATED TOK/S (GPU MASK VS. HOST SYNC)</text>')

    def dx(tau: float) -> float:
        return rx0 + (tau / 0.40) * (rx1 - rx0)

    def dy(tps: float) -> float:
        return ry1 - ((tps - 95.0) / 58.0) * (ry1 - ry0)

    for yt in (100, 115, 130, 145):
        yy = dy(yt)
        p.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{c("rule", themed)}" stroke-width="0.5"/>')
        p.append(f'  <text x="{rx0 - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{yt}</text>')

    p.append(f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{c("ink", themed)}" stroke-width="0.8"/>')
    for tt in (0.0, 0.1, 0.2, 0.3, 0.4):
        p.append(f'  <text x="{dx(tt):.1f}" y="{ry1 + 12}" text-anchor="middle" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">τ={tt:.1f}</text>')

    pts_g0 = " ".join(f"{dx(e['tau']):.1f},{dy(e['sim_tps_gpu_mask']):.1f}" for e in sw0)
    pts_h0 = " ".join(f"{dx(e['tau']):.1f},{dy(e['sim_tps_host_trunc']):.1f}" for e in sw0)
    pts_g1 = " ".join(f"{dx(e['tau']):.1f},{dy(e['sim_tps_gpu_mask']):.1f}" for e in sw1)
    pts_h1 = " ".join(f"{dx(e['tau']):.1f},{dy(e['sim_tps_host_trunc']):.1f}" for e in sw1)
    p.append(f'  <polyline fill="none" stroke="{c("teal", themed)}" stroke-width="1.8" points="{pts_g0}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("crimson", themed)}" stroke-width="1.2" stroke-dasharray="3,2" points="{pts_h0}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("ink", themed)}" stroke-width="1.5" points="{pts_g1}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("muted", themed)}" stroke-width="1.1" stroke-dasharray="3,2" points="{pts_h1}"/>')

    # Shipped tau markers (0.20 @ T=0, 0.08 @ T=1)
    p.append(f'  <circle cx="{dx(0.20):.1f}" cy="{dy(141.06):.1f}" r="3.2" fill="{c("teal", themed)}"/>')
    p.append(f'  <circle cx="{dx(0.08):.1f}" cy="{dy(116.25):.1f}" r="3.2" fill="{c("ink", themed)}"/>')
    p.append(f'  <text x="{dx(0.185):.1f}" y="{dy(147.2):.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="7.9" font-weight="600" fill="{c("teal", themed)}">T=0 GPU mask (τ=0.20)</text>')
    p.append(f'  <text x="{rx1}" y="{dy(133.38) + 12:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="7.7" fill="{c("crimson", themed)}">T=0 host trunc (sync stall)</text>')
    p.append(f'  <text x="{rx1}" y="{dy(119.79) + 12:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="7.8" fill="{c("ink", themed)}">T=1 GPU mask (τ=0.08)</text>')
    p.append(f'  <text x="{rx1}" y="{dy(103.87) + 12:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="7.6" fill="{c("muted", themed)}">T=1 host trunc</text>')
    p.append(f'  <text x="370" y="{H - 8}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="8.3" fill="{c("muted", themed)}">Node acceptance AUC: {auc0:.4f} (T=0) · {auc1:.4f} (T=1) · GPU mask avoids sync</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="Target width-latency ladder and D-Cut GPU masking vs. host truncation",
        desc="Two-panel plot from dcut_telemetry_0325.json showing MoE48 linear scaling from 7.51 to 21.33 ms across M=1..8 alongside zero-sync GPU row masking outperforming host truncation.",
    )


# ==============================================================================
# PART II, FIGURE 3: Context-Length Scaling (256 -> 16,384) & Global KV8
# ==============================================================================
def build_part2_fig3_scaling(*, themed: bool) -> str:
    rows = [
        (256,   "256",   37.27, 96,  36.46, 84,  0.0042),
        (1024,  "1k",    37.41, 240, 37.73, 217, 0.0071),
        (4096,  "4k",    37.65, 416, 37.66, 348, 0.0166),
        (8192,  "8k",    38.73, 544, 38.86, 416, 0.0285),
        (16384, "16k",   39.98, 800, 40.63, 552, 0.0227),
    ]
    W, H = 704, 232
    p: list[str] = []
    p.append(
        f'  <text x="0" y="16" font-family="{_gf.FONT_SERIF}" font-size="13.5" font-weight="600" fill="{c("ink", themed)}">'
        f'Context-Length Scaling (256 → 16,384 Tokens) &amp; Global-Layer KV8 (M=8, 48 Visits)</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    # Uniform categorical x-positions for crisp legibility across 64x span
    xs = [0.0, 0.25, 0.50, 0.75, 1.0]

    # Panel A: Latency (ms)
    ax0, ax1, ay0, ay1 = 44.0, 326.0, 56.0, 186.0
    p.append(f'  <text x="0" y="42" font-family="{_gf.FONT_MONO}" font-size="8.4" font-weight="600" fill="{c("ink", themed)}">A · M=8 VERIFY LATENCY (64× CONTEXT = +2.7 ms)</text>')

    def lpy(ms: float) -> float:
        return ay1 - ((ms - 32.0) / 12.0) * (ay1 - ay0)

    for yt in (34, 38, 42):
        yy = lpy(yt)
        p.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{c("rule", themed)}" stroke-width="0.5"/>')
        p.append(f'  <text x="{ax0 - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{yt}</text>')
    p.append(f'  <line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{c("ink", themed)}" stroke-width="0.8"/>')

    pts_bms = []
    pts_kms = []
    for xi, (ctx, lbl, bms, bkb, kms, kkb, kl) in zip(xs, rows):
        xx = ax0 + xi * (ax1 - ax0)
        pts_bms.append(f"{xx:.1f},{lpy(bms):.1f}")
        pts_kms.append(f"{xx:.1f},{lpy(kms):.1f}")
        p.append(f'  <text x="{xx:.1f}" y="{ay1 + 12}" text-anchor="middle" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{lbl}</text>')
    p.append(f'  <polyline fill="none" stroke="{c("ink", themed)}" stroke-width="1.6" points="{" ".join(pts_bms)}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("teal", themed)}" stroke-width="1.6" stroke-dasharray="4,2" points="{" ".join(pts_kms)}"/>')
    for xi, (ctx, lbl, bms, bkb, kms, kkb, kl) in zip(xs, rows):
        xx = ax0 + xi * (ax1 - ax0)
        p.append(f'  <circle cx="{xx:.1f}" cy="{lpy(bms):.1f}" r="2.7" fill="{c("ink", themed)}"/>')
        p.append(f'  <circle cx="{xx:.1f}" cy="{lpy(kms):.1f}" r="2.7" fill="{c("teal", themed)}"/>')

    p.append(f'  <text x="{ax0}" y="{lpy(37.27) - 7:.1f}" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("ink", themed)}">BF16 37.3 ms</text>')
    p.append(f'  <text x="{ax1}" y="{lpy(39.98) + 28:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" font-weight="600" fill="{c("ink", themed)}">BF16 39.98 ms</text>')
    p.append(f'  <text x="{ax1}" y="{lpy(40.63) - 9:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("teal", themed)}">KV8 40.63 (+0.65 ms)</text>')
    p.append(f'  <text x="0" y="{H - 10}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="8.4" fill="{c("muted", themed)}">Only 8 global layers grow past 1k; 40 sliding target layers cap at 1,024 tokens.</text>')

    # Divider
    p.append(f'  <line x1="354" y1="36" x2="354" y2="{H - 8}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # Panel B: KV Memory (MB)
    rx0, rx1, ry0, ry1 = 402.0, 688.0, 56.0, 186.0
    p.append(f'  <text x="370" y="42" font-family="{_gf.FONT_MONO}" font-size="8.4" font-weight="600" fill="{c("ink", themed)}">B · KV CACHE FOOTPRINT (MB) &amp; KV8 SAVINGS</text>')

    def mpy(mb: float) -> float:
        return ry1 - (mb / 900.0) * (ry1 - ry0)

    for yt in (0, 250, 500, 750):
        yy = mpy(yt)
        p.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{c("rule", themed)}" stroke-width="0.5"/>')
        p.append(f'  <text x="{rx0 - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{yt}</text>')
    p.append(f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{c("ink", themed)}" stroke-width="0.8"/>')

    pts_bm = []
    pts_km = []
    for xi, (ctx, lbl, bms, bkb, kms, kkb, kl) in zip(xs, rows):
        xx = rx0 + xi * (rx1 - rx0)
        pts_bm.append(f"{xx:.1f},{mpy(bkb):.1f}")
        pts_km.append(f"{xx:.1f},{mpy(kkb):.1f}")
        p.append(f'  <text x="{xx:.1f}" y="{ry1 + 12}" text-anchor="middle" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{lbl}</text>')
    p.append(f'  <polyline fill="none" stroke="{c("ink", themed)}" stroke-width="1.6" points="{" ".join(pts_bm)}"/>')
    p.append(f'  <polyline fill="none" stroke="{c("teal", themed)}" stroke-width="1.8" points="{" ".join(pts_km)}"/>')
    for xi, (ctx, lbl, bms, bkb, kms, kkb, kl) in zip(xs, rows):
        xx = rx0 + xi * (rx1 - rx0)
        p.append(f'  <circle cx="{xx:.1f}" cy="{mpy(bkb):.1f}" r="2.7" fill="{c("ink", themed)}"/>')
        p.append(f'  <circle cx="{xx:.1f}" cy="{mpy(kkb):.1f}" r="2.9" fill="{c("teal", themed)}"/>')

    p.append(f'  <text x="{rx1}" y="{mpy(800) - 6:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.0" fill="{c("ink", themed)}">BF16 800 MB</text>')
    p.append(f'  <text x="{rx1}" y="{mpy(552) + 46:.1f}" text-anchor="end" font-family="{_gf.FONT_MONO}" font-size="8.1" font-weight="600" fill="{c("teal", themed)}">KV8 552 MB (−248 MB / −31%)</text>')
    p.append(f'  <text x="370" y="{H - 10}" font-family="{_gf.FONT_SERIF}" font-style="italic" font-size="8.4" fill="{c("muted", themed)}">KV8 @ 16k: KL=0.0227 · 0.0 kernel parity · 100% top-1 preservation.</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="Context-length scaling and Global-layer KV8 memory savings from 256 to 16,384 tokens",
        desc="Two-panel plot showing M=8 verification latency growing only +2.7 ms across 64x context length while global KV8 reduces KV memory from 800 MB to 552 MB (-31%) at 16,384 tokens.",
    )


def main() -> None:
    t2 = json.loads((EXP11_RUNS / "m3max_turbo2_final.json").read_text(encoding="utf-8"))
    t3 = json.loads((EXP11_RUNS / "m3max_turbo3_final.json").read_text(encoding="utf-8"))
    dcut = json.loads((EXP11_RUNS / "dcut_telemetry_0325.json").read_text(encoding="utf-8"))
    print(f"Generating 3 Part II Tufte figures into {OUT_DIR} ...")
    save_pair("part2-fig1-roadmap-spine", build_part2_fig1_roadmap, t2, t3)
    save_pair("part2-fig2-dcut-ladder", build_part2_fig2_dcut, dcut)
    save_pair("part2-fig3-context-scaling", build_part2_fig3_scaling)
    print("Done.")


if __name__ == "__main__":
    # The original layouts remain available to import for historical comparisons.
    # Route direct invocation through the same evidence checks as the manuscripts.
    from pathlib import Path
    import subprocess
    import sys

    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "publish.py"), "figures"], check=True)
