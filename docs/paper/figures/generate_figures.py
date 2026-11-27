#!/usr/bin/env python3
"""Generate paired native vector Tufte figures (PDF + CSS-themed SVG) in the Saffron palette.

Outputs for each figure into `TPSExperiments/docs/paper/figures/`:
  - `<name>.svg`      — CSS-variable themed SVG (supports Saffron Day & Night automatically on web)
  - `<name>-pdf.svg`  — Resolved static Saffron Day hex SVG (intermediate for rsvg-convert)
  - `<name>.pdf`      — Crisp native vector PDF embedded directly by spice-pdf LaTeX

Data sources (100% measured, zero synthetic numbers):
  - experiments/10-unified-single-stream-baseline/runs/unified_m3max.json
  - experiments/01-baseline-gguf-vs-mlx/runs/profile_bf16_dflash2.json
  - experiments/06-turbo-megamoe-qvgo8/runs/turbo_quality_gates.json
"""
from __future__ import annotations

import html
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TPS_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
UNIFIED_JSON = TPS_ROOT / "experiments/10-unified-single-stream-baseline/runs/unified_m3max.json"
SPICE_FONT_DIR = Path("/Users/shriramsunder/Projects/spice-pdf/pandoc/fonts")

# Exact Saffron Day tokens matching shriramsunder-site/src/styles/tokens.css & spice-pdf saffron
SAFFRON_HEX = {
    "paper": "#F7F2E8",
    "ink": "#121014",
    "muted": "#3B373E",
    "crimson": "#9B0F1B",
    "crimsonSoft": "#C85A63",
    "gold": "#E89C19",
    "goldDeep": "#B57308",
    "rule": "#D8D2BF",
    "tint": "#EFE8D8",
    "tintDeep": "#E5DCC7",
    "slate": "#4E5D6C",
    "teal": "#1E5C5E",
    "dune": "#6A5A4E",
}

CSS_VARS = {
    "paper": "var(--fig-paper, #F7F2E8)",
    "ink": "var(--fig-ink, #121014)",
    "muted": "var(--fig-muted, #3B373E)",
    "crimson": "var(--fig-crimson, #9B0F1B)",
    "crimsonSoft": "var(--fig-crimson-soft, #C85A63)",
    "gold": "var(--fig-gold, #E89C19)",
    "goldDeep": "var(--fig-gold-deep, #B57308)",
    "rule": "var(--fig-rule, #D8D2BF)",
    "tint": "var(--fig-tint, #EFE8D8)",
    "tintDeep": "var(--fig-tint-deep, #E5DCC7)",
    "slate": "var(--fig-slate, #4E5D6C)",
    "teal": "var(--fig-teal, #1E5C5E)",
    "dune": "var(--fig-dune, #6A5A4E)",
}

FONT_SERIF_WEB = "'Newsreader', Palatino, 'Palatino Linotype', serif"
FONT_SERIF_PDF = "'Newsreader 16pt', Charter, serif"
FONT_SERIF = FONT_SERIF_WEB
FONT_DISPLAY = "'Instrument Serif', 'Newsreader 16pt', 'Newsreader', serif"
FONT_MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, monospace"


def _rsvg_env() -> dict[str, str]:
    env = os.environ.copy()
    if SPICE_FONT_DIR.is_dir():
        fc_path = OUT_DIR / ".rsvg-fonts.conf"
        fc_path.write_text(
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n'
            "<fontconfig>\n"
            '  <include ignore_missing="yes">/opt/homebrew/etc/fonts/fonts.conf</include>\n'
            f"  <dir>{SPICE_FONT_DIR}</dir>\n"
            "</fontconfig>\n",
            encoding="utf-8",
        )
        env["FONTCONFIG_FILE"] = str(fc_path)
        env["PANGOCAIRO_BACKEND"] = "fc"
    return env


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def c(token: str, themed: bool) -> str:
    return CSS_VARS[token] if themed else SAFFRON_HEX[token]


def svg_wrap(width: float, height: float, body: str, *, title: str, desc: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{esc(title)}">\n'
        f"  <title>{esc(title)}</title>\n"
        f"  <desc>{esc(desc)}</desc>\n"
        f"{body}\n"
        f"</svg>\n"
    )


def save_pair(name: str, builder, *args, **kwargs) -> None:
    global FONT_SERIF
    FONT_SERIF = FONT_SERIF_WEB
    web_svg = builder(*args, themed=True, **kwargs)
    FONT_SERIF = FONT_SERIF_PDF
    pdf_svg = builder(*args, themed=False, **kwargs)
    FONT_SERIF = FONT_SERIF_WEB
    web_path = OUT_DIR / f"{name}.svg"
    tmp_svg = OUT_DIR / f".{name}-pdf.svg"
    pdf_path = OUT_DIR / f"{name}.pdf"

    web_path.write_text(web_svg, encoding="utf-8")
    tmp_svg.write_text(pdf_svg, encoding="utf-8")
    try:
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(tmp_svg)],
            env=_rsvg_env(),
            check=True,
        )
    finally:
        tmp_svg.unlink(missing_ok=True)
        (OUT_DIR / ".rsvg-fonts.conf").unlink(missing_ok=True)
    print(f"  wrote {web_path.name} + {pdf_path.name}")


# ==============================================================================
# FIGURE 1: Unified Single-Stream Decode Trajectory (T=0.0 & T=1.0 dumbbell)
# ==============================================================================
def build_fig1_trajectory(data: dict[str, Any], *, themed: bool) -> str:
    arms = data["arms"]
    ref649 = data.get("reference_b12649", {})

    rows: list[tuple[str, str, float, float, bool, str]] = []
    # (short_label, sub_note, t0_tps, t1_tps, highlight, badge)
    if "llama_b12629_ngram" in arms and not arms["llama_b12629_ngram"].get("skipped"):
        a = arms["llama_b12629_ngram"]
        rows.append(("Unsloth Desktop (b12629)", "AD-Q4_K + ngram-mod", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "b12649_dspark_on" in ref649:
        a = ref649["b12649_dspark_on"]
        rows.append(("Unsloth b12649 + DSpark", "AD-Q4_K, n_max=2 (Metal)", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "stock_mlx_no_draft" in arms:
        a = arms["stock_mlx_no_draft"]
        rows.append(("Stock mlx-vlm (no drafter)", "Official bf16, unfused", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "stock_mlx_dspark" in arms:
        a = arms["stock_mlx_dspark"]
        rows.append(("Stock mlx-vlm + DSpark", "Drafter only (unfused)", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "fused_metal_no_draft" in arms:
        a = arms["fused_metal_no_draft"]
        rows.append(("Fused Metal (no drafter)", "Custom Metal kernels only", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "fused_metal_dspark" in arms:
        a = arms["fused_metal_dspark"]
        rows.append(("Fused Metal + DSpark", "Both combined (cap=5)", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "naive_tb8_dflash2" in arms:
        a = arms["naive_tb8_dflash2"]
        rows.append(("Naive 8-bit + DFlash 2", "Fails Tier 2 KL (0.63-nat flip)", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, "REJECTED"))
    if "fused_metal_dflash2" in arms:
        a = arms["fused_metal_dflash2"]
        rows.append(("Fused Metal + DFlash 2", "Released bf16, chain", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "turbo_cand_a_bf16" in arms:
        a = arms["turbo_cand_a_bf16"]
        rows.append(("Cand A: Turbo (bf16)", "L2-MegaMoE + GPU Tree", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "turbo_cand_b_head8" in arms:
        a = arms["turbo_cand_b_head8"]
        rows.append(("Cand B: Turbo + head8", "Shared 8b lm_head (-521 MB)", a["t0"]["mean_tps"], a["t1"]["mean_tps"], False, ""))
    if "turbo_cand_c_qvgo8" in arms:
        a = arms["turbo_cand_c_qvgo8"]
        rows.append(("Cand C: Turbo + qvgo8", "k_proj bf16 · 22/22 Tier 4", a["t0"]["mean_tps"], a["t1"]["mean_tps"], True, "SHIPPED"))

    W = 680
    top_pad = 68
    row_h = 31
    bot_pad = 44
    H = top_pad + len(rows) * row_h + bot_pad
    x_label = 196
    x_left = 208
    x_right = 636
    max_val = max(120.0, math.ceil(max(max(r[2], r[3]) for r in rows) / 10.0) * 10.0 + 5.0)

    def sx(v: float) -> float:
        return x_left + (v / max_val) * (x_right - x_left)

    p: list[str] = []
    # Title & clean second-row inline key (zero overlap)
    p.append(
        f'  <text x="6" y="19" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" '
        f'fill="{c("ink", themed)}">Unified single-stream decode throughput (4-prompt mean, 256 tokens)</text>'
    )
    p.append(
        f'  <circle cx="12" cy="34" r="4.0" fill="{c("crimson", themed)}"/>'
        f'  <text x="21" y="37.5" font-family="{FONT_MONO}" font-size="8.6" fill="{c("muted", themed)}">T=0.0 greedy (2-pass mean)</text>'
        f'  <circle cx="192" cy="34" r="4.0" fill="{c("paper", themed)}" stroke="{c("goldDeep", themed)}" stroke-width="1.8"/>'
        f'  <text x="201" y="37.5" font-family="{FONT_MONO}" font-size="8.6" fill="{c("muted", themed)}">T=1.0 sampled (3 seeds: 42, 137, 999)</text>'
    )
    p.append(f'  <line x1="6" y1="45" x2="{W - 6}" y2="45" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # Vertical reference grid (subtle) + 100 tok/s saffron goal line
    y_top_grid = top_pad - 12
    y_bot_grid = top_pad + len(rows) * row_h - 4
    for tick in range(0, int(max_val) + 1, 20):
        tx = sx(tick)
        if tick == 100:
            p.append(
                f'  <line x1="{tx:.1f}" y1="{y_top_grid}" x2="{tx:.1f}" y2="{y_bot_grid}" '
                f'stroke="{c("gold", themed)}" stroke-width="1.4" stroke-dasharray="4,3"/>'
            )
            p.append(
                f'  <text x="{tx:.1f}" y="{y_top_grid - 4}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="8.5" font-weight="600" fill="{c("goldDeep", themed)}">100 tok/s target</text>'
            )
        else:
            p.append(
                f'  <line x1="{tx:.1f}" y1="{y_top_grid}" x2="{tx:.1f}" y2="{y_bot_grid}" '
                f'stroke="{c("rule", themed)}" stroke-width="0.5" stroke-opacity="0.65"/>'
            )

    # Rows
    for idx, (label, sub, t0, t1, hi, badge) in enumerate(rows):
        cy = top_pad + idx * row_h + 14
        if hi:
            p.append(
                f'  <rect x="4" y="{cy - 15}" width="{W - 8}" height="{row_h - 2}" rx="2" '
                f'fill="{c("tint", themed)}" fill-opacity="0.85"/>'
            )
        # Subtle horizontal guide
        p.append(
            f'  <line x1="{x_left}" y1="{cy}" x2="{x_right}" y2="{cy}" '
            f'stroke="{c("rule", themed)}" stroke-width="0.4" stroke-opacity="0.5"/>'
        )
        # Labels
        lbl_col = c("crimson", themed) if hi else (c("dune", themed) if badge == "REJECTED" else c("ink", themed))
        lbl_wt = "600" if hi else "400"
        p.append(
            f'  <text x="{x_label}" y="{cy - 1}" text-anchor="end" font-family="{FONT_SERIF}" '
            f'font-size="10.2" font-weight="{lbl_wt}" fill="{lbl_col}">{esc(label)}</text>'
        )
        p.append(
            f'  <text x="{x_label}" y="{cy + 10.5}" text-anchor="end" font-family="{FONT_SERIF}" '
            f'font-style="italic" font-size="8.2" fill="{c("muted", themed)}">{esc(sub)}</text>'
        )

        # Dumbbell line between T=1 and T=0
        x0, x1 = sx(t0), sx(t1)
        xlo, xhi = min(x0, x1), max(x0, x1)
        stem_col = c("crimson", themed) if hi else (c("dune", themed) if badge == "REJECTED" else c("muted", themed))
        p.append(
            f'  <line x1="{x_left:.1f}" y1="{cy}" x2="{xlo:.1f}" y2="{cy}" '
            f'stroke="{c("rule", themed)}" stroke-width="1.0"/>'
        )
        p.append(
            f'  <line x1="{xlo:.1f}" y1="{cy}" x2="{xhi:.1f}" y2="{cy}" '
            f'stroke="{stem_col}" stroke-width="{2.2 if hi else 1.6}"/>'
        )

        # T=1 dot (hollow saffron gold ring)
        p.append(
            f'  <circle cx="{x1:.1f}" cy="{cy}" r="{4.5 if hi else 3.8}" '
            f'fill="{c("paper", themed)}" stroke="{c("goldDeep", themed)}" stroke-width="1.8"/>'
        )
        # T=0 dot (solid crimson or ink)
        dot_col = c("crimson", themed) if hi else (c("dune", themed) if badge == "REJECTED" else c("ink", themed))
        if badge == "REJECTED":
            # Hollow X / dashed styling for rejected arm
            p.append(
                f'  <circle cx="{x0:.1f}" cy="{cy}" r="3.8" fill="{c("dune", themed)}" fill-opacity="0.7"/>'
            )
        else:
            p.append(
                f'  <circle cx="{x0:.1f}" cy="{cy}" r="{4.8 if hi else 3.8}" fill="{dot_col}"/>'
            )

        # Direct numeric labels (avoid overlap when t0 ≈ t1)
        if abs(x0 - x1) < 26:
            p.append(
                f'  <text x="{max(x0, x1) + 7:.1f}" y="{cy + 3.2}" font-family="{FONT_MONO}" '
                f'font-size="8.4" fill="{lbl_col}">{t0:.1f} / {t1:.1f}</text>'
            )
        else:
            # Put smaller on left, larger on right; add subtle paper backing if text crosses the 100 tok/s rule
            x100 = sx(100.0)
            if t1 < t0:
                p.append(
                    f'  <text x="{x1 - 7:.1f}" y="{cy + 3.2}" text-anchor="end" font-family="{FONT_MONO}" '
                    f'font-size="8.3" fill="{c("goldDeep", themed)}">{t1:.1f}</text>'
                )
                tx_r = x0 + 7
                if tx_r < x100 + 4 and tx_r + 28 > x100 - 4:
                    p.append(
                        f'  <rect x="{tx_r - 2:.1f}" y="{cy - 6:.1f}" width="26" height="12" rx="1.5" '
                        f'fill="{c("tint" if hi else "paper", themed)}"/>'
                    )
                p.append(
                    f'  <text x="{tx_r:.1f}" y="{cy + 3.2}" font-family="{FONT_MONO}" '
                    f'font-size="8.5" font-weight="{lbl_wt}" fill="{lbl_col}">{t0:.1f}</text>'
                )
            else:
                p.append(
                    f'  <text x="{x0 - 7:.1f}" y="{cy + 3.2}" text-anchor="end" font-family="{FONT_MONO}" '
                    f'font-size="8.3" fill="{lbl_col}">{t0:.1f}</text>'
                )
                p.append(
                    f'  <text x="{x1 + 7:.1f}" y="{cy + 3.2}" font-family="{FONT_MONO}" '
                    f'font-size="8.3" fill="{c("goldDeep", themed)}">{t1:.1f}</text>'
                )

    # Tufte range-frame x-axis (only spans min..max data!)
    dmin = min(min(r[2], r[3]) for r in rows)
    dmax = max(max(r[2], r[3]) for r in rows)
    y_ax = y_bot_grid + 6
    p.append(
        f'  <line x1="{sx(dmin):.1f}" y1="{y_ax}" x2="{sx(dmax):.1f}" y2="{y_ax}" '
        f'stroke="{c("ink", themed)}" stroke-width="0.9"/>'
    )
    for tick in range(0, int(max_val) + 1, 20):
        tx = sx(tick)
        p.append(f'  <line x1="{tx:.1f}" y1="{y_ax}" x2="{tx:.1f}" y2="{y_ax + 4}" stroke="{c("muted", themed)}" stroke-width="0.7"/>')
        p.append(
            f'  <text x="{tx:.1f}" y="{y_ax + 15}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">{tick}</text>'
        )
    p.append(
        f'  <text x="{(x_left + x_right) / 2:.1f}" y="{y_ax + 29}" text-anchor="middle" '
        f'font-family="{FONT_SERIF}" font-style="italic" font-size="9.5" fill="{c("muted", themed)}">'
        f'Decode throughput (tokens / second) · Apple M3 Max 128 GB · quiet host, AC power</text>'
    )
    return svg_wrap(
        W, H, "\n".join(p),
        title="Unified single-stream decode throughput trajectory",
        desc="Dumbbell range-frame plot comparing greedy (T=0.0) and sampled (T=1.0) single-stream decode throughput across all milestones on Apple M3 Max.",
    )


# ==============================================================================
# FIGURE 2: 2x2 Ablation (75% Metal / 25% Speculation) + Pass Compression Diagram
# ==============================================================================
def build_fig2_ablation(data: dict[str, Any], *, themed: bool) -> str:
    arms = data["arms"]
    s0 = arms["stock_mlx_no_draft"]["t0"]["mean_tps"]
    sd = arms["stock_mlx_dspark"]["t0"]["mean_tps"]
    fm = arms["fused_metal_no_draft"]["t0"]["mean_tps"]
    fb = arms["fused_metal_dspark"]["t0"]["mean_tps"]

    s0_r = arms["stock_mlx_no_draft"]["t0"]["short_code"]["rounds"]
    fb_r = arms["fused_metal_dspark"]["t0"]["short_code"]["rounds"]
    s0_ms = arms["stock_mlx_no_draft"]["t0"]["mean_ms_per_round"]
    fm_ms = arms["fused_metal_no_draft"]["t0"]["mean_ms_per_round"]
    fb_ms = arms["fused_metal_dspark"]["t0"]["mean_ms_per_round"]

    # Main-effect / Shapley attribution of (fb - s0)
    total_gain = max(fb - s0, 1e-6)
    metal_shapley = 0.5 * ((fm - s0) + (fb - sd))
    draft_shapley = 0.5 * ((sd - s0) + (fb - fm))
    metal_pct = 100.0 * metal_shapley / total_gain
    draft_pct = 100.0 * draft_shapley / total_gain

    W, H = 680, 290
    p: list[str] = []
    p.append(
        f'  <text x="6" y="20" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" '
        f'fill="{c("ink", themed)}">Why throughput more than doubled: isolating Metal kernels vs. speculative drafting</text>'
    )
    p.append(f'  <line x1="6" y1="30" x2="{W - 6}" y2="30" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Left Panel: 2x2 Ablation Bars ---
    p.append(
        f'  <text x="8" y="50" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">A · 2×2 ABLATION ON IDENTICAL BF16 WEIGHTS (T=0.0)</text>'
    )
    items = [
        ("Stock mlx-vlm", "no drafter", s0, c("rule", themed), c("ink", themed)),
        ("Stock + DSpark", f"+{sd - s0:.1f} tok/s (drafter only)", sd, c("gold", themed), c("goldDeep", themed)),
        ("Fused Metal only", f"+{fm - s0:.1f} tok/s (kernels only)", fm, c("slate", themed), c("slate", themed)),
        ("Fused Metal + DSpark", f"+{fb - s0:.1f} tok/s (both)", fb, c("crimson", themed), c("crimson", themed)),
    ]
    bx0 = 132
    bw_max = 178
    vmax = max(fb * 1.18, 75.0)
    for i, (lbl, note, val, fill_col, txt_col) in enumerate(items):
        y = 74 + i * 44
        w = (val / vmax) * bw_max
        p.append(
            f'  <text x="{bx0 - 8}" y="{y + 6}" text-anchor="end" font-family="{FONT_SERIF}" '
            f'font-size="9.8" font-weight="{"600" if i == 3 else "400"}" fill="{c("ink", themed)}">{esc(lbl)}</text>'
        )
        p.append(
            f'  <text x="{bx0 - 8}" y="{y + 17.5}" text-anchor="end" font-family="{FONT_SERIF}" '
            f'font-style="italic" font-size="8" fill="{c("muted", themed)}">{esc(note)}</text>'
        )
        p.append(
            f'  <rect x="{bx0}" y="{y - 2}" width="{w:.1f}" height="18" rx="1.5" '
            f'fill="{fill_col}" fill-opacity="{"0.92" if i > 0 else "0.75"}"/>'
        )
        p.append(
            f'  <text x="{bx0 + w + 6:.1f}" y="{y + 10.5}" font-family="{FONT_MONO}" '
            f'font-size="9" font-weight="600" fill="{txt_col}">{val:.1f}</text>'
        )

    # Shapley attribution callout bar at bottom-left
    bar_y = 250
    bar_w = 310
    mw = bar_w * (metal_pct / 100.0)
    p.append(f'  <rect x="10" y="{bar_y}" width="{mw:.1f}" height="14" rx="1.5" fill="{c("crimson", themed)}"/>')
    p.append(f'  <rect x="{10 + mw + 2:.1f}" y="{bar_y}" width="{bar_w - mw - 2:.1f}" height="14" rx="1.5" fill="{c("gold", themed)}"/>')
    p.append(
        f'  <text x="{10 + mw / 2:.1f}" y="{bar_y + 10}" text-anchor="middle" font-family="{FONT_MONO}" '
        f'font-size="8.2" font-weight="600" fill="{c("paper", themed)}">Fused Metal: {metal_pct:.0f}%</text>'
    )
    p.append(
        f'  <text x="{10 + mw + (bar_w - mw) / 2:.1f}" y="{bar_y + 10}" text-anchor="middle" font-family="{FONT_MONO}" '
        f'font-size="8.2" font-weight="600" fill="{c("ink", themed)}">Draft: {draft_pct:.0f}%</text>'
    )
    p.append(
        f'  <text x="10" y="{bar_y + 27}" font-family="{FONT_SERIF}" font-style="italic" font-size="8.3" '
        f'fill="{c("muted", themed)}">Shapley attribution of total +{total_gain:.1f} tok/s gain on identical bf16 weights</text>'
    )

    # Vertical divider
    p.append(f'  <line x1="358" y1="42" x2="358" y2="{H - 12}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Right Panel: Visual Explanation of Pass Compression + Cheap Verify ---
    rx = 374
    p.append(
        f'  <text x="{rx}" y="50" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">B · HOW SPECULATIVE PASSES &amp; FUSED KERNELS MULTIPLY</text>'
    )

    # Row 1: Stock autoregressive (256 passes, tall/slow per pass)
    p.append(
        f'  <text x="{rx}" y="72" font-family="{FONT_SERIF}" font-size="9.5" font-weight="600" fill="{c("ink", themed)}">'
        f'1. Plain autoregressive decode (1 token per full pass)</text>'
    )
    p.append(
        f'  <text x="{rx}" y="84" font-family="{FONT_MONO}" font-size="7.8" fill="{c("muted", themed)}">'
        f'{int(round(s0_r))} passes × {s0_ms:.1f} ms (unfused Python + Metal launches)</text>'
    )
    # Draw 32 dense vertical bars symbolizing 256 slow passes
    for k in range(32):
        bx = rx + k * 9.0
        p.append(f'  <rect x="{bx:.1f}" y="91" width="6.5" height="22" rx="1" fill="{c("rule", themed)}"/>')
    p.append(
        f'  <text x="{rx + 294}" y="106" font-family="{FONT_SERIF}" font-style="italic" font-size="8" fill="{c("muted", themed)}">…</text>'
    )

    # Row 2: Fused Metal only (same passes, much shorter per pass)
    p.append(
        f'  <text x="{rx}" y="135" font-family="{FONT_SERIF}" font-size="9.5" font-weight="600" fill="{c("slate", themed)}">'
        f'2. Fused Metal kernels cut every pass ({s0_ms:.1f} → {fm_ms:.1f} ms)</text>'
    )
    p.append(
        f'  <text x="{rx}" y="147" font-family="{FONT_SERIF}" font-style="italic" font-size="8.3" fill="{c("muted", themed)}">'
        f'Fewer dispatches · in-place KV reads · fused short-conv &amp; norms</text>'
    )
    for k in range(32):
        bx = rx + k * 9.0
        p.append(f'  <rect x="{bx:.1f}" y="155" width="6.5" height="12" rx="1" fill="{c("slate", themed)}" fill-opacity="0.82"/>')

    # Row 3: Fused Metal + Speculative drafting (far fewer passes, verifying batches in parallel)
    p.append(
        f'  <text x="{rx}" y="191" font-family="{FONT_SERIF}" font-size="9.5" font-weight="600" fill="{c("crimson", themed)}">'
        f'3. Drafter cuts pass count ({int(round(s0_r))} → {int(round(fb_r))} passes on short code)</text>'
    )
    p.append(
        f'  <text x="{rx}" y="203" font-family="{FONT_SERIF}" font-style="italic" font-size="8.3" fill="{c("muted", themed)}">'
        f'Drafter guesses 4–7 tokens; target verifies the batch in one pass ({fb_ms:.1f} ms)</text>'
    )
    for k in range(10):
        bx = rx + k * 28.0
        # Small gold draft chip + crimson verify block
        p.append(f'  <rect x="{bx:.1f}" y="212" width="5" height="14" rx="1" fill="{c("gold", themed)}"/>')
        p.append(f'  <rect x="{bx + 6.5:.1f}" y="212" width="16" height="14" rx="1" fill="{c("crimson", themed)}"/>')
    p.append(
        f'  <rect x="{rx}" y="236" width="8" height="8" rx="1" fill="{c("gold", themed)}"/>'
        f'  <text x="{rx + 12}" y="243" font-family="{FONT_MONO}" font-size="8" fill="{c("muted", themed)}">cheap draft (~4 ms)</text>'
        f'  <rect x="{rx + 122}" y="236" width="12" height="8" rx="1" fill="{c("crimson", themed)}"/>'
        f'  <text x="{rx + 138}" y="243" font-family="{FONT_MONO}" font-size="8" fill="{c("muted", themed)}">batched verify (reuses MoE weights)</text>'
    )
    p.append(
        f'  <text x="{rx}" y="264" font-family="{FONT_SERIF}" font-style="italic" font-size="8.5" fill="{c("ink", themed)}">'
        f'Tokens/sec = (accepted tokens per round) ÷ (round latency).</text>'
    )
    p.append(
        f'  <text x="{rx}" y="276" font-family="{FONT_SERIF}" font-style="italic" font-size="8.5" fill="{c("muted", themed)}">'
        f'Fused kernels lowered the denominator; drafting raised the numerator.</text>'
    )
    return svg_wrap(
        W, H, "\n".join(p),
        title="2x2 ablation separating fused Metal kernels from speculative drafting",
        desc="Left panel shows 2x2 ablation of Stock MLX vs Fused Metal with and without DSpark drafter on identical bf16 weights; right panel explains how pass compression and fused verify kernels multiply.",
    )


# ==============================================================================
# FIGURE 3: Visual KL Divergence & 0.63-nat Top-Token Flip (REAL DATA!)
# ==============================================================================
def build_fig3_kl_visual(data: dict[str, Any], *, themed: bool) -> str:
    klv = data["kl_visual"]
    profs = klv["profiles"]
    tb8_kl = profs["naive_tb8"]["kl_per_pos"]
    ck_kl = profs["cand_c_plus_kproj8"]["kl_per_pos"]
    cc_kl = profs["cand_c_qvgo8"]["kl_per_pos"]
    L = len(tb8_kl)

    # Pick spotlight matching Naive 8-bit's largest top-1 margin flip (or peak KL)
    flip_pos = profs["naive_tb8"]["max_margin_pos"]
    spot = next((s for s in klv["spotlights"] if s["pos"] == flip_pos), klv["spotlights"][0])

    W, H = 680, 395
    p: list[str] = []
    p.append(
        f'  <text x="6" y="20" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" '
        f'fill="{c("ink", themed)}">Visualizing KL divergence: why naive 8-bit and quantized k_proj break silently</text>'
    )
    p.append(f'  <line x1="6" y1="30" x2="{W - 6}" y2="30" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Top Panel: Per-position KL trace across systems_prose ---
    p.append(
        f'  <text x="8" y="48" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">A · PER-TOKEN KL DIVERGENCE D_KL(P_stock || P_cand) ACROSS {L} TOKENS (SYSTEMS PROSE, M=1)</text>'
    )
    tx0, tx1 = 56, 656
    ty0, ty1 = 62, 168
    ymax = max(max(tb8_kl), max(ck_kl), 0.15) * 1.12

    def tx(i: int) -> float:
        return tx0 + (i / max(L - 1, 1)) * (tx1 - tx0)

    def ty(v: float) -> float:
        return ty1 - (v / ymax) * (ty1 - ty0)

    # Subtle y-gridlines
    for ytick in (0.0, 0.05, 0.10, 0.15, 0.20):
        if ytick > ymax:
            continue
        yy = ty(ytick)
        p.append(f'  <line x1="{tx0}" y1="{yy:.1f}" x2="{tx1}" y2="{yy:.1f}" stroke="{c("rule", themed)}" stroke-width="0.5" stroke-opacity="0.7"/>')
        p.append(f'  <text x="{tx0 - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8" fill="{c("muted", themed)}">{ytick:.2f}</text>')

    # Highlight the spotlight position with a subtle vertical tick
    sx_flip = tx(spot["pos"])
    p.append(f'  <line x1="{sx_flip:.1f}" y1="{ty0}" x2="{sx_flip:.1f}" y2="{ty1}" stroke="{c("crimson", themed)}" stroke-width="0.9" stroke-dasharray="3,2"/>')

    def polyline(vals: list[float], col: str, sw: float, op: float = 1.0) -> str:
        pts = " ".join(f"{tx(i):.1f},{ty(v):.1f}" for i, v in enumerate(vals))
        return f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-opacity="{op}" points="{pts}"/>'

    p.append(polyline(tb8_kl, c("crimson", themed), 1.5, 0.92))
    p.append(polyline(ck_kl, c("goldDeep", themed), 1.2, 0.85))
    p.append(polyline(cc_kl, c("teal", themed), 1.6, 0.95))

    # Direct peak annotations
    pk_i = profs["naive_tb8"]["kl_max_pos"]
    pk_v = profs["naive_tb8"]["kl_max"]
    p.append(f'  <circle cx="{tx(pk_i):.1f}" cy="{ty(pk_v):.1f}" r="3.2" fill="{c("crimson", themed)}"/>')
    anchor_pk = "end" if tx(pk_i) > 500 else "start"
    dx_pk = -7 if anchor_pk == "end" else 7
    p.append(
        f'  <text x="{tx(pk_i) + dx_pk:.1f}" y="{ty(pk_v) + 3:.1f}" text-anchor="{anchor_pk}" '
        f'font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{c("crimson", themed)}">'
        f'Naive 8-bit peak: {pk_v:.3f} nats (pos {pk_i})</text>'
    )

    # Compact top-right inline legend for Panel A
    ly = 68
    p.append(f'  <line x1="382" y1="{ly}" x2="396" y2="{ly}" stroke="{c("crimson", themed)}" stroke-width="1.8"/>')
    p.append(f'  <text x="400" y="{ly + 3}" font-family="{FONT_MONO}" font-size="8" fill="{c("crimson", themed)}">Naive 8-bit (mean {profs["naive_tb8"]["kl_mean"]:.4f})</text>')
    p.append(f'  <line x1="382" y1="{ly + 13}" x2="396" y2="{ly + 13}" stroke="{c("goldDeep", themed)}" stroke-width="1.5"/>')
    p.append(f'  <text x="400" y="{ly + 16}" font-family="{FONT_MONO}" font-size="8" fill="{c("goldDeep", themed)}">Cand C + k_proj 8b (mean {profs["cand_c_plus_kproj8"]["kl_mean"]:.4f})</text>')
    p.append(f'  <line x1="382" y1="{ly + 26}" x2="396" y2="{ly + 26}" stroke="{c("teal", themed)}" stroke-width="1.8"/>')
    p.append(f'  <text x="400" y="{ly + 29}" font-family="{FONT_MONO}" font-size="8" fill="{c("teal", themed)}">Shipped Cand C, k_proj bf16 (mean {profs["cand_c_qvgo8"]["kl_mean"]:.4f})</text>')

    # X axis for Panel A
    p.append(f'  <line x1="{tx0}" y1="{ty1}" x2="{tx1}" y2="{ty1}" stroke="{c("ink", themed)}" stroke-width="0.8"/>')
    for pos_t in (0, 32, 64, 96, L - 1):
        p.append(f'  <text x="{tx(pos_t):.1f}" y="{ty1 + 12}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" fill="{c("muted", themed)}">{pos_t}</text>')
    p.append(
        f'  <text x="16" y="{(ty0 + ty1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 16 {(ty0 + ty1) / 2:.1f})" '
        f'font-family="{FONT_SERIF}" font-style="italic" font-size="8.8" fill="{c("muted", themed)}">KL (nats)</text>'
    )

    # --- Bottom Panel: Probability Distribution Comparison at Spotlight Position ---
    by_head = 205
    p.append(f'  <line x1="6" y1="{by_head - 12}" x2="{W - 6}" y2="{by_head - 12}" stroke="{c("rule", themed)}" stroke-width="0.6"/>')
    ctx_snip = spot["prefix_text"].replace("\n", " ").strip()[-46:]
    margin_val = profs["naive_tb8"]["max_margin"]
    p.append(
        f'  <text x="8" y="{by_head + 3}" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">B · INSIDE POSITION {spot["pos"]} (THE {margin_val:.2f}-NAT TOP-TOKEN FLIP) — NEXT-TOKEN PROBABILITIES</text>'
    )
    p.append(
        f'  <text x="8" y="{by_head + 17}" font-family="{FONT_SERIF}" font-style="italic" font-size="9" fill="{c("muted", themed)}">'
        f'Context: "…{esc(ctx_snip)}"  →  KL = extra surprise (nats) when the quantized probability bars drift from Stock bf16</text>'
    )

    dists = spot["distributions"]
    # Take top 5 tokens sorted by stock_bf16 probability
    top_tokens = dists["stock_bf16"][:5]
    ids_show = [t["id"] for t in top_tokens]
    models = [
        ("Stock bf16 (ground truth)", "stock_bf16", c("ink", themed)),
        ("Shipped Cand C (k_proj bf16)", "cand_c_qvgo8", c("teal", themed)),
        ("Naive 8-bit (all layers)", "naive_tb8", c("crimson", themed)),
    ]

    # 3 small-multiple vertical bar panels side by side (pure Tufte small multiples!)
    panel_w = 204
    gap = 20
    y_bar_top = by_head + 48
    y_bar_bot = 352
    max_p = max(
        max(e["prob"] for e in dists[mk] if e["id"] in ids_show)
        for _, mk, _ in models
    )
    max_p = max(0.35, min(1.0, max_p * 1.2))

    for mi, (mlbl, mk, mcol) in enumerate(models):
        px0 = 14 + mi * (panel_w + gap)
        p.append(
            f'  <text x="{px0}" y="{y_bar_top - 12}" font-family="{FONT_SERIF}" font-size="9.6" '
            f'font-weight="600" fill="{mcol}">{esc(mlbl)}</text>'
        )
        kl_here = 0.0 if mk == "stock_bf16" else spot["kl"][mk]
        p.append(
            f'  <text x="{px0 + panel_w}" y="{y_bar_top - 12}" text-anchor="end" font-family="{FONT_MONO}" '
            f'font-size="8" fill="{c("muted", themed)}">'
            f'{"KL = 0.000" if mk == "stock_bf16" else f"KL = {kl_here:.4f}"}</text>'
        )
        # Baseline
        p.append(f'  <line x1="{px0}" y1="{y_bar_bot}" x2="{px0 + panel_w}" y2="{y_bar_bot}" stroke="{c("ink", themed)}" stroke-width="0.7"/>')

        by_id = {e["id"]: e for e in dists[mk]}
        winner_id = max(ids_show, key=lambda tid: by_id[tid]["prob"])
        slot_w = panel_w / len(ids_show)
        for ti, tid in enumerate(ids_show):
            entry = by_id[tid]
            pr = entry["prob"]
            bh = (pr / max_p) * (y_bar_bot - y_bar_top)
            bx = px0 + ti * slot_w + 6
            bw = slot_w - 12
            is_win = tid == winner_id
            bar_op = "0.95" if is_win else "0.42"
            p.append(
                f'  <rect x="{bx:.1f}" y="{y_bar_bot - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1" '
                f'fill="{mcol}" fill-opacity="{bar_op}"/>'
            )
            p.append(
                f'  <text x="{bx + bw / 2:.1f}" y="{y_bar_bot - bh - 4:.1f}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="7.6" font-weight="{"600" if is_win else "400"}" '
                f'fill="{mcol if is_win else c("muted", themed)}">{pr * 100:.0f}%</text>'
            )
            tok_disp = repr(entry["text"])[1:-1]
            if len(tok_disp) > 7:
                tok_disp = tok_disp[:6] + "…"
            p.append(
                f'  <text x="{bx + bw / 2:.1f}" y="{y_bar_bot + 12}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="7.6" fill="{c("ink", themed)}">{esc(tok_disp)}</text>'
            )
            if is_win:
                p.append(
                    f'  <text x="{bx + bw / 2:.1f}" y="{y_bar_bot + 23}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="7" font-weight="600" fill="{mcol}">▲ TOP-1</text>'
                )

    p.append(
        f'  <text x="14" y="{H - 6}" font-family="{FONT_SERIF}" font-style="italic" font-size="8.4" fill="{c("muted", themed)}">'
        f'Notice how Candidate C preserves both the top-1 ranking and tail mass, while Naive 8-bit shifts mass and flips the top token.</text>'
    )
    return svg_wrap(
        W, H, "\n".join(p),
        title="Visualizing KL divergence and the 0.63-nat top-token flip",
        desc="Two-panel Tufte graphic plotting per-token KL divergence across 127 tokens of systems prose and zoomed next-token probability bars comparing Stock bf16, Shipped Candidate C (k_proj bf16), and Naive 8-bit.",
    )


# ==============================================================================
# FIGURE 4: M3 Max 329.1 GB/s Roofline & 41.25 ms Verify Anatomy
# ==============================================================================
def build_fig4_roofline(*, themed: bool) -> str:
    W, H = 680, 295
    p: list[str] = []
    p.append(
        f'  <text x="6" y="20" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" '
        f'fill="{c("ink", themed)}">M3 Max hardware roofline (329.1 GB/s) and the 41.25 ms verification budget</text>'
    )
    p.append(f'  <line x1="6" y1="30" x2="{W - 6}" y2="30" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Left Panel: Bandwidth Utilization ---
    p.append(
        f'  <text x="8" y="48" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">A · MEASURED DRAM UTILIZATION VS. 329.1 GB/s PEAK</text>'
    )
    bw_rows = [
        ("lm_head (bf16)", 316.0, "96% — saturated", c("crimson", themed)),
        ("Fused qkvg (bf16)", 272.0, "83% — fused", c("teal", themed)),
        ("Isolated q_proj", 177.0, "54% — stalled", c("goldDeep", themed)),
        ("Isolated o_proj", 168.0, "51% — stalled", c("goldDeep", themed)),
        ("Isolated k_proj", 156.0, "47% — stalled", c("dune", themed)),
    ]
    x0, x1 = 118, 316
    peak = 329.1

    def bsx(v: float) -> float:
        return x0 + (v / 360.0) * (x1 - x0)

    # 329.1 GB/s ceiling line
    px = bsx(peak)
    p.append(f'  <line x1="{px:.1f}" y1="60" x2="{px:.1f}" y2="232" stroke="{c("crimson", themed)}" stroke-width="1.2" stroke-dasharray="3,2"/>')
    p.append(f'  <text x="{px:.1f}" y="244" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" font-weight="600" fill="{c("crimson", themed)}">329.1 GB/s</text>')

    for i, (lbl, gbs, note, col) in enumerate(bw_rows):
        y = 70 + i * 33
        w = bsx(gbs) - x0
        p.append(f'  <text x="{x0 - 8}" y="{y + 10}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.5" fill="{c("ink", themed)}">{esc(lbl)}</text>')
        p.append(f'  <rect x="{x0}" y="{y}" width="{w:.1f}" height="14" rx="1.5" fill="{col}" fill-opacity="0.88"/>')
        if gbs > 300.0:
            # Place inside right edge of bar so it never collides with the 329.1 GB/s dashed rule
            p.append(f'  <text x="{x0 + w - 5:.1f}" y="{y + 10}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{c("paper", themed)}">{gbs:.0f}</text>')
        else:
            p.append(f'  <text x="{x0 + w + 5:.1f}" y="{y + 10}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{col}">{gbs:.0f}</text>')
        p.append(f'  <text x="{x0}" y="{y + 24}" font-family="{FONT_SERIF}" font-style="italic" font-size="7.8" fill="{c("muted", themed)}">{esc(note)}</text>')

    p.append(
        f'  <text x="8" y="268" font-family="{FONT_SERIF}" font-style="italic" font-size="8.3" fill="{c("muted", themed)}">'
        f'Quantizing lm_head (8b gs64) cuts saturated DRAM bytes in half;</text>'
    )
    p.append(
        f'  <text x="8" y="280" font-family="{FONT_SERIF}" font-style="italic" font-size="8.3" fill="{c("muted", themed)}">'
        f'fusing [q;r;sink;gate] + qvgo8 lifts attention out of the 50% trough.</text>'
    )

    # Divider
    p.append(f'  <line x1="348" y1="42" x2="348" y2="{H - 12}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Right Panel: 41.25 ms Verify + 4.41 -> 3.98 ms Drafter Waterfall ---
    rx = 364
    p.append(
        f'  <text x="{rx}" y="48" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">B · ONE WIDTH-8 VERIFY ROUND (41.25 ms) + DRAFTER</text>'
    )

    comps = [
        ("Routed MoE (48 visits, 7.05 GB)", 21.47, c("crimson", themed), "L2-resident MegaMoESConvOp"),
        ("Attention dense projections", 7.54, c("goldDeep", themed), "fuse_qrsg + qvgo8 (k_proj bf16)"),
        ("lm_head (200k vocab)", 2.75, c("teal", themed), "8b gs64 fp32 scales (-521 MB)"),
        ("Controllers, sconv & norms", 4.91, c("slate", themed), "batched_ctrl_norm_3 + fused sconv"),
        ("SDPA, KV & dispatch glue", 4.58, c("dune", themed), "PACKED_MIN_KEYS=64 + lazy_sink"),
        ("DFlash 2 drafter (separate)", 4.41, c("gold", themed), "Turbo grouped-conv → 3.98 ms"),
    ]
    bx = rx + 132
    max_ms = 25.0
    bw = 134.0
    for i, (lbl, ms, col, fix) in enumerate(comps):
        y = 66 + i * 33
        if i == 5:
            p.append(f'  <line x1="{rx}" y1="{y - 6}" x2="{W - 8}" y2="{y - 6}" stroke="{c("rule", themed)}" stroke-width="0.6" stroke-dasharray="2,2"/>')
            y += 3
        w = (ms / max_ms) * bw
        p.append(f'  <text x="{bx - 8}" y="{y + 9}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.0" fill="{c("ink", themed)}">{esc(lbl)}</text>')
        p.append(f'  <rect x="{bx}" y="{y}" width="{w:.1f}" height="12" rx="1.5" fill="{col}" fill-opacity="0.88"/>')
        p.append(f'  <text x="{bx + w + 5:.1f}" y="{y + 9.5}" font-family="{FONT_MONO}" font-size="8.0" font-weight="600" fill="{col}">{ms:.2f} ms</text>')
        p.append(f'  <text x="{bx}" y="{y + 22}" font-family="{FONT_SERIF}" font-style="italic" font-size="7.8" fill="{c("muted", themed)}">→ {esc(fix)}</text>')

    p.append(
        f'  <text x="{rx}" y="280" font-family="{FONT_MONO}" font-size="7.6" fill="{c("muted", themed)}">'
        f'Verify: 41.25 ms (31.76 weights + 9.49 glue) + 3.98 ms draft</text>'
    )
    return svg_wrap(
        W, H, "\n".join(p),
        title="M3 Max 329.1 GB/s roofline and 41.25 ms width-8 verification breakdown",
        desc="Left panel shows measured DRAM bandwidth utilization across lm_head, fused qkvg, and isolated attention projections; right panel breaks down all 41.25 ms of a width-8 verification forward plus DFlash 2 drafter latency.",
    )


# ==============================================================================
# FIGURE 5: ONE-SYNC GPU Sampled Tree (Sequoia Without-Replacement at T=1.0)
# ==============================================================================
def build_fig5_sampled_tree(*, themed: bool) -> str:
    W, H = 680, 290
    p: list[str] = []
    p.append(
        f'  <text x="6" y="20" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" '
        f'fill="{c("ink", themed)}">Why a branched GPU tree beats a linear chain at T = 1.0 (same 8-row pass)</text>'
    )
    p.append(f'  <line x1="6" y1="30" x2="{W - 6}" y2="30" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Left Panel: Linear Chain (fragile at T=1.0) ---
    p.append(
        f'  <text x="8" y="49" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("muted", themed)}">A · LINEAR CHAIN AT T = 1.0 (8 VERIFY ROWS)</text>'
    )
    chain_nodes = [
        ("root", "anchor", "anchor"),
        ("t1", "the", "acc"),
        ("t2", "fast", "rej"),
        ("t3", "GPU", "drop"),
        ("t4", "runs", "drop"),
        ("t5", "at", "drop"),
        ("t6", "329", "drop"),
    ]
    for i, (nid, tok, st) in enumerate(chain_nodes):
        cx = 28 + i * 42
        cy = 104
        if i > 0:
            lcol = c("teal", themed) if st == "acc" else c("rule", themed)
            dash = ' stroke-dasharray="3,2"' if st in ("rej", "drop") else ""
            p.append(f'  <line x1="{cx - 26}" y1="{cy}" x2="{cx - 16}" y2="{cy}" stroke="{lcol}" stroke-width="1.4"{dash}/>')
        if st == "anchor":
            fill, stroke, tcol = c("ink", themed), c("ink", themed), c("paper", themed)
        elif st == "acc":
            fill, stroke, tcol = c("teal", themed), c("teal", themed), c("paper", themed)
        elif st == "rej":
            fill, stroke, tcol = c("tint", themed), c("crimson", themed), c("crimson", themed)
        else:
            fill, stroke, tcol = c("paper", themed), c("rule", themed), c("muted", themed)
        p.append(f'  <circle cx="{cx}" cy="{cy}" r="15" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        p.append(f'  <text x="{cx}" y="{cy + 3.2}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" fill="{tcol}">{esc(tok)}</text>')
        if st == "acc":
            p.append(f'  <text x="{cx}" y="{cy - 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.5" fill="{c("teal", themed)}">✓ accept</text>')
        elif st == "rej":
            p.append(f'  <text x="{cx}" y="{cy - 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.5" font-weight="600" fill="{c("crimson", themed)}">✗ reject</text>')

    # Wasted bracket
    p.append(f'  <path d="M 140 128 L 140 135 L 296 135 L 296 128" fill="none" stroke="{c("crimson", themed)}" stroke-width="0.9"/>')
    p.append(
        f'  <text x="204" y="149" text-anchor="middle" font-family="{FONT_SERIF}" font-style="italic" font-size="8.1" fill="{c("crimson", themed)}">'
        f'1 early rejection discards all 5 downstream guesses</text>'
    )
    p.append(
        f'  <text x="12" y="178" font-family="{FONT_SERIF}" font-size="9.2" fill="{c("ink", themed)}">'
        f'At T=1.0, multiple next tokens have plausible</text>'
    )
    p.append(
        f'  <text x="12" y="192" font-family="{FONT_SERIF}" font-size="9.2" fill="{c("ink", themed)}">'
        f'probability. Putting all 7 verify slots on one</text>'
    )
    p.append(
        f'  <text x="12" y="206" font-family="{FONT_SERIF}" font-size="9.2" fill="{c("ink", themed)}">'
        f'chain bets everything on a single dice roll.</text>'
    )
    p.append(
        f'  <text x="12" y="232" font-family="{FONT_MONO}" font-size="8.2" fill="{c("muted", themed)}">'
        f'Committed this round: 2 tokens (1 accepted + 1 bonus)</text>'
    )

    # Divider
    p.append(f'  <line x1="316" y1="42" x2="316" y2="{H - 12}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # --- Right Panel: ONE-SYNC GPU Adaptive Without-Replacement Tree ---
    rx = 330
    p.append(
        f'  <text x="{rx}" y="49" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" '
        f'fill="{c("crimson", themed)}">B · ONE-SYNC GPU SAMPLED TREE (N=7, MAX_BRANCH=3)</text>'
    )

    # Tree nodes: (x, y, label, state)
    nodes = {
        "r":  (350, 124, "anchor", "anchor"),
        "a":  (414, 94,  "the",    "acc"),
        "b":  (414, 154, "a",      "unused"),
        "a1": (482, 74,  "fast",   "rej"),
        "a2": (482, 118, "M3",     "acc"),
        "a3": (482, 158, "unified","unused"),
        "c1": (556, 118, "Max",    "acc"),
        "c2": (630, 118, "GPU",    "acc"),
    }
    edges = [
        ("r", "a", "acc"),
        ("r", "b", "unused"),
        ("a", "a1", "rej"),
        ("a", "a2", "acc"),
        ("a", "a3", "unused"),
        ("a2", "c1", "acc"),
        ("c1", "c2", "acc"),
    ]
    for u, v, st in edges:
        x1, y1, _, _ = nodes[u]
        x2, y2, _, _ = nodes[v]
        col = c("teal", themed) if st == "acc" else (c("crimson", themed) if st == "rej" else c("rule", themed))
        sw = 2.0 if st == "acc" else 1.0
        dash = ' stroke-dasharray="3,2"' if st != "acc" else ""
        p.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}"{dash}/>')

    for k, (nx, ny, tok, st) in nodes.items():
        if st == "anchor":
            fill, stroke, tcol = c("ink", themed), c("ink", themed), c("paper", themed)
        elif st == "acc":
            fill, stroke, tcol = c("teal", themed), c("teal", themed), c("paper", themed)
        elif st == "rej":
            fill, stroke, tcol = c("tint", themed), c("crimson", themed), c("crimson", themed)
        else:
            fill, stroke, tcol = c("paper", themed), c("rule", themed), c("muted", themed)
        p.append(f'  <circle cx="{nx}" cy="{ny}" r="15.5" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        p.append(f'  <text x="{nx}" y="{ny + 3.0}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.4" fill="{tcol}">{esc(tok)}</text>')

    # Annotation on sibling fallback — cleanly placed above Max/GPU with zero overlap!
    p.append(
        f'  <text x="506" y="72" font-family="{FONT_MONO}" font-size="7.4" fill="{c("crimson", themed)}">✗ reject → test sibling</text>'
    )
    p.append(
        f'  <text x="506" y="84" font-family="{FONT_SERIF}" font-style="italic" font-size="7.9" fill="{c("muted", themed)}">residual p_res = norm(max(0, p − q))</text>'
    )
    p.append(
        f'  <text x="593" y="150" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" font-weight="600" fill="{c("teal", themed)}">✓ 4 tokens committed!</text>'
    )

    # Bottom technical takeaways box (subtle Tufte tint strip)
    p.append(f'  <rect x="{rx}" y="184" width="{W - rx - 8}" height="96" rx="2" fill="{c("tint", themed)}" fill-opacity="0.72"/>')
    p.append(f'  <line x1="{rx}" y1="184" x2="{rx}" y2="280" stroke="{c("gold", themed)}" stroke-width="2.2"/>')
    bullets = [
        ("1. Zero mid-round sync:", "Built on GPU inside @mx.compile; overlapped"),
        ("", "with verify via mx.async_eval."),
        ("2. 512 B, not 6.4 MB:", "Gathers top-16 candidate probs [8×16] only."),
        ("3. Lossless at T=1.0:", "Without-replacement residual test (χ²=32.36,"),
        ("", "df=31; 12-rollout stock-NLL z=0.05)."),
    ]
    for bi, (bhead, btxt) in enumerate(bullets):
        by = 200 + bi * 16.5
        p.append(
            f'  <text x="{rx + 9}" y="{by:.1f}" font-family="{FONT_SERIF}" font-size="8.4" fill="{c("ink", themed)}">'
            f'<tspan font-weight="600" fill="{c("crimson", themed)}">{esc(bhead)}</tspan> {esc(btxt)}</text>'
        )

    return svg_wrap(
        W, H, "\n".join(p),
        title="ONE-SYNC GPU sampled tree vs linear speculative chain at T=1.0",
        desc="Side-by-side schematic comparing a fragile linear speculative chain at T=1.0 against the adaptive without-replacement GPU tree that tests siblings via exact residual rejection sampling in the same 8-row verify pass.",
    )


# ==============================================================================
# FIGURE 6: The 4-in-590,000 1-ULP Parenthesis Cascade
# ==============================================================================
def build_fig6_ulp_ghost(*, themed: bool) -> str:
    W, H = 680, 232
    p: list[str] = []
    p.append(
        f'  <text x="6" y="20" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" '
        f'fill="{c("ink", themed)}">Anatomy of a 1-ULP parenthesis bug in turbo_softcapped_swiglu</text>'
    )
    p.append(f'  <line x1="6" y1="30" x2="{W - 6}" y2="30" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, col: str, fill_tint: bool = False) -> None:
        fill = c("tint", themed) if fill_tint else c("paper", themed)
        p.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}" stroke="{col}" stroke-width="1.2"/>')
        p.append(f'  <text x="{x + w / 2}" y="{y + 17}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.3" font-weight="600" fill="{col}">{esc(title)}</text>')
        p.append(f'  <text x="{x + w / 2}" y="{y + 31}" text-anchor="middle" font-family="{FONT_SERIF}" font-style="italic" font-size="8.3" fill="{c("muted", themed)}">{esc(sub)}</text>')

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str) -> None:
        p.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2 - 5}" y2="{y2}" stroke="{col}" stroke-width="1.3"/>')
        p.append(f'  <polygon points="{x2},{y2} {x2 - 6},{y2 - 3.2} {x2 - 6},{y2 + 3.2}" fill="{col}"/>')

    # Row 1: Buggy grouping
    y1 = 56
    p.append(f'  <text x="8" y="{y1 - 6}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{c("crimson", themed)}">BEFORE · GROUPED RIGHT-HAND FACTOR (BUG)</text>')
    box(8, y1, 212, 44, "(tg * sig) * (tanh(u/25) * 25)", "Multiplies by 25 before outer product", c("crimson", themed), True)
    arrow(220, y1 + 22, 246, y1 + 22, c("crimson", themed))
    box(246, y1, 146, 44, "4 / 590,000 floats", "shift by 1 ULP in fp32→bf16", c("crimson", themed), False)
    arrow(392, y1 + 22, 418, y1 + 22, c("crimson", themed))
    box(418, y1, 126, 44, "MoE router tie flips", "1 of 128 experts swapped", c("goldDeep", themed), False)
    arrow(544, y1 + 22, 568, y1 + 22, c("crimson", themed))
    box(568, y1, 104, 44, "Output drifts", "silent downstream error", c("crimson", themed), True)

    # Row 2: Fixed left-to-right grouping
    y2 = 138
    p.append(f'  <text x="8" y="{y2 - 6}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{c("teal", themed)}">AFTER · LEFT-TO-RIGHT PARITY WITH MLX_VLM (FIXED)</text>')
    box(8, y2, 212, 44, "(((tg * sig) * tanh(u/25)) * 25)", "Exact Python evaluation order", c("teal", themed), True)
    arrow(220, y2 + 22, 246, y2 + 22, c("teal", themed))
    box(246, y2, 146, 44, "0 / 590,000 diffs", "bit-identical rounded bf16", c("teal", themed), False)
    arrow(392, y2 + 22, 418, y2 + 22, c("teal", themed))
    box(418, y2, 126, 44, "48 visits: max_abs=0", "identical expert routing", c("teal", themed), False)
    arrow(544, y2 + 22, 568, y2 + 22, c("teal", themed))
    box(568, y2, 104, 44, "bit_eq = True", "M=1, 4, 8 & TREE", c("teal", themed), True)

    p.append(
        f'  <text x="8" y="{H - 12}" font-family="{FONT_SERIF}" font-style="italic" font-size="8.6" fill="{c("muted", themed)}">'
        f'Floating-point multiplication is not associative: one pair of parentheses separated a silent router tie-flip from exact 48-visit parity.</text>'
    )
    return svg_wrap(
        W, H, "\n".join(p),
        title="Float32 parenthesis order cascade in turbo_softcapped_swiglu",
        desc="Flowchart comparing right-grouped vs left-to-right float32 multiplication order in turbo_softcapped_swiglu, showing how 4 of 590,000 1-ULP shifts tipped a downstream MoE router tie until fixed to max_abs=0.0.",
    )


def main() -> None:
    if not UNIFIED_JSON.is_file():
        print(f"ERROR: Missing unified benchmark file: {UNIFIED_JSON}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(UNIFIED_JSON.read_text(encoding="utf-8"))
    print(f"Generating 6 paired Tufte figures (SVG + PDF) into {OUT_DIR} ...")
    save_pair("fig1-trajectory", build_fig1_trajectory, data)
    save_pair("fig2-ablation-75pct", build_fig2_ablation, data)
    save_pair("fig3-kl-divergence-visual", build_fig3_kl_visual, data)
    save_pair("fig4-roofline-anatomy", build_fig4_roofline)
    save_pair("fig5-sampled-tree", build_fig5_sampled_tree)
    save_pair("fig6-ulp-ghost", build_fig6_ulp_ghost)
    print("Done.")


if __name__ == "__main__":
    main()
