#!/usr/bin/env python3
"""Generate Part I Tufte figures (CSS-themed SVG + Riso PDF) from Exp 10 JSON.

Visual grammar matches `experiments/11-m3max-turbo-v2-v3/runs/m3max_optimization_roadmap_graph.html`:
- Strict 3-size typographic scale, hairline dividers, high data-ink ratio
- Monochrome Deep Plum ink (#352541) + Pine (#245A48) focal accent
- Terracotta (#9C4723) reserved strictly for failure/rejection alerts
- Embeds Newsreader 16pt + JetBrains Mono via Fontconfig for PDF output
"""
from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

TPS_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
UNIFIED_JSON = TPS_ROOT / "experiments/10-unified-single-stream-baseline/runs/unified_m3max.json"
SPICE_FONT_DIR = Path("/Users/shriramsunder/Projects/next-chapter/pandoc/fonts")

# One-Print Two-Ink Riso tokens matching shriramsunder-site & spice-pdf `riso`
RISO_HEX = {
    "paper": "#F8F4E9",
    "ink": "#352541",
    "muted": "#544562",
    "crimson": "#9C4723",
    "gold": "#D98758",
    "goldDeep": "#8C4A27",
    "rule": "#D6CEBE",
    "tint": "#EFE9D8",
    "teal": "#245A48",
    "slate": "#44358A",
}

CSS_VARS = {
    "paper": "var(--fig-paper, #F8F4E9)",
    "ink": "var(--fig-ink, #352541)",
    "muted": "var(--fig-muted, #544562)",
    "crimson": "var(--fig-crimson, #9C4723)",
    "gold": "var(--fig-gold, #D98758)",
    "goldDeep": "var(--fig-gold-deep, #8C4A27)",
    "rule": "var(--fig-rule, #D6CEBE)",
    "tint": "var(--fig-tint, #EFE9D8)",
    "teal": "var(--fig-teal, #245A48)",
    "slate": "var(--fig-slate, #44358A)",
}

# Web SVGs keep the site stack. PDF builds name only the bundled faces that rsvg-convert finds through
# SPICE_FONT_DIR (see _rsvg_env), so no system face such as Georgia, Times or Menlo gets embedded.
FONT_SERIF_WEB = "'Newsreader', Georgia, serif"
# Newsreader and JetBrains Mono lack arrows, Greek letters, "<=" and the shape glyphs, so the PDF stacks name the
# bundled Libertinus Serif as the second face. Without it, the system fallback embeds Times New Roman or DejaVu.
FONT_SERIF_PDF = "'Newsreader 16pt', 'Libertinus Serif', serif"
FONT_MONO_WEB = "'JetBrains Mono', 'SFMono-Regular', Menlo, monospace"
FONT_MONO_PDF = "'JetBrains Mono', 'Libertinus Serif', monospace"
# Builders read these module globals at call time; save_pair switches them for the PDF pass.
FONT_SERIF = FONT_SERIF_WEB
FONT_MONO = FONT_MONO_WEB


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


def pin_mono_weight(svg: str) -> str:
    """PDF only: JetBrainsMono-Regular is the one bundled mono face, so a bold request falls back to another font."""

    def fix(m: "re.Match[str]") -> str:
        tag = m.group(0)
        if "JetBrains Mono" in tag:
            tag = re.sub(r'font-weight="(?:[5-9]00|bold)"', 'font-weight="400"', tag)
        return tag

    return re.sub(r"<(?:text|tspan)\b[^>]*>", fix, svg)


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def c(token: str, themed: bool) -> str:
    return CSS_VARS[token] if themed else RISO_HEX[token]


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
    global FONT_SERIF, FONT_MONO
    FONT_SERIF, FONT_MONO = FONT_SERIF_WEB, FONT_MONO_WEB
    web_svg = builder(*args, themed=True, **kwargs)
    FONT_SERIF, FONT_MONO = FONT_SERIF_PDF, FONT_MONO_PDF
    try:
        pdf_svg = builder(*args, themed=False, **kwargs)
    finally:
        FONT_SERIF, FONT_MONO = FONT_SERIF_WEB, FONT_MONO_WEB
    pdf_svg = pin_mono_weight(pdf_svg)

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
# PART I, FIGURE 1: Directed Optimization Spine & Shared Progress Scale
# ==============================================================================
def build_part1_fig1_spine(data: dict[str, Any], *, themed: bool) -> str:
    arms = data["arms"]
    ref649 = data["reference_b12649"]

    b29_0, b29_1 = arms["llama_b12629_ngram"]["t0"]["mean_tps"], arms["llama_b12629_ngram"]["t1"]["mean_tps"]
    b49_0, b49_1 = ref649["b12649_dspark_on"]["t0"]["mean_tps"], ref649["b12649_dspark_on"]["t1"]["mean_tps"]
    st0, st1 = arms["stock_mlx_no_draft"]["t0"]["mean_tps"], arms["stock_mlx_no_draft"]["t1"]["mean_tps"]
    sd0, sd1 = arms["stock_mlx_dspark"]["t0"]["mean_tps"], arms["stock_mlx_dspark"]["t1"]["mean_tps"]
    fm0, fm1 = arms["fused_metal_no_draft"]["t0"]["mean_tps"], arms["fused_metal_no_draft"]["t1"]["mean_tps"]
    fd0, fd1 = arms["fused_metal_dspark"]["t0"]["mean_tps"], arms["fused_metal_dspark"]["t1"]["mean_tps"]
    df0, df1 = arms["fused_metal_dflash2"]["t0"]["mean_tps"], arms["fused_metal_dflash2"]["t1"]["mean_tps"]
    ca0, ca1 = arms["turbo_cand_a_bf16"]["t0"]["mean_tps"], arms["turbo_cand_a_bf16"]["t1"]["mean_tps"]
    cb0, cb1 = arms["turbo_cand_b_head8"]["t0"]["mean_tps"], arms["turbo_cand_b_head8"]["t1"]["mean_tps"]
    cc0, cc1 = arms["turbo_cand_c_qvgo8"]["t0"]["mean_tps"], arms["turbo_cand_c_qvgo8"]["t1"]["mean_tps"]
    n8_0, n8_1 = arms["naive_tb8_dflash2"]["t0"]["mean_tps"], arms["naive_tb8_dflash2"]["t1"]["mean_tps"]

    W, H = 704, 636
    p: list[str] = []

    # Header bar
    p.append(
        f'  <text x="0" y="16" font-family="{FONT_SERIF}" font-size="12.5" font-weight="600" fill="{c("ink", themed)}">'
        f'1 · Directed Optimization Spine (b12629 → Cand C)</text>'
    )
    p.append(
        f'  <text x="{W}" y="16" text-anchor="end" font-family="{FONT_MONO}" font-size="8.4" fill="{c("muted", themed)}">'
        f'● shipped  ·  ◉ Cand C  ·  × rejected</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    # Column headers
    p.append(f'  <text x="128" y="42" text-anchor="end" font-family="{FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">T=0 / T=1 tok/s</text>')
    p.append(f'  <text x="164" y="42" font-family="{FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">Milestone / Hypothesis</text>')
    p.append(f'  <text x="418" y="42" font-family="{FONT_MONO}" font-size="8.5" fill="{c("muted", themed)}">Measured Effect &amp; Mechanism (M3 Max)</text>')
    p.append(f'  <line x1="0" y1="49" x2="{W}" y2="49" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    spine_nodes = [
        (70,  f"{b29_0:.1f} / {b29_1:.1f}", "Unsloth Desktop b12629", "AD-Q4_K GGUF + ngram-mod · Metal multi-row stall", False),
        (102, f"{st0:.1f} / {st1:.1f}",   "Stock mlx-vlm (bf16, M=1)", "Unfused baseline · 33.1 ms/step · reference oracle", False),
        (134, f"{sd0:.1f} / {sd1:.1f}",   "Stock mlx-vlm + DSpark", "Drafter without kernel fusion stalls (84.0 ms verify)", False),
        (166, f"{fm0:.1f} / {fm1:.1f}",   "Fused Metal Kernels Only", "Cut step 33.1 → 21.3 ms · 63% of 2×2 speedup (T=0)", False),
        (198, f"{fd0:.1f} / {fd1:.1f}",   "Fused Metal + DSpark (cap=5)", "Verify halved (41.1 ms) · 3.05 accepted tokens/round", False),
        (230, f"{df0:.1f} / {df1:.1f}",   "Fused Metal + DFlash 2 (chain)", "Block-diffusion drafter (4.43 acc/rd) · 45.9 ms/round", False),
        (262, f"{ca0:.1f} / {ca1:.1f}",   "Cand A: Turbo bf16", "L2 MegaMoESConvOp + GPU sampled tree (T=1 +6.6 tok/s)", False),
        (294, f"{cb0:.1f} / {cb1:.1f}",   "Cand B: Turbo + head8", "8b gs64 shared lm_head (−521 MB DRAM, 96% → halved)", False),
        (332, f"{cc0:.1f} / {cc1:.1f}",   "Cand C: Turbo + qvgo8 (Shipped)", "40.4 ms/rd · k_proj kept bf16 · KL 0.0024 · 22/22 Tier 4", True),
    ]

    # Solid spine connecting shipped nodes
    p.append(f'  <line x1="146" y1="70" x2="146" y2="325" stroke="{c("ink", themed)}" stroke-width="1.35"/>')

    for ny, metric, name, eff, is_focal in spine_nodes:
        if is_focal:
            p.append(f'  <circle cx="146" cy="{ny}" r="6.8" fill="none" stroke="{c("teal", themed)}" stroke-width="1.5"/>')
            p.append(f'  <circle cx="146" cy="{ny}" r="3.6" fill="{c("teal", themed)}"/>')
            mcol, lcol, mwt = c("teal", themed), c("teal", themed), "600"
        else:
            p.append(f'  <circle cx="146" cy="{ny}" r="3.5" fill="{c("ink", themed)}"/>')
            mcol, lcol, mwt = c("ink", themed), c("ink", themed), "400"
        p.append(f'  <text x="128" y="{ny + 3.5}" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" font-weight="{mwt}" fill="{mcol}">{esc(metric)}</text>')
        p.append(f'  <text x="164" y="{ny + 3.5}" font-family="{FONT_SERIF}" font-size="10.5" font-weight="{mwt}" fill="{lcol}">{esc(name)}</text>')
        p.append(f'  <text x="418" y="{ny + 3.5}" font-family="{FONT_SERIF}" font-style="italic" font-size="9.2" fill="{c("muted", themed)}">{esc(eff)}</text>')

    # Unsloth b12649 side comparison node (y=364)
    p.append(f'  <line x1="0" y1="350" x2="{W}" y2="350" stroke="{c("rule", themed)}" stroke-width="0.6"/>')
    p.append(f'  <line x1="146" y1="339" x2="146" y2="372" stroke="{c("muted", themed)}" stroke-width="1.0" stroke-dasharray="3,2"/>')
    p.append(f'  <circle cx="146" cy="372" r="3.5" fill="{c("paper", themed)}" stroke="{c("ink", themed)}" stroke-width="1.3"/>')
    p.append(f'  <text x="0" y="366" font-family="{FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">CONTROL</text>')
    p.append(f'  <text x="128" y="375.5" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="{c("muted", themed)}">{b49_0:.1f} / {b49_1:.1f}</text>')
    p.append(f'  <text x="164" y="375.5" font-family="{FONT_SERIF}" font-size="10.2" fill="{c("ink", themed)}">Unsloth b12649 + DSpark (Exp 07)</text>')
    p.append(f'  <text x="418" y="375.5" font-family="{FONT_SERIF}" font-style="italic" font-size="9.2" fill="{c("muted", themed)}">Prefill −16% (12.2 s); fusion PRs CUDA-only (#400–418)</text>')

    # Silicon-rejected branches divider
    p.append(f'  <line x1="0" y1="392" x2="{W}" y2="392" stroke="{c("rule", themed)}" stroke-width="0.6"/>')
    p.append(f'  <text x="0" y="408" font-family="{FONT_MONO}" font-size="8.0" font-weight="600" fill="{c("crimson", themed)}">REJECTED</text>')

    rejected = [
        (414, f"{n8_0:.1f} / {n8_1:.1f}", "Naive all-8b (target_bits=8)", "Forced cap=3 · 0.629-nat flip & 0.193 peak KL (Fail T2)"),
        (434, "−17% to −19%", "Wider MoE expert tile (5–8 routes)", "Register spill cut GPU occupancy across all workloads"),
        (454, "+1.6% (NS)", "Adaptive draft cap (5 vs. 7)", "95% CI [−1.7%, +6.4%] crossed zero · missed +3% gate"),
        (474, "−3.0% math", "Intuit DSpark & 8-bit DFlash 2", "Added draft latency outweighed minor acceptance bumps"),
        (494, "FAIL NLL", "Candidate lattice K=32", "Overlap +0.2% (71.2%); breached T=1 stock-NLL gate (+0.058)"),
        (514, "−0.3%..+2%", "Fused gate + up MoE projections", "Split-SIMD & register pressure erased 0.29 ms savings"),
        (534, "−1.6%..−2.5%", "32-slot fixed-grid (standalone)", "Bit-exact Rust/C++ dispatch (<3% solo; reused in MegaMoE)"),
    ]
    p.append(f'  <line x1="146" y1="376" x2="146" y2="534" stroke="{c("muted", themed)}" stroke-width="0.9" stroke-dasharray="2,2"/>')
    for ry, metric, name, why in rejected:
        p.append(f'  <line x1="146" y1="{ry}" x2="159" y2="{ry}" stroke="{c("muted", themed)}" stroke-width="0.9" stroke-dasharray="2,2"/>')
        p.append(f'  <text x="128" y="{ry + 3}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.8" fill="{c("crimson", themed)}">{esc(metric)}</text>')
        p.append(f'  <text x="164" y="{ry + 3}" font-family="{FONT_SERIF}" font-size="9.8" fill="{c("crimson", themed)}">× {esc(name)}</text>')
        p.append(f'  <text x="418" y="{ry + 3}" font-family="{FONT_SERIF}" font-style="italic" font-size="8.9" fill="{c("muted", themed)}">{esc(why)}</text>')

    # Panel 2: Shared horizontal scale (T=0.0, 0..120 tok/s)
    p.append(f'  <line x1="0" y1="552" x2="{W}" y2="552" stroke="{c("rule", themed)}" stroke-width="0.9"/>')
    p.append(f'  <text x="0" y="568" font-family="{FONT_SERIF}" font-size="11.5" font-weight="600" fill="{c("ink", themed)}">2 · Progress on One Shared Scale (T = 0.0, tok/s)</text>')
    p.append(f'  <text x="{W}" y="568" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" fill="{c("muted", themed)}">100 tok/s gate cleared · 3.55× vs b12629</text>')

    ax0, ax1 = 18.0, 676.0
    max_s = 120.0

    def sx(v: float) -> float:
        return ax0 + (v / max_s) * (ax1 - ax0)

    ay = 598.0
    p.append(f'  <line x1="{ax0}" y1="{ay}" x2="{ax1}" y2="{ay}" stroke="{c("rule", themed)}" stroke-width="1.0"/>')
    p.append(f'  <line x1="{ax0}" y1="{ay}" x2="{sx(cc0):.1f}" y2="{ay}" stroke="{c("ink", themed)}" stroke-width="2.0"/>')

    # 100 tok/s target tick
    x100 = sx(100.0)
    p.append(f'  <line x1="{x100:.1f}" y1="{ay - 12}" x2="{x100:.1f}" y2="{ay + 8}" stroke="{c("gold", themed)}" stroke-width="1.2" stroke-dasharray="3,2"/>')
    for tick in (0, 20, 40, 60, 80, 100, 120):
        tx = sx(tick)
        p.append(f'  <line x1="{tx:.1f}" y1="{ay}" x2="{tx:.1f}" y2="{ay + 4.5}" stroke="{c("muted", themed)}" stroke-width="0.8"/>')
        p.append(f'  <text x="{tx:.1f}" y="{ay + 14}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.2" fill="{c("muted", themed)}">{tick}</text>')

    pts = [
        (b29_0, f"b12629 {b29_0:.1f}", -11, "end", False),
        (b49_0, f"b12649 {b49_0:.1f}", 28, "middle", False),
        (fm0,   f"Fused {fm0:.1f}",    -11, "start", False),
        (fd0,   f"+DSpark {fd0:.1f}",  -11, "middle", False),
        (df0,   f"+DFlash2 {df0:.1f}", -11, "end", False),
        (cc0,   f"Cand C {cc0:.1f}",   -11, "start", True),
    ]
    for val, lbl, dy, anch, focal in pts:
        px = sx(val)
        if focal:
            p.append(f'  <circle cx="{px:.1f}" cy="{ay}" r="4.4" fill="{c("teal", themed)}"/>')
            p.append(f'  <text x="{px + 2:.1f}" y="{ay + dy}" text-anchor="{anch}" font-family="{FONT_MONO}" font-size="9.0" font-weight="600" fill="{c("teal", themed)}">{esc(lbl)}</text>')
        else:
            p.append(f'  <circle cx="{px:.1f}" cy="{ay}" r="3.0" fill="{c("ink", themed)}"/>')
            p.append(f'  <text x="{px:.1f}" y="{ay + dy}" text-anchor="{anch}" font-family="{FONT_MONO}" font-size="8.1" fill="{c("muted", themed)}">{esc(lbl)}</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="Part I directed optimization spine and shared throughput scale",
        desc="Directed optimization spine from Unsloth b12629 (29.8 tok/s) through Stock mlx-vlm, Fused Metal, DFlash 2, and Candidates A/B/C (106.0/92.5 tok/s), alongside seven silicon-rejected branches and a shared 0-120 tok/s scale.",
    )


# ==============================================================================
# PART I, FIGURE 2: Clean 2x2 Ablation (Metal Kernels vs. Speculative Drafting)
# ==============================================================================
def build_part1_fig2_ablation(data: dict[str, Any], *, themed: bool) -> str:
    arms = data["arms"]
    s0, s0_1, s0_ms = arms["stock_mlx_no_draft"]["t0"]["mean_tps"], arms["stock_mlx_no_draft"]["t1"]["mean_tps"], arms["stock_mlx_no_draft"]["t0"]["mean_ms_per_round"]
    sd, sd_1, sd_ms = arms["stock_mlx_dspark"]["t0"]["mean_tps"], arms["stock_mlx_dspark"]["t1"]["mean_tps"], arms["stock_mlx_dspark"]["t0"]["mean_ms_per_round"]
    fm, fm_1, fm_ms = arms["fused_metal_no_draft"]["t0"]["mean_tps"], arms["fused_metal_no_draft"]["t1"]["mean_tps"], arms["fused_metal_no_draft"]["t0"]["mean_ms_per_round"]
    fb, fb_1, fb_ms = arms["fused_metal_dspark"]["t0"]["mean_tps"], arms["fused_metal_dspark"]["t1"]["mean_tps"], arms["fused_metal_dspark"]["t0"]["mean_ms_per_round"]

    gain0 = fb - s0
    metal0 = 0.5 * ((fm - s0) + (fb - sd)) / gain0 * 100.0
    draft0 = 100.0 - metal0
    gain1 = fb_1 - s0_1
    metal1 = 0.5 * ((fm_1 - s0_1) + (fb_1 - sd_1)) / gain1 * 100.0

    W, H = 704, 212
    p: list[str] = []
    p.append(
        f'  <text x="0" y="16" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" fill="{c("ink", themed)}">'
        f'2×2 Factorial Ablation on Identical bf16 Weights (Metal Kernels vs. DSpark Drafter)</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    items = [
        ("Stock mlx-vlm (unfused)", "no drafter", s0, s0_1, s0_ms, c("rule", themed), c("muted", themed), False),
        ("Stock mlx-vlm + DSpark", "drafter only · 3.01 acc/rd", sd, sd_1, sd_ms, c("muted", themed), c("muted", themed), False),
        ("Fused Metal only", "kernels only · 0.0 max_abs", fm, fm_1, fm_ms, c("ink", themed), c("ink", themed), False),
        ("Fused Metal + DSpark", "kernels + drafter · 3.05 acc/rd", fb, fb_1, fb_ms, c("teal", themed), c("teal", themed), True),
    ]
    bx0, bw_max, vmax = 205.0, 290.0, 82.0
    for i, (lbl, note, v0, v1, ms, fill_col, txt_col, hi) in enumerate(items):
        y = 44 + i * 31
        w = (v0 / vmax) * bw_max
        p.append(f'  <text x="{bx0 - 10}" y="{y + 7}" text-anchor="end" font-family="{FONT_SERIF}" font-size="10.2" font-weight="{"600" if hi else "400"}" fill="{c("ink", themed)}">{esc(lbl)}</text>')
        p.append(f'  <text x="{bx0 - 10}" y="{y + 18}" text-anchor="end" font-family="{FONT_SERIF}" font-style="italic" font-size="8.4" fill="{c("muted", themed)}">{esc(note)}</text>')
        p.append(f'  <rect x="{bx0}" y="{y}" width="{w:.1f}" height="15" rx="1.5" fill="{fill_col}" fill-opacity="{"0.95" if hi else "0.78"}"/>')
        p.append(
            f'  <text x="{bx0 + w + 8:.1f}" y="{y + 11}" font-family="{FONT_MONO}" font-size="9.2" font-weight="{"600" if hi else "400"}" fill="{txt_col}">'
            f'{v0:.1f} T=0 · {v1:.1f} T=1 ({ms:.1f} ms/rd)</text>'
        )

    # Bottom Shapley decomposition bar
    p.append(f'  <line x1="0" y1="170" x2="{W}" y2="170" stroke="{c("rule", themed)}" stroke-width="0.6"/>')
    bar_x, bar_w, bar_y = 205.0, 490.0, 182.0
    mw = bar_w * (metal0 / 100.0)
    p.append(f'  <text x="{bar_x - 10}" y="{bar_y + 10.5}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{c("ink", themed)}">SHAPLEY ATTRIBUTION</text>')
    p.append(f'  <rect x="{bar_x}" y="{bar_y}" width="{mw:.1f}" height="15" rx="1.5" fill="{c("teal", themed)}"/>')
    p.append(f'  <rect x="{bar_x + mw + 2:.1f}" y="{bar_y}" width="{bar_w - mw - 2:.1f}" height="15" rx="1.5" fill="{c("tint", themed)}" stroke="{c("rule", themed)}" stroke-width="0.8"/>')
    p.append(f'  <text x="{bar_x + mw / 2:.1f}" y="{bar_y + 10.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{c("paper", themed)}">Fused Metal Kernels: {metal0:.0f}% (T=0) · {metal1:.0f}% (T=1)</text>')
    p.append(f'  <text x="{bar_x + mw + (bar_w - mw) / 2:.1f}" y="{bar_y + 10.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.6" fill="{c("ink", themed)}">Drafting: {draft0:.0f}%</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="2x2 factorial ablation separating Metal kernel fusion from speculative drafting",
        desc="Horizontal comparison showing unfused drafting (35.8 tok/s, 84.0 ms verify) versus Metal fusion alone (46.9 tok/s, 21.3 ms) and combined (74.4 tok/s, 41.1 ms), with 63% (T=0) to 67% (T=1) attributed to fused kernels.",
    )


# ==============================================================================
# PART I, FIGURE 3: Visual KL Divergence & Position-4 Top-Token Flip
# ==============================================================================
def build_part1_fig3_kl(data: dict[str, Any], *, themed: bool) -> str:
    klv = data["kl_visual"]
    profs = klv["profiles"]
    tb8_kl = profs["naive_tb8"]["kl_per_pos"]
    ck_kl = profs["cand_c_plus_kproj8"]["kl_per_pos"]
    cc_kl = profs["cand_c_qvgo8"]["kl_per_pos"]
    L = len(tb8_kl)
    flip_pos = profs["naive_tb8"]["max_margin_pos"]
    spot = next((s for s in klv["spotlights"] if s["pos"] == flip_pos), klv["spotlights"][0])

    W, H = 704, 340
    p: list[str] = []
    p.append(
        f'  <text x="0" y="16" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" fill="{c("ink", themed)}">'
        f'Teacher-Forced KL Divergence (M=1, {L} Tokens) &amp; Position-4 Top-Token Flip</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    # Panel A: Per-token KL trace
    p.append(f'  <text x="0" y="42" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" fill="{c("ink", themed)}">A · PER-TOKEN KL DIVERGENCE D_KL(P_stock || P_cand) ON SYSTEMS PROSE</text>')
    tx0, tx1 = 50.0, 688.0
    ty0, ty1 = 54.0, 146.0
    ymax = max(max(tb8_kl), max(ck_kl), 0.15) * 1.12

    def tx(i: int) -> float:
        return tx0 + (i / max(L - 1, 1)) * (tx1 - tx0)

    def ty(v: float) -> float:
        return ty1 - (v / ymax) * (ty1 - ty0)

    for ytick in (0.0, 0.05, 0.10, 0.15, 0.20):
        if ytick > ymax:
            continue
        yy = ty(ytick)
        p.append(f'  <line x1="{tx0}" y1="{yy:.1f}" x2="{tx1}" y2="{yy:.1f}" stroke="{c("rule", themed)}" stroke-width="0.5"/>')
        p.append(f'  <text x="{tx0 - 6}" y="{yy + 3:.1f}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.0" fill="{c("muted", themed)}">{ytick:.2f}</text>')

    def poly(vals: list[float], col: str, sw: float, dash: str = "") -> str:
        pts = " ".join(f"{tx(i):.1f},{ty(v):.1f}" for i, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{pts}"/>'

    p.append(poly(tb8_kl, c("crimson", themed), 1.4))
    p.append(poly(ck_kl, c("goldDeep", themed), 1.2, "3,2"))
    p.append(poly(cc_kl, c("teal", themed), 1.6))

    pk_i, pk_v = profs["naive_tb8"]["kl_max_pos"], profs["naive_tb8"]["kl_max"]
    p.append(f'  <circle cx="{tx(pk_i):.1f}" cy="{ty(pk_v):.1f}" r="3.2" fill="{c("crimson", themed)}"/>')
    p.append(f'  <text x="{tx(pk_i) + 8:.1f}" y="{ty(pk_v) + 3:.1f}" font-family="{FONT_MONO}" font-size="8.3" font-weight="600" fill="{c("crimson", themed)}">Naive 8b peak {pk_v:.3f} (pos {pk_i})</text>')

    ly = 60
    p.append(f'  <line x1="418" y1="{ly}" x2="432" y2="{ly}" stroke="{c("crimson", themed)}" stroke-width="1.6"/>')
    p.append(f'  <text x="436" y="{ly + 3}" font-family="{FONT_MONO}" font-size="8.2" fill="{c("crimson", themed)}">Naive all-8b (mean {profs["naive_tb8"]["kl_mean"]:.4f}, FAIL)</text>')
    p.append(f'  <line x1="418" y1="{ly + 14}" x2="432" y2="{ly + 14}" stroke="{c("goldDeep", themed)}" stroke-width="1.4" stroke-dasharray="3,2"/>')
    p.append(f'  <text x="436" y="{ly + 17}" font-family="{FONT_MONO}" font-size="8.2" fill="{c("goldDeep", themed)}">Cand C + k_proj 8b (mean {profs["cand_c_plus_kproj8"]["kl_mean"]:.4f}, FAIL)</text>')
    p.append(f'  <line x1="418" y1="{ly + 28}" x2="432" y2="{ly + 28}" stroke="{c("teal", themed)}" stroke-width="1.8"/>')
    p.append(f'  <text x="436" y="{ly + 31}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{c("teal", themed)}">Cand C, k_proj bf16 (mean {profs["cand_c_qvgo8"]["kl_mean"]:.4f}, PASS)</text>')

    p.append(f'  <line x1="{tx0}" y1="{ty1}" x2="{tx1}" y2="{ty1}" stroke="{c("ink", themed)}" stroke-width="0.8"/>')
    for pos_t in (0, 32, 64, 96, L - 1):
        p.append(f'  <text x="{tx(pos_t):.1f}" y="{ty1 + 12}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" fill="{c("muted", themed)}">{pos_t}</text>')

    # Panel B: Small multiples at Position 4
    by_head = 176
    p.append(f'  <line x1="0" y1="{by_head - 8}" x2="{W}" y2="{by_head - 8}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')
    margin_val = profs["naive_tb8"]["max_margin"]
    ctx_snip = spot["prefix_text"].replace("\n", " ").strip()[-38:]
    p.append(
        f'  <text x="0" y="{by_head + 6}" font-family="{FONT_MONO}" font-size="8.5" font-weight="600" fill="{c("ink", themed)}">'
        f'B · POSITION {spot["pos"]} NEXT-TOKEN DISTRIBUTION ("…{esc(ctx_snip)}") — {margin_val:.2f}-NAT FLIP UNDER NAIVE 8-BIT</text>'
    )

    dists = spot["distributions"]
    ids_show = [t["id"] for t in dists["stock_bf16"][:5]]
    models = [
        ("Stock bf16 (reference)", "stock_bf16", c("ink", themed)),
        ("Cand C (k_proj bf16)", "cand_c_qvgo8", c("teal", themed)),
        ("Naive 8-bit (all layers)", "naive_tb8", c("crimson", themed)),
    ]
    panel_w, gap, y_top, y_bot = 212.0, 34.0, 212.0, 298.0
    max_p = max(0.30, max(e["prob"] for _, mk, _ in models for e in dists[mk] if e["id"] in ids_show) * 1.18)

    for mi, (mlbl, mk, mcol) in enumerate(models):
        px0 = mi * (panel_w + gap)
        kl_here = 0.0 if mk == "stock_bf16" else spot["kl"][mk]
        p.append(f'  <text x="{px0}" y="{y_top - 10}" font-family="{FONT_SERIF}" font-size="10.0" font-weight="600" fill="{mcol}">{esc(mlbl)}</text>')
        p.append(f'  <text x="{px0 + panel_w}" y="{y_top - 10}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" fill="{c("muted", themed)}">KL {kl_here:.4f}</text>')
        p.append(f'  <line x1="{px0}" y1="{y_bot}" x2="{px0 + panel_w}" y2="{y_bot}" stroke="{c("ink", themed)}" stroke-width="0.7"/>')

        by_id = {e["id"]: e for e in dists[mk]}
        winner_id = max(ids_show, key=lambda tid: by_id[tid]["prob"])
        slot_w = panel_w / len(ids_show)
        for ti, tid in enumerate(ids_show):
            entry = by_id[tid]
            pr = entry["prob"]
            bh = (pr / max_p) * (y_bot - y_top)
            bx = px0 + ti * slot_w + 5
            bw = slot_w - 10
            is_win = tid == winner_id
            p.append(f'  <rect x="{bx:.1f}" y="{y_bot - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1" fill="{mcol}" fill-opacity="{"0.95" if is_win else "0.38"}"/>')
            p.append(f'  <text x="{bx + bw / 2:.1f}" y="{y_bot - bh - 4:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" font-weight="{"600" if is_win else "400"}" fill="{mcol if is_win else c("muted", themed)}">{pr * 100:.0f}%</text>')
            tok_disp = repr(entry["text"])[1:-1][:7]
            p.append(f'  <text x="{bx + bw / 2:.1f}" y="{y_bot + 12}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.8" fill="{c("ink", themed)}">{esc(tok_disp)}</text>')
            if is_win:
                p.append(f'  <text x="{bx + bw / 2:.1f}" y="{y_bot + 23}" text-anchor="middle" font-family="{FONT_MONO}" font-size="7.2" font-weight="600" fill="{mcol}">▲ TOP-1</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="Teacher-forced KL divergence and Position-4 probability distribution",
        desc="Two-panel Tufte chart showing per-token KL spikes under naive 8-bit and quantized k_proj alongside Position-4 next-token probability preservation in Candidate C.",
    )


# ==============================================================================
# PART I, FIGURE 4: M3 Max 329.1 GB/s Roofline & 41.25 ms Verify Breakdown
# ==============================================================================
def build_part1_fig4_roofline(*, themed: bool) -> str:
    W, H = 704, 240
    p: list[str] = []
    p.append(
        f'  <text x="0" y="16" font-family="{FONT_SERIF}" font-size="13.5" font-weight="600" fill="{c("ink", themed)}">'
        f'M3 Max Measured Roofline (329.1 GB/s) &amp; Width-8 Verification Breakdown (41.25 ms)</text>'
    )
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{c("rule", themed)}" stroke-width="0.9"/>')

    # Left: Bandwidth
    p.append(f'  <text x="0" y="42" font-family="{FONT_MONO}" font-size="8.4" font-weight="600" fill="{c("ink", themed)}">A · DRAM BANDWIDTH VS. 329.1 GB/s CEILING</text>')
    bw_rows = [
        ("lm_head (bf16)", 316.0, "96% — saturated (quantize 8b gs64)", c("teal", themed)),
        ("Fused qkvg (bf16)", 272.0, "83% — merged projection", c("ink", themed)),
        ("Isolated q_proj", 177.0, "54% — launch/row stalled", c("muted", themed)),
        ("Isolated o_proj", 168.0, "51% — launch/row stalled", c("muted", themed)),
        ("Isolated k_proj", 156.0, "47% — keep bf16 for KL gate", c("muted", themed)),
    ]
    x0, x1 = 112.0, 326.0
    px_ceil = x0 + (329.1 / 350.0) * (x1 - x0)
    p.append(f'  <line x1="{px_ceil:.1f}" y1="54" x2="{px_ceil:.1f}" y2="210" stroke="{c("crimson", themed)}" stroke-width="1.1" stroke-dasharray="3,2"/>')
    p.append(f'  <text x="{px_ceil:.1f}" y="222" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.0" font-weight="600" fill="{c("crimson", themed)}">329.1 GB/s</text>')

    for i, (lbl, gbs, note, col) in enumerate(bw_rows):
        y = 58 + i * 31
        w = (gbs / 350.0) * (x1 - x0)
        p.append(f'  <text x="{x0 - 8}" y="{y + 10}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.6" fill="{c("ink", themed)}">{esc(lbl)}</text>')
        p.append(f'  <rect x="{x0}" y="{y}" width="{w:.1f}" height="13" rx="1.5" fill="{col}" fill-opacity="0.88"/>')
        if gbs > 290:
            p.append(f'  <text x="{x0 + w - 5:.1f}" y="{y + 9.5}" text-anchor="end" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{c("paper", themed)}">{gbs:.0f}</text>')
        else:
            p.append(f'  <text x="{x0 + w + 5:.1f}" y="{y + 9.5}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{col}">{gbs:.0f}</text>')
        p.append(f'  <text x="{x0}" y="{y + 23}" font-family="{FONT_SERIF}" font-style="italic" font-size="8.0" fill="{c("muted", themed)}">{esc(note)}</text>')

    # Divider
    p.append(f'  <line x1="354" y1="36" x2="354" y2="{H - 8}" stroke="{c("rule", themed)}" stroke-width="0.7"/>')

    # Right: Latency budget
    rx, bx, bw, max_ms = 370.0, 520.0, 130.0, 24.0
    p.append(f'  <text x="{rx}" y="42" font-family="{FONT_MONO}" font-size="8.4" font-weight="600" fill="{c("ink", themed)}">B · WIDTH-8 VERIFY BUDGET (41.25 ms)</text>')
    comps = [
        ("Routed MoE (48 visits, 7.05 GB)", 21.47, c("teal", themed), "→ L2 MegaMoESConvOp (−1.01 ms)"),
        ("Attention projections",            7.54,  c("ink", themed),  "→ fuse_qrsg + qvgo8"),
        ("Non-weight glue & sconv",          9.49,  c("muted", themed),"→ 6 lossless Metal fusions"),
        ("lm_head (200k vocab)",             2.75,  c("ink", themed),  "→ 8b gs64 shared head (−521 MB)"),
        ("DFlash 2 drafter (separate)",      4.41,  c("goldDeep", themed), "→ grouped-conv → 3.98 ms"),
    ]
    for i, (lbl, ms, col, fix) in enumerate(comps):
        y = 58 + i * 31 + (6 if i == 4 else 0)
        if i == 4:
            p.append(f'  <line x1="{rx}" y1="{y - 6}" x2="{W}" y2="{y - 6}" stroke="{c("rule", themed)}" stroke-width="0.6" stroke-dasharray="2,2"/>')
        w = (ms / max_ms) * bw
        p.append(f'  <text x="{bx - 8}" y="{y + 10}" text-anchor="end" font-family="{FONT_SERIF}" font-size="9.4" fill="{c("ink", themed)}">{esc(lbl)}</text>')
        p.append(f'  <rect x="{bx}" y="{y}" width="{w:.1f}" height="13" rx="1.5" fill="{col}" fill-opacity="0.88"/>')
        p.append(f'  <text x="{bx + w + 5:.1f}" y="{y + 9.5}" font-family="{FONT_MONO}" font-size="8.2" font-weight="600" fill="{col}">{ms:.2f}</text>')
        p.append(f'  <text x="{bx}" y="{y + 23}" font-family="{FONT_SERIF}" font-style="italic" font-size="8.0" fill="{c("muted", themed)}">{esc(fix)}</text>')

    return svg_wrap(
        W, H, "\n".join(p),
        title="M3 Max 329.1 GB/s roofline and 41.25 ms verify budget",
        desc="Left panel shows DRAM bandwidth utilization across lm_head, fused qkvg, and isolated projections; right panel shows the 41.25 ms verification latency breakdown plus DFlash 2 drafter.",
    )


def main() -> None:
    if not UNIFIED_JSON.is_file():
        print(f"ERROR: Missing Exp 10 JSON: {UNIFIED_JSON}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(UNIFIED_JSON.read_text(encoding="utf-8"))
    print(f"Generating 4 simplified Part I Tufte figures into {OUT_DIR} ...")
    save_pair("part1-fig1-spine", build_part1_fig1_spine, data)
    save_pair("part1-fig2-ablation", build_part1_fig2_ablation, data)
    save_pair("part1-fig3-kl", build_part1_fig3_kl, data)
    save_pair("part1-fig4-roofline", build_part1_fig4_roofline)
    print("Done.")


if __name__ == "__main__":
    # The original layouts remain available to import for historical comparisons.
    # Route direct invocation through the same evidence checks as the manuscripts.
    from pathlib import Path
    import subprocess
    import sys

    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "publish.py"), "figures"], check=True)
