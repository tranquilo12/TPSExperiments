#!/usr/bin/env python3
"""Generate Part III Tufte figures (CSS-themed SVG + Riso PDF) from Exp 12-15 JSONs.

Reads directly from:
  - experiments/12-nvfp4-and-chat-probes/runs/20261201T051059Z-exp12a-nvfp4/summary.json
  - experiments/12-nvfp4-and-chat-probes/runs/20261201T075404Z-exp12b-probes/{summary,verify_floor_and_commit}.json
  - experiments/13-turbo-v3-batched-spec/runs/20261201T120659Z-exp13a-probe/expert_union_and_latency.json
  - experiments/14-dflash2-drafter-alignment/runs/20261207T105929Z-exp14/baseline_dual_target.json
  - experiments/14-dflash2-drafter-alignment/runs/20261207T130841Z-exp14-run3/summary.json
  - experiments/15-upstream-and-drafter-audit/runs/20261210T174220Z-exp15f/{shortlist_offline_eval,shortlist_paired_eval}.json

Typography contract (all four figures):
  - Exactly three sizes: 12.5 (title), 9.5 (labels, headers, row text), 8.0 (ticks, notes, legends).
  - Sans carries every title, axis title, label, annotation and footnote: Instrument Sans on the web,
    Libertinus Sans in the PDF. No figure uses a serif face.
  - Mono (JetBrains Mono) is reserved for real code identifiers: git SHAs and code symbols such as
    `chat_tcp`. Mono runs pin weight 400 and style normal, because only JetBrainsMono-Regular ships.
  - Legend markers are SVG shapes, never Unicode glyphs, so the PDF needs no fallback font.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_figures as _gf  # noqa: E402
from generate_figures import FONT_MONO, c, esc, save_pair, svg_wrap  # noqa: E402, F401

TPS_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent

EXP12A_SUM = TPS_ROOT / "experiments/12-nvfp4-and-chat-probes/runs/20261201T051059Z-exp12a-nvfp4/summary.json"
EXP12B_SUM = TPS_ROOT / "experiments/12-nvfp4-and-chat-probes/runs/20261201T075404Z-exp12b-probes/summary.json"
EXP12B_VFC = TPS_ROOT / "experiments/12-nvfp4-and-chat-probes/runs/20261201T075404Z-exp12b-probes/verify_floor_and_commit.json"
EXP13A_EU = TPS_ROOT / "experiments/13-turbo-v3-batched-spec/runs/20261201T120659Z-exp13a-probe/expert_union_and_latency.json"
EXP14_BASE = TPS_ROOT / "experiments/14-dflash2-drafter-alignment/runs/20261207T105929Z-exp14/baseline_dual_target.json"
EXP14_R3 = TPS_ROOT / "experiments/14-dflash2-drafter-alignment/runs/20261207T130841Z-exp14-run3/summary.json"
EXP15F_OFF = TPS_ROOT / "experiments/15-upstream-and-drafter-audit/runs/20261210T174220Z-exp15f/shortlist_offline_eval.json"
EXP15F_PAIRED = TPS_ROOT / "experiments/15-upstream-and-drafter-audit/runs/20261210T174220Z-exp15f/shortlist_paired_eval.json"

# Strict three-size scale (SVG user units) shared by every Part III figure.
S_TITLE = 12.5
S_LABEL = 9.5
S_NOTE = 8.0

MINUS = "−"  # U+2212 exists in Newsreader, Instrument Sans and Libertinus Sans


def _sans(themed: bool = True) -> str:
    """Resolve sans stack: Instrument Sans on the web, Libertinus Sans in the PDF."""
    return "'Instrument Sans', 'Helvetica Neue', Arial, sans-serif" if themed else "'Libertinus Sans', sans-serif"


def _mono(themed: bool = True) -> str:
    """Resolve monospace stack. Use only for real code identifiers such as git SHAs."""
    return FONT_MONO if themed else "'JetBrains Mono', monospace"


def _bold(themed: bool) -> str:
    """Instrument Sans tops out at 600 by site rule; Libertinus Sans ships Regular and Bold only."""
    return "600" if themed else "700"


def _signed(v: float, nd: int) -> str:
    """Signed fixed-point number with a true minus sign (U+2212)."""
    return f"{v:+.{nd}f}".replace("-", MINUS)


def _text(
    x: float,
    y: float,
    s: str,
    *,
    size: float,
    fam: str,
    fill: str,
    anchor: str = "start",
    weight: str | None = None,
    italic: bool = False,
) -> str:
    """One SVG text element. `s` is escaped here, so pass plain text."""
    assert size in (S_TITLE, S_LABEL, S_NOTE), f"size {size} breaks the 3-size scale"
    parts = [f'x="{x:.1f}"', f'y="{y:.1f}"']
    if anchor != "start":
        parts.append(f'text-anchor="{anchor}"')
    parts.append(f'font-family="{fam}"')
    if italic:
        parts.append('font-style="italic"')
    parts.append(f'font-size="{size:g}"')
    if weight:
        parts.append(f'font-weight="{weight}"')
    parts.append(f'fill="{fill}"')
    return f'  <text {" ".join(parts)}>{esc(s)}</text>'


def _rich(
    x: float,
    y: float,
    runs: list[tuple],
    *,
    size: float,
    fill: str,
    anchor: str = "start",
    weight: str | None = None,
    italic: bool = False,
) -> str:
    """Text with mixed families on one line. Each run is (text, family, fill[, dx]); fill '' keeps `fill`."""
    parts = [f'x="{x:.1f}"', f'y="{y:.1f}"']
    if anchor != "start":
        parts.append(f'text-anchor="{anchor}"')
    if italic:
        parts.append('font-style="italic"')
    parts.append(f'font-family="{runs[0][1]}"')
    parts.append(f'font-size="{size:g}"')
    if weight:
        parts.append(f'font-weight="{weight}"')
    parts.append(f'fill="{fill}"')
    # Mono runs pin weight 400: only JetBrainsMono-Regular ships, so inheriting bold forces a synthetic face.
    spans = "".join(
        f'<tspan font-family="{fam}"'
        + (' font-weight="400"' + (' font-style="normal"' if italic else "") if "Mono" in fam else "")
        + (f' fill="{col}"' if col else "")
        + (f' dx="{run[3]}"' if len(run) > 3 else "")
        + f">{esc(t)}</tspan>"
        for run in runs
        for t, fam, col in [run[:3]]
    )
    return f'  <text {" ".join(parts)}>{spans}</text>'


def _dot(cx: float, cy: float, r: float, *, fill: str = "none", stroke: str | None = None, sw: float = 1.2) -> str:
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}"{st}/>'


def _legend(
    items: list[tuple[str, str, str]],
    *,
    x_end: float,
    y: float,
    themed: bool,
    gap: float = 14.0,
) -> list[str]:
    """Right-aligned legend. Each item is (kind, color-token, label); kind is 'fill', 'ring' or 'bar'.

    Label width is estimated at 4.1 units per character at size 8.
    """
    out: list[str] = []
    ss = _sans(themed)
    widths = [10.0 + 4.1 * len(lbl) for _, _, lbl in items]
    x = x_end - (sum(widths) + gap * (len(items) - 1))
    for (kind, tok, lbl), w in zip(items, widths):
        col = c(tok, themed)
        if kind == "fill":
            out.append(_dot(x + 3.0, y - 2.8, 2.9, fill=col))
        elif kind == "ring":
            out.append(_dot(x + 3.0, y - 2.8, 2.7, fill=c("paper", themed), stroke=col, sw=1.3))
        else:
            out.append(f'  <line x1="{x:.1f}" y1="{y - 2.8:.1f}" x2="{x + 6:.1f}" y2="{y - 2.8:.1f}" stroke="{col}" stroke-width="1.6"/>')
        out.append(_text(x + 10.0, y, lbl, size=S_NOTE, fam=ss, fill=c("muted", themed)))
        x += w + gap
    return out


def _find_eu_case(eu: dict[str, Any], cohort: str, b: int, w: int) -> dict[str, Any]:
    for case in eu["cases"]:
        if case.get("cohort") == cohort and case["B"] == b and case["W"] == w:
            return case
    raise KeyError(f"Missing expert-union case cohort={cohort} B={b} W={w}")


# ==============================================================================
# PART III, FIGURE 1: One verify round on a single millisecond scale (Experiments 12-15)
# ==============================================================================
def build_part3_fig1_spine(
    e12a: dict[str, Any],
    e12b: dict[str, Any],
    e12b_vfc: dict[str, Any],
    e13_eu: dict[str, Any],
    e14_base: dict[str, Any],
    e14_r3: dict[str, Any],
    e15_off: dict[str, Any],
    e15_paired: dict[str, Any],
    *,
    themed: bool,
) -> str:
    """Single-panel latency strip. Table 1 already carries the scorecard, so this figure only shows
    where one verify round lands between the 400 GB/s bus wall and the batched streams."""
    ss, mf = _sans(themed), _mono(themed)
    bd = _bold(themed)
    ink, muted, rule, bad, good, paper = (c(t, themed) for t in ("ink", "muted", "rule", "crimson", "teal", "paper"))

    floor_ms = e12b_vfc["verify"]["components"]["8/8"]["verify_tree_ms"]  # unpruned width-8 target floor
    stock_ms = e15_paired["in_process"]["pooled"]["S"]["ms_rd"]
    live_ms = e15_paired["in_process"]["pooled"]["E"]["ms_rd"]
    # Clean-fit round latency (T = 0) from the counterfactual sweep (Table 2, Exp 13 forecast).
    clean_b2w4, clean_b4w4 = 45.92, 69.18
    bus_ms = 20.1  # 8.05 GB per round at the nominal 400 GB/s bus (Part II)
    # Test counts for the shortlist commit 2ede57d (g0-compare-hardening-vs-shortlist.json).
    tests_pass = 1277

    W, H = 704, 178
    p: list[str] = []
    p.append(_text(0, 16, "One verify round on a single scale, in milliseconds (lower is faster)", size=S_TITLE, fam=ss, fill=ink, weight="600"))
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{rule}" stroke-width="0.9"/>')

    ax0, ax1, max_ms = 18.0, 686.0, 75.0

    def sx(v: float) -> float:
        return ax0 + (v / max_ms) * (ax1 - ax0)

    ay = 104.0
    p.append(f'  <line x1="{ax0}" y1="{ay}" x2="{ax1}" y2="{ay}" stroke="{rule}" stroke-width="1.0"/>')
    for tick in (0, 15, 30, 45, 60, 75):
        tx = sx(tick)
        p.append(f'  <line x1="{tx:.1f}" y1="{ay}" x2="{tx:.1f}" y2="{ay + 4.5}" stroke="{muted}" stroke-width="0.8"/>')
        p.append(_text(tx, ay + 15, str(tick), size=S_NOTE, fam=ss, fill=muted, anchor="middle"))

    # Gap between the bus wall and the floor, drawn once as a heavy ink segment.
    p.append(f'  <line x1="{sx(bus_ms):.1f}" y1="{ay}" x2="{sx(floor_ms):.1f}" y2="{ay}" stroke="{ink}" stroke-width="2.0"/>')
    p.append(f'  <line x1="{sx(floor_ms):.1f}" y1="{ay}" x2="{sx(clean_b4w4):.1f}" y2="{ay}" stroke="{bad}" stroke-width="1.4" stroke-dasharray="4,3"/>')

    # Row labels above the axis (one row), each with a short leader to its dot.
    row_y = 84.0
    lead_top = row_y + 5

    def leader(x: float, y0: float, y1: float, col: str) -> str:
        return f'  <line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="0.7"/>'

    # 20.1 bus wall
    p.append(leader(sx(bus_ms), lead_top, ay - 4, muted))
    p.append(f'  <line x1="{sx(bus_ms):.1f}" y1="{ay - 7}" x2="{sx(bus_ms):.1f}" y2="{ay + 7}" stroke="{muted}" stroke-width="1.1" stroke-dasharray="2,2"/>')
    p.append(_text(sx(bus_ms), row_y, f"{bus_ms:.1f} bus wall (400 GB/s)", size=S_NOTE, fam=ss, fill=muted, anchor="middle"))

    # 34.11 live (pine green), labelled in a two-line block at the top, to the right of the cluster
    x_live = sx(live_ms)
    p.append(leader(x_live, 62, ay - 5, good))
    p.append(_dot(x_floor_ring := sx(floor_ms), ay, 6.6, fill="none", stroke=ink, sw=1.3))  # floor ring sits behind the live dot
    p.append(_dot(x_live, ay, 3.7, fill=good))
    p.append(_text(x_live + 10, 48, f"{live_ms:.2f} live with D-Cut and the 49k shortlist (stock {stock_ms:.2f})", size=S_LABEL, fam=ss, fill=good, weight=bd))
    p.append(
        _rich(
            x_live + 10,
            62,
            [("Commit", ss, ""), ("2ede57d", mf, "", 2.5), (f": {tests_pass:,} tests pass, 0 new failures.", ss, "")],
            size=S_NOTE,
            fill=muted,
        )
    )

    # 34.25 unpruned width-8 floor, labelled below the axis so it never touches the live label
    x_floor = sx(floor_ms)
    p.append(leader(x_floor, ay + 21, ay + 31, ink))
    p.append(
        _rich(
            x_floor + 6,
            ay + 41,
            [(f"{floor_ms:.2f} unpruned width-8 target floor, commit", ss, ""), ("fcc1d88", mf, "", 2.5)],
            size=S_NOTE,
            fill=ink,
        )
    )

    # Batched streams (terracotta), labelled above the axis
    for ms_val, lbl, bold in ((clean_b2w4, "two-stream batch (B = 2, W = 4)", False), (clean_b4w4, "four-stream batch (B = 4, W = 4)", True)):
        xs = sx(ms_val)
        p.append(leader(xs, lead_top, ay - 4, bad))
        p.append(_dot(xs, ay, 3.4 if bold else 2.8, fill=bad))
        # The rightmost label hugs the right edge so a wider web font grows leftwards, never past the viewBox.
        if xs + 70 > W:
            p.append(_text(W - 2, row_y, f"{ms_val:.1f} {lbl}", size=S_NOTE, fam=ss, fill=bad, anchor="end", weight=bd if bold else None))
        else:
            p.append(_text(xs, row_y, f"{ms_val:.1f} {lbl}", size=S_NOTE, fam=ss, fill=bad, anchor="middle", weight=bd if bold else None))

    p.append(_text(ax1, H - 8, "Streams use the clean 296 GB/s fit of Table 2, a counterfactual forecast.", size=S_NOTE, fam=ss, fill=muted, anchor="end", italic=True))

    return svg_wrap(
        W,
        H,
        "\n".join(p),
        title="One verify round on a single millisecond scale across Experiments 12 to 15",
        desc="Millisecond strip from 0 to 75 ms. It marks the 20.1 ms bus wall at 400 GB/s, the 34.25 ms unpruned width-8 verify floor, the live round at 34.11 ms with D-Cut and the 49k shortlist against 34.28 ms for stock, 45.9 ms for a two-stream batch and 69.2 ms for a four-stream batch.",
    )


# ==============================================================================
# PART III, FIGURE 2: Verify-pass budget (12B) and expert-union growth (13A)
# ==============================================================================
def build_part3_fig2_verify_union(
    e12b: dict[str, Any],
    e12b_vfc: dict[str, Any],
    e13_eu: dict[str, Any],
    *,
    themed: bool,
) -> str:
    ss = _sans(themed)
    bd = _bold(themed)
    ink, muted, rule, bad, good, paper = (c(t, themed) for t in ("ink", "muted", "rule", "crimson", "teal", "paper"))

    c88 = e12b_vfc["verify"]["components"]["8/8"]
    c84 = e12b_vfc["verify"]["components"]["8/4"]
    c44 = e12b_vfc["verify"]["components"]["4/4"]
    comp = c88["component_ms"]
    tot_88 = c88["verify_tree_ms"]
    sum_88 = c88["sum_components_ms"]
    commit_ub = e12b["max_observed_commit_upper_bound_ms_per_round"]
    unfenced_delta = e12b_vfc["commit"]["next_verify_delta_ms"]
    moe_pct_84 = c84["component_ms"]["mega_moe"] / c84["sum_components_ms"] * 100.0

    W, H = 704, 272
    p: list[str] = []
    p.append(_text(0, 16, "Where the verify time goes, and why batching widens the expert union", size=S_TITLE, fam=ss, fill=ink, weight="600"))
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{rule}" stroke-width="0.9"/>')

    # Panel A: reconciled verify pass at width 8
    p.append(_text(0, 42, f"A · One verify pass at width 8: {tot_88:.2f} ms, residual {_signed(c88['residual_pct'], 2)}%", size=S_LABEL, fam=ss, fill=ink, weight=bd))

    stages = [
        ("MegaMoE expert layers", comp["mega_moe"], good),
        ("Dense projections", comp["dense_projections"], ink),
        ("Controllers and norms", comp["controllers_residuals"], ink),
        ("Attention core", comp["attention_core"], ink),
        ("Final norm and head", comp["norm_head"], muted),
        ("Short convs and embed", comp["short_conv"] + comp["embedding_setup"], muted),
        ("Dispatch and sync", comp["dispatch_build_sync"], muted),
    ]
    bx0, bw_max, ms_max = 132.0, 146.0, 23.0
    for i, (lbl, val, col) in enumerate(stages):
        y = 54 + i * 24
        bw = max(1.8, (val / ms_max) * bw_max)
        pct = val / sum_88 * 100.0
        p.append(_text(bx0 - 6, y + 9.5, lbl, size=S_LABEL, fam=ss, fill=ink, anchor="end"))
        p.append(f'  <rect x="{bx0}" y="{y + 1}" width="{bw:.1f}" height="10.5" fill="{col}" fill-opacity="0.88"/>')
        if val > 18.0:
            p.append(_text(bx0 + bw - 4, y + 9.2, f"{val:.2f} ms", size=S_NOTE, fam=ss, fill=paper, anchor="end", weight=bd))
            p.append(_text(bx0 + bw + 5, y + 9.2, f"{pct:.1f}%", size=S_NOTE, fam=ss, fill=col, weight=bd))
        else:
            p.append(_text(bx0 + bw + 5, y + 9.2, f"{val:.2f} ms · {pct:.1f}%", size=S_NOTE, fam=ss, fill=col))

    # Side-branch commit bound, below a dashed rule
    cy = 228
    p.append(f'  <line x1="0" y1="{cy - 7}" x2="342" y2="{cy - 7}" stroke="{rule}" stroke-width="0.6" stroke-dasharray="2,2"/>')
    cw = max(2.0, (commit_ub / ms_max) * bw_max)
    p.append(_text(bx0 - 6, cy + 7.5, "Side-branch commit", size=S_LABEL, fam=ss, fill=bad, anchor="end"))
    p.append(f'  <rect x="{bx0}" y="{cy - 0.5}" width="{cw:.1f}" height="10" fill="{bad}" fill-opacity="0.85"/>')
    p.append(_text(bx0 + cw + 5, cy + 7.5, f"at most {commit_ub:.3f} ms per round (unfenced +{unfenced_delta:.3f})", size=S_NOTE, fam=ss, fill=bad))
    p.append(
        _text(
            0,
            H - 8,
            f"Narrower rows: {c84['verify_tree_ms']:.2f} ms with MoE at {moe_pct_84:.1f}%; fully compact {c44['verify_tree_ms']:.2f} ms.",
            size=S_NOTE,
            fam=ss,
            fill=muted,
            italic=True,
        )
    )

    p.append(f'  <line x1="354" y1="36" x2="354" y2="{H - 8}" stroke="{rule}" stroke-width="0.7"/>')

    # Panel B: expert union
    p.append(_text(368, 42, "B · Distinct experts used per layer, of 128", size=S_LABEL, fam=ss, fill=ink, weight=bd))

    cfgs = [
        ("B1 W4", "R=4", 1, 4),
        ("B1 W8", "R=8", 1, 8),
        ("B2 W4", "R=8", 2, 4),
        ("B2 W6", "R=12", 2, 6),
        ("B4 W3", "R=12", 4, 3),
        ("B4 W4", "R=16", 4, 4),
    ]
    mix_cases = [_find_eu_case(e13_eu, "mixed", b, w) for _, _, b, w in cfgs]
    dir_u = [_find_eu_case(e13_eu, "direct_chat", b, w)["mean"] for _, _, b, w in cfgs]
    mix_u = [cs["mean"] for cs in mix_cases]
    eu_b4w4_mix = mix_cases[-1]
    tree_t0 = eu_b4w4_mix["tree_prices"]["T0/dc0"]["active_union_by_visit"]
    tree_t0_mean = sum(tree_t0) / len(tree_t0)
    tree_t0_max = max(tree_t0)
    assert tree_t0_max == 64, f"T=0 tree max should be 64, got {tree_t0_max}"
    b4w4_gt32 = eu_b4w4_mix["fraction_gt32"] * 100.0

    rx0, rx1, ry0, ry1 = 398.0, 686.0, 62.0, 212.0
    ymax = 60.0

    def px(i: int) -> float:
        return rx0 + (i / (len(cfgs) - 1)) * (rx1 - rx0)

    def py(u: float) -> float:
        return ry1 - (u / ymax) * (ry1 - ry0)

    for yt in (0, 16, 32, 48):
        yy = py(yt)
        if yt == 32:
            p.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{bad}" stroke-width="1.0" stroke-dasharray="3,2"/>')
            p.append(_text(rx0 - 6, yy + 3, "32", size=S_NOTE, fam=ss, fill=bad, anchor="end", weight=bd))
        else:
            p.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{rule}" stroke-width="0.5"/>')
            p.append(_text(rx0 - 6, yy + 3, str(yt), size=S_NOTE, fam=ss, fill=muted, anchor="end"))

    p.append(f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{ink}" stroke-width="0.8"/>')
    for i, (lbl, rlbl, _, _) in enumerate(cfgs):
        xx = px(i)
        p.append(_text(xx, ry1 + 12, lbl, size=S_NOTE, fam=ss, fill=ink, anchor="middle"))
        p.append(_text(xx, ry1 + 22, rlbl, size=S_NOTE, fam=ss, fill=muted, anchor="middle"))

    pts_mix = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(mix_u))
    pts_dir = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(dir_u))
    p.append(f'  <polyline fill="none" stroke="{ink}" stroke-width="1.8" points="{pts_mix}"/>')
    p.append(f'  <polyline fill="none" stroke="{muted}" stroke-width="1.4" stroke-dasharray="4,2" points="{pts_dir}"/>')
    for i, (vm, vd) in enumerate(zip(mix_u, dir_u)):
        xx = px(i)
        hi = i >= 4
        p.append(_dot(xx, py(vm), 3.3 if hi else 2.6, fill=bad if hi else ink))
        p.append(_dot(xx, py(vd), 2.4, fill=paper, stroke=muted, sw=1.2))

    # Direct inline annotations
    p.append(_text(rx0 + 2, py(32) - 6, "32-slot cap", size=S_NOTE, fam=ss, fill=bad))
    p.append(_text(rx1, py(32) + 11, f"{b4w4_gt32:.1f}% of visits above 32 at B=4", size=S_NOTE, fam=ss, fill=bad, anchor="end"))
    p.append(_text(px(0) + 2, py(mix_u[0]) + 13, f"{mix_u[0]:.1f}", size=S_NOTE, fam=ss, fill=ink))
    p.append(_text(px(1), py(mix_u[1]) + 13, f"{mix_u[1]:.1f}", size=S_NOTE, fam=ss, fill=ink, anchor="middle"))
    p.append(_text(px(2) - 4, py(mix_u[2]) - 8, f"{mix_u[2]:.1f}", size=S_NOTE, fam=ss, fill=ink, anchor="end"))
    p.append(_text(px(4) - 6, py(mix_u[4]) - 7, f"{mix_u[4]:.1f}", size=S_NOTE, fam=ss, fill=bad, anchor="end", weight=bd))
    p.append(_text(px(5), py(mix_u[5]) - 22, f"T=0 tree: mean {tree_t0_mean:.1f}, max {tree_t0_max}", size=S_NOTE, fam=ss, fill=bad, anchor="end", weight=bd))
    p.append(_text(px(5), py(mix_u[5]) - 11, f"Mixed snapshot {mix_u[5]:.1f}", size=S_NOTE, fam=ss, fill=bad, anchor="end"))
    p.append(_text(px(5), py(dir_u[5]) + 22, f"Direct chat {dir_u[5]:.1f}", size=S_NOTE, fam=ss, fill=muted, anchor="end"))

    p.append(
        _text(
            368,
            H - 8,
            f"At equal R=8, splitting into two streams lifts experts {mix_u[1]:.1f} to {mix_u[2]:.1f}.",
            size=S_NOTE,
            fam=ss,
            fill=muted,
            italic=True,
        )
    )

    return svg_wrap(
        W,
        H,
        "\n".join(p),
        title="Verify-pass time budget and expert-union growth under batching",
        desc="Left panel splits the 34.25 ms width-8 verify pass (MegaMoE 21.24 ms, 62.0%; side-branch commit at most 0.855 ms per round). Right panel plots distinct experts per layer rising from 15.6 and 25.3 for one stream to 46.1 and 50.1 for four streams, with the T=0 tree at mean 51.5 and maximum 64.",
    )


# ==============================================================================
# PART III, FIGURE 3: Exp 14 distillation trajectory vs. Exp 15F shortlist match
# ==============================================================================
def build_part3_fig3_distill_shortlist(
    e14_r3: dict[str, Any],
    e15_off: dict[str, Any],
    *,
    themed: bool,
) -> str:
    ss = _sans(themed)
    bd = _bold(themed)
    ink, muted, rule, bad, good, paper = (c(t, themed) for t in ("ink", "muted", "rule", "crimson", "teal", "paper"))

    jc = e14_r3["evaluations"]["joint_calibrated"]
    lo = e14_r3["evaluations"]["lora_only_control"]
    stock_s = jc[0]["selection_score"]
    scale115 = e14_r3["stock_score_scale_control"]["1.15"]["selection_score"]
    best_jc = max(jc[1:], key=lambda r: r["selection_score"])

    f2 = e15_off["F2"]["table"]
    s65, e49, e32 = f2["stock_frspec_65536"], f2["empirical_49152"], f2["empirical_32768"]

    W, H = 704, 258
    p: list[str] = []
    p.append(_text(0, 16, "Self-distillation stalls at stock; a smaller shortlist lifts top-16 agreement", size=S_TITLE, fam=ss, fill=ink, weight="600"))
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{rule}" stroke-width="0.9"/>')

    # Panel A
    p.append(_text(0, 42, "A · Experiment 14 Run 3 score against stock", size=S_LABEL, fam=ss, fill=ink, weight=bd))
    ax0, ax1, ay0, ay1 = 44.0, 332.0, 62.0, 206.0
    ymin, ymax = 2.21, 2.38

    def dx(step: float) -> float:
        return ax0 + (step / 300.0) * (ax1 - ax0)

    def dy(sc: float) -> float:
        return ay1 - ((sc - ymin) / (ymax - ymin)) * (ay1 - ay0)

    for yt in (2.22, 2.26, 2.30, 2.34, 2.38):
        yy = dy(yt)
        p.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{rule}" stroke-width="0.5"/>')
        p.append(_text(ax0 - 6, yy + 3, f"{yt:.2f}", size=S_NOTE, fam=ss, fill=muted, anchor="end"))
    p.append(f'  <line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{ink}" stroke-width="0.8"/>')
    for st in (0, 50, 100, 150, 200, 250, 300):
        p.append(_text(dx(st), ay1 + 12, str(st), size=S_NOTE, fam=ss, fill=muted, anchor="middle"))

    p.append(f'  <line x1="{ax0}" y1="{dy(stock_s):.1f}" x2="{ax1}" y2="{dy(stock_s):.1f}" stroke="{ink}" stroke-width="1.0" stroke-dasharray="4,2"/>')
    p.append(f'  <line x1="{ax0}" y1="{dy(scale115):.1f}" x2="{ax1}" y2="{dy(scale115):.1f}" stroke="{bad}" stroke-width="1.0" stroke-dasharray="2,2"/>')
    p.append(_text(ax1, dy(scale115) - 5, f"Stock × 1.15 = {scale115:.4f} (net {MINUS}1.9% tok/s)", size=S_NOTE, fam=ss, fill=bad, anchor="end", weight=bd))
    p.append(_text(ax1, dy(stock_s) - 4.5, f"Stock {stock_s:.4f}, the pass bar", size=S_NOTE, fam=ss, fill=ink, anchor="end"))

    pts_jc = " ".join(f"{dx(r['step']):.1f},{dy(r['selection_score']):.1f}" for r in jc)
    pts_lo = " ".join(f"{dx(r['step']):.1f},{dy(r['selection_score']):.1f}" for r in lo)
    p.append(f'  <polyline fill="none" stroke="{ink}" stroke-width="1.7" points="{pts_jc}"/>')
    p.append(f'  <polyline fill="none" stroke="{muted}" stroke-width="1.3" stroke-dasharray="3,2" points="{pts_lo}"/>')
    for r in jc:
        is_best = r["step"] == best_jc["step"]
        p.append(_dot(dx(r["step"]), dy(r["selection_score"]), 3.1 if is_best else 2.2, fill=bad if is_best else ink))
    for r in lo[1:]:
        p.append(_dot(dx(r["step"]), dy(r["selection_score"]), 2.2, fill=paper, stroke=muted, sw=1.2))

    p.append(_text(ax1, dy(2.304), f"Best {best_jc['selection_score']:.4f} at step 100; 12 of 12 below stock", size=S_NOTE, fam=ss, fill=bad, anchor="end", weight=bd))
    p.append(_text(ax1, dy(jc[-1]["selection_score"]) - 7, "Calibrated joint", size=S_NOTE, fam=ss, fill=ink, anchor="end"))
    best_lo = max(lo[1:], key=lambda r: r["selection_score"])
    p.append(_text(dx(50) + 4, dy(lo[2]["selection_score"]) + 11, f"LoRA only (best {best_lo['selection_score']:.3f})", size=S_NOTE, fam=ss, fill=muted))
    p.append(_text(0, H - 8, "Step on the 532-rollout cache. Stock × 1.15 adds 0.52 D-Cut nodes, about 1.0 ms per round.", size=S_NOTE, fam=ss, fill=muted, italic=True))

    p.append(f'  <line x1="354" y1="36" x2="354" y2="{H - 8}" stroke="{rule}" stroke-width="0.7"/>')

    # Panel B
    p.append(_text(368, 42, "B · Experiment 15F top-16 agreement with the full head", size=S_LABEL, fam=ss, fill=ink, weight=bd))
    p.extend(
        _legend(
            [("ring", "muted", "Stock 65k"), ("fill", "teal", "Empirical 49k, 25% fewer rows")],
            x_end=W - 6,
            y=56,
            themed=themed,
        )
    )

    domains = [
        ("S1 Chat (both)", s65["chat_S1"] * 100.0, e49["chat_S1"] * 100.0),
        ("S2 Code alone", s65["code_S2"] * 100.0, e49["code_S2"] * 100.0),
        ("S2 Math", s65["math_S2"] * 100.0, e49["math_S2"] * 100.0),
        ("S3 Multilingual", s65["multilingual_S3"] * 100.0, e49["multilingual_S3"] * 100.0),
        ("S3 ASCII to non-ASCII", s65["S3_ascii_prompt"] * 100.0, e49["S3_ascii_prompt"] * 100.0),
    ]
    tx0, tx1 = 492.0, 612.0
    for pct in (0, 25, 50, 75, 100):
        xx = tx0 + (pct / 100.0) * (tx1 - tx0)
        p.append(f'  <line x1="{xx:.1f}" y1="68" x2="{xx:.1f}" y2="210" stroke="{rule}" stroke-width="0.5"/>')
        p.append(_text(xx, 222, f"{pct}%", size=S_NOTE, fam=ss, fill=muted, anchor="middle"))
    for i, (dlbl, v65, v49) in enumerate(domains):
        yy = 82 + i * 28
        x65 = tx0 + (v65 / 100.0) * (tx1 - tx0)
        x49 = tx0 + (v49 / 100.0) * (tx1 - tx0)
        p.append(_text(tx0 - 8, yy + 3.2, dlbl, size=S_LABEL, fam=ss, fill=ink, anchor="end"))
        p.append(f'  <line x1="{tx0}" y1="{yy}" x2="{tx1}" y2="{yy}" stroke="{rule}" stroke-width="0.6"/>')
        p.append(f'  <line x1="{x65:.1f}" y1="{yy}" x2="{x49:.1f}" y2="{yy}" stroke="{good}" stroke-width="2.2"/>')
        p.append(_dot(x65, yy, 3.2, fill=paper, stroke=muted, sw=1.4))
        p.append(_dot(x49, yy, 3.6, fill=good))
        p.append(_text(tx1 + 10, yy + 3.0, f"{v65:.1f} to {v49:.1f}%", size=S_NOTE, fam=ss, fill=good if i < 2 else ink, weight=bd if i < 2 else None))
    p.append(
        _text(
            368,
            H - 8,
            f"The 32k list fails code ({e32['code_S2'] * 100:.2f}% against {s65['code_S2'] * 100:.2f}%); 49k wins every domain.",
            size=S_NOTE,
            fam=ss,
            fill=muted,
            italic=True,
        )
    )

    return svg_wrap(
        W,
        H,
        "\n".join(p),
        title="Self-distillation score against stock, and empirical 49k shortlist agreement with the full head",
        desc="Left panel shows Experiment 14 Run 3 checkpoints staying below the stock score 2.3200, next to the stock times 1.15 width-inflation artifact at 2.3496. Right panel compares stock 65k with empirical 49k top-16 agreement against the full 200k head: chat 76.6% to 92.7%, code 83.5% to 88.7%, math 81.0% to 88.5%, multilingual 69.5% to 72.9%, and ASCII prompts with non-ASCII answers 0.0% to 19.8%.",
    )


# ==============================================================================
# PART III, FIGURE 4: Exp 15F paired A/B throughput deltas (49k vs 65k)
# ==============================================================================
def build_part3_fig4_shortlist_tps(
    e15_paired: dict[str, Any],
    *,
    themed: bool,
) -> str:
    ss = _sans(themed)
    bd = _bold(themed)
    ink, muted, rule, bad, good, paper = (c(t, themed) for t in ("ink", "muted", "rule", "crimson", "teal", "paper"))

    ip = e15_paired["in_process"]["across_blocks"]
    ab = e15_paired["branch_abba"]["across_blocks"]
    g1 = e15_paired["g1_null_calibration"]["across_blocks"]
    aa_s = e15_paired["in_process"]["aa_null_stock"]["mean"]
    aa_e = e15_paired["in_process"]["aa_null_empirical"]["mean"]
    bs = e15_paired["branch_abba"]["per_target"]["base"]["suites"]
    us = e15_paired["branch_abba"]["per_target"]["uncensored"]["suites"]

    W, H = 704, 308
    p: list[str] = []
    p.append(_text(0, 16, "Paired throughput change: 49k empirical against 65k stock shortlist (%)", size=S_TITLE, fam=ss, fill=ink, weight="600"))
    p.append(f'  <line x1="0" y1="26" x2="{W}" y2="26" stroke="{rule}" stroke-width="0.9"/>')

    # Axis geometry: -1.6% .. +6.4%
    x0, x1 = 210.0, 540.0
    vmin, vmax = -1.6, 6.4

    def sx(val: float) -> float:
        return x0 + ((val - vmin) / (vmax - vmin)) * (x1 - x0)

    x_zero = sx(0.0)
    x_guard = sx(-1.0)
    top_y, bot_y = 54.0, 250.0
    for tk in (-1, 0, 1, 2, 3, 4, 5, 6):
        xx = sx(tk)
        if tk == 0:
            p.append(f'  <line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{bot_y}" stroke="{ink}" stroke-width="0.9"/>')
        elif tk == -1:
            p.append(f'  <line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{bot_y}" stroke="{bad}" stroke-width="0.8" stroke-dasharray="2.5,2.5"/>')
        else:
            p.append(f'  <line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{bot_y}" stroke="{rule}" stroke-width="0.5"/>')
        label = f"{MINUS}1%" if tk == -1 else ("0%" if tk == 0 else f"{tk:+d}%")
        p.append(_text(xx, bot_y + 12, label, size=S_NOTE, fam=ss, fill=bad if tk == -1 else muted, anchor="middle"))
    p.append(_text(x_guard, top_y - 5, "floor", size=S_NOTE, fam=ss, fill=bad, anchor="middle"))

    # Group A: pooled blocks and nulls
    p.append(_text(0, 42, "Pooled blocks and nulls", size=S_LABEL, fam=ss, fill=muted, weight=bd))
    p.extend(
        _legend(
            [("fill", "teal", "Base"), ("ring", "muted", "Uncensored"), ("bar", "muted", "95% block interval")],
            x_end=W - 6,
            y=42,
            themed=themed,
        )
    )

    pooled_rows = [
        ("Interleaved runs (Base, 3 blocks)", ip["mean"], ip["lo"], ip["hi"], good, True, f"+{ip['mean']:.2f}% [+{ip['lo']:.2f}, +{ip['hi']:.2f}]"),
        ("Branch ABBA (3 blocks)", ab["mean"], ab["lo"], ab["hi"], good, True, f"+{ab['mean']:.3f}% [+{ab['lo']:.2f}, +{ab['hi']:.2f}]"),
        ("Same-table null (3 blocks)", g1["mean"], g1["lo"], g1["hi"], muted, False, f"{_signed(g1['mean'], 2)}% [{_signed(g1['lo'], 2)}, +{g1['hi']:.2f}]"),
    ]
    for i, (lbl, mu, lo, hi, col, bold, rtxt) in enumerate(pooled_rows):
        yy = 66 + i * 21
        p.append(_text(x0 - 10, yy + 3.2, lbl, size=S_LABEL, fam=ss, fill=col if bold else muted, anchor="end", weight=bd if bold else None))
        p.append(f'  <line x1="{sx(lo):.1f}" y1="{yy}" x2="{sx(hi):.1f}" y2="{yy}" stroke="{col}" stroke-width="{2.0 if bold else 1.3}"/>')
        p.append(f'  <line x1="{sx(lo):.1f}" y1="{yy - 3.5}" x2="{sx(lo):.1f}" y2="{yy + 3.5}" stroke="{col}" stroke-width="1.1"/>')
        p.append(f'  <line x1="{sx(hi):.1f}" y1="{yy - 3.5}" x2="{sx(hi):.1f}" y2="{yy + 3.5}" stroke="{col}" stroke-width="1.1"/>')
        p.append(_dot(sx(mu), yy, 3.8 if bold else 2.8, fill=col))
        p.append(_text(x1 + 12, yy + 3.2, rtxt, size=S_NOTE, fam=ss, fill=col, weight=bd if bold else None))

    # Divider into suite breakdown
    p.append(f'  <line x1="0" y1="126" x2="{W}" y2="126" stroke="{rule}" stroke-width="0.6"/>')
    p.append(_text(0, 139, "Branch ABBA by suite", size=S_LABEL, fam=ss, fill=muted, weight=bd))

    suite_rows = [
        ("Open chat, T = 1", "exp14_direct_external_t1", True),
        ("Open chat, T = 0", "exp14_direct_external_t0", False),
        ("Held-out 12, T = 1", "exp14_heldout_t1", False),
        ("Held-out 12, T = 0", "exp14_heldout_t0", False),
        ("Exp 11 anchor, T = 0", "exp11_anchor_t0", False),
        ("Exp 11 anchor, T = 1", "exp11_anchor_t1", False),
    ]
    for i, (slbl, skey, hi) in enumerate(suite_rows):
        yy = 154 + i * 18.4
        bv, uv = bs[skey]["gain_pct"], us[skey]["gain_pct"]
        p.append(_text(x0 - 10, yy + 3.0, slbl, size=S_LABEL, fam=ss, fill=good if hi else ink, anchor="end", weight=bd if hi else None))
        bcol = good if hi or bv >= 1.5 else (ink if bv >= 0 else muted)
        p.append(f'  <line x1="{x_zero:.1f}" y1="{yy - 2.2}" x2="{sx(bv):.1f}" y2="{yy - 2.2}" stroke="{bcol}" stroke-width="{2.2 if hi else 1.4}"/>')
        p.append(_dot(sx(bv), yy - 2.2, 3.6 if hi else 2.8, fill=bcol))
        ucol = good if hi or uv >= 1.5 else muted
        p.append(f'  <line x1="{x_zero:.1f}" y1="{yy + 2.6}" x2="{sx(uv):.1f}" y2="{yy + 2.6}" stroke="{ucol}" stroke-width="1.1" stroke-dasharray="2.5,1.5"/>')
        p.append(_dot(sx(uv), yy + 2.6, 3.2 if hi else 2.6, fill=paper, stroke=ucol, sw=1.4))
        p.append(
            _text(
                x1 + 12,
                yy + 3.0,
                f"Base {_signed(bv, 2)}%  Unc. {_signed(uv, 2)}%",
                size=S_NOTE,
                fam=ss,
                fill=good if hi else ink,
                weight=bd if hi else None,
            )
        )

    # Bottom notes
    p.append(f'  <line x1="0" y1="274" x2="{W}" y2="274" stroke="{rule}" stroke-width="0.7"/>')
    p.append(_text(0, 288, "Full-head tie control:", size=S_NOTE, fam=ss, fill=ink, weight=bd))
    p.append(_text(98, 288, "stock 65k differs from the full head on 7 of 24 greedy prompts (49k wins all 7); 49k differs on 2.", size=S_NOTE, fam=ss, fill=muted))
    mf = _mono(themed)
    p.append(
        _rich(
            0,
            300,
            [
                (f"Interleaved pooled: +0.038 accepted tokens per round, {MINUS}0.164 ms per round; same-build nulls {_signed(aa_s, 3)}% and {_signed(aa_e, 3)}%.", ss, ""),
                ("chat_tcp", mf, "", 2.5),
                ("position 164 is a 0.122 ULP averaged near-tie.", ss, "", 2.5),
            ],
            size=S_NOTE,
            fill=muted,
            italic=True,
        )
    )

    return svg_wrap(
        W,
        H,
        "\n".join(p),
        title="Paired GPU throughput change for the empirical 49k shortlist against the stock 65k shortlist",
        desc="Forest plot of paired decode throughput change. Interleaved runs give +1.74% (95% interval +1.37% to +2.11%) and branch ABBA gives +1.735% (+1.17% to +2.30%). Open chat at T=1 gains +5.37% on Base and +3.85% on Uncensored. The same-table null sits near +0.09% and spans zero.",
    )


def main() -> None:
    paths = [EXP12A_SUM, EXP12B_SUM, EXP12B_VFC, EXP13A_EU, EXP14_BASE, EXP14_R3, EXP15F_OFF, EXP15F_PAIRED]
    for p in paths:
        if not p.is_file():
            print(f"ERROR: Missing required JSON: {p}", file=sys.stderr)
            sys.exit(1)

    e12a = json.loads(EXP12A_SUM.read_text(encoding="utf-8"))
    e12b = json.loads(EXP12B_SUM.read_text(encoding="utf-8"))
    e12b_vfc = json.loads(EXP12B_VFC.read_text(encoding="utf-8"))
    e13_eu = json.loads(EXP13A_EU.read_text(encoding="utf-8"))
    e14_base = json.loads(EXP14_BASE.read_text(encoding="utf-8"))
    e14_r3 = json.loads(EXP14_R3.read_text(encoding="utf-8"))
    e15_off = json.loads(EXP15F_OFF.read_text(encoding="utf-8"))
    e15_paired = json.loads(EXP15F_PAIRED.read_text(encoding="utf-8"))

    print(f"Generating 4 Part III Tufte figures into {OUT_DIR} ...")
    save_pair(
        "part3-fig1-exp12-15-spine",
        build_part3_fig1_spine,
        e12a, e12b, e12b_vfc, e13_eu, e14_base, e14_r3, e15_off, e15_paired,
    )
    save_pair("part3-fig2-verify-and-union", build_part3_fig2_verify_union, e12b, e12b_vfc, e13_eu)
    save_pair("part3-fig3-distill-vs-shortlist", build_part3_fig3_distill_shortlist, e14_r3, e15_off)
    save_pair("part3-fig4-shortlist-paired-tps", build_part3_fig4_shortlist_tps, e15_paired)
    print("Done.")


if __name__ == "__main__":
    # The original layouts remain available to import for historical comparisons.
    # Route direct invocation through the same evidence checks as the manuscripts.
    from pathlib import Path
    import subprocess
    import sys

    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "publish.py"), "figures"], check=True)
