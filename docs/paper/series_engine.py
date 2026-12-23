"""Reusable multi-series publication engine backed by Next Chapter (Horizon + Riso).

Zero external dependencies beyond Python stdlib and the local Next Chapter / Poppler /
librsvg CLI tools. Designed for N series and N parts without hardcoding paper counts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import html as html_lib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

TPS_ROOT = Path(__file__).resolve().parents[2]
NEXT_CHAPTER = Path("/Users/shriramsunder/Projects/next-chapter")
NEXT_CHAPTER_PYTHON = NEXT_CHAPTER / ".venv/bin/python"
NEXT_CHAPTER_LINT = NEXT_CHAPTER / ".venv/bin/next-chapter-lint"
NEXT_CHAPTER_BUILD = NEXT_CHAPTER / ".venv/bin/next-chapter-build"
NEXT_CHAPTER_HTML = NEXT_CHAPTER / ".venv/bin/next-chapter-html"
CHECK_PDF_FLOW = NEXT_CHAPTER / "scripts/check_pdf_flow.py"
FONT_DIR = NEXT_CHAPTER / "pandoc/fonts"

# Two-Ink Riso + Horizon tokens matching shriramsunder-site and Next Chapter.
PRINT_HEX = {
    "paper": "#F8F4E9",
    "ink": "#352541",
    "muted": "#544562",
    "teal": "#245A48",
    "crimson": "#9C4723",
    "rule": "#D6CEBE",
    "tint": "#EFE9D8",
}

CSS_VARS = {
    "paper": "var(--fig-paper, #F8F4E9)",
    "ink": "var(--fig-ink, #352541)",
    "muted": "var(--fig-muted, #544562)",
    "teal": "var(--fig-teal, #245A48)",
    "crimson": "var(--fig-crimson, #9C4723)",
    "rule": "var(--fig-rule, #D6CEBE)",
    "tint": "var(--fig-tint, #EFE9D8)",
}

# Web SVGs strictly use two font roles (Instrument Sans + JetBrains Mono) to pass
# shriramsunder-site's font-role contract. PDF SVGs use bundled Next Chapter faces.
FONT_SANS_WEB = "'Instrument Sans', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO_WEB = "'JetBrains Mono', 'SFMono-Regular', Menlo, monospace"
FONT_SANS_PDF = "'Libertinus Sans', sans-serif"
FONT_MONO_PDF = "'JetBrains Mono', 'Libertinus Serif', monospace"

PRIVACY_PATTERNS = (
    (re.compile(r"/Users/"), "machine path (/Users/)"),
    (re.compile(r"\bdubai\b", re.IGNORECASE), "location (dubai)"),
    (re.compile(r"\bvancouver\b", re.IGNORECASE), "location (vancouver)"),
    (re.compile(r"\btel:", re.IGNORECASE), "tel: URI"),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def digest_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def pct(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}%".replace("-", "−")


def fmt_signed(x: float, digits: int = 4) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def fmt_num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace("-", "−")


def load_source(
    root: Path,
    rel_or_glob: str,
    selector: str,
    registry: dict[str, dict[str, str]],
) -> Any:
    """Resolve one file under root, register its repo-relative SHA-256, and parse it."""
    matches = sorted(p.resolve() for p in root.glob(rel_or_glob))
    require(len(matches) == 1, f"expected 1 file for {rel_or_glob}, found {len(matches)}")
    path = matches[0]
    rel = str(path.relative_to(TPS_ROOT))
    registry[rel] = {"sha256": digest(path), "fields": selector}
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return path.read_text(encoding="utf-8")


def _color(token: str, themed: bool) -> str:
    return CSS_VARS[token] if themed else PRINT_HEX[token]


def _pin_mono_weight(svg: str) -> str:
    """Pin JetBrains Mono PDF runs to 400 because only Regular is bundled."""

    def fix(match: re.Match[str]) -> str:
        tag = match.group(0)
        if "JetBrains Mono" in tag:
            tag = re.sub(r'font-weight="(?:[5-9]00|bold)"', 'font-weight="400"', tag)
        return tag

    return re.sub(r"<(?:text|tspan)\b[^>]*>", fix, svg)


def _svg_wrap(width: float, height: float, body: str, *, title: str, desc: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{html_lib.escape(title, quote=True)}">\n'
        f"  <title>{html_lib.escape(title, quote=True)}</title>\n"
        f"  <desc>{html_lib.escape(desc, quote=True)}</desc>\n"
        f"{body}\n"
        f"</svg>\n"
    )


def _axis_domain(chart: dict[str, Any]) -> tuple[float, float, float]:
    ref = float(chart.get("ref", 0.0))
    vals = [float(x) for row in chart["data"] for x in row] + [ref]
    for ci in chart.get("ci") or []:
        vals.extend([float(ci[0]), float(ci[1])])
    if "domain" in chart:
        lo, hi = float(chart["domain"][0]), float(chart["domain"][1])
    else:
        lo, hi = min(vals + [0.0]), max(vals)
        pad = (hi - lo) * 0.04 if hi > lo else 1.0
        lo = min(lo, 0.0) if (ref == 0 and min(vals) >= 0) or min(vals) == 0 else lo - pad
        if min(vals) >= 0 and lo < 0:
            lo = 0.0
        hi = hi + pad
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, ref


def _axis_bounds(chart: dict[str, Any], left_x: float = 158.0, right_x: float | None = None):
    lo, hi, ref = _axis_domain(chart)
    heads = chart["first"]
    if right_x is None:
        right_x = 398.0 if len(heads) == 1 else 326.0
        if len(heads) > 1 and max(len(h) for h in heads) >= 7:
            right_x -= 8.0

    def scale(x: float) -> float:
        return round(left_x + (float(x) - lo) * (right_x - left_x) / (hi - lo), 2)

    marks: list[float] = []
    if "ticks" in chart:
        marks = [float(t) for t in chart["ticks"]]
    else:
        if scale(hi) - scale(ref) > 48:
            marks.append(hi)
        if scale(ref) - scale(lo) > 46:
            marks.append(lo)
    return scale, marks, ref


def _tick_label(value: float, fmt: str) -> str:
    if value == 0:
        return "0"
    if float(value).is_integer() and fmt in (".1f", ".2f", ".3f", ".4f", "+.1f", "+.2f", "+.3f", "+.4f"):
        s = f"{int(round(value)):+d}" if fmt.startswith("+") else f"{int(round(value))}"
        return s.replace("-", "−")
    s = format(value, fmt)
    if "." in s and fmt in (".2f", ".3f", ".4f", "+.2f", "+.3f", "+.4f"):
        s = s.rstrip("0").rstrip(".")
    return s.replace("-", "−")


def _draw_split_bar(chart: dict[str, Any], *, themed: bool) -> str:
    """Render a side-by-side dual-metric horizontal bar chart sharing one row spine."""
    sans = FONT_SANS_WEB if themed else FONT_SANS_PDF
    mono = FONT_MONO_WEB if themed else FONT_MONO_PDF
    labels: list[str] = chart["labels"]
    panels: list[dict[str, Any]] = chart["panels"]
    require(len(panels) == 2, "split_bar requires exactly 2 panels")

    items: list[str] = []

    def text(x: float, y: float, s: str, anchor: str = "start", tone: str = "ink", num: bool = False, head: bool = False) -> None:
        weight = 600 if head else 400
        size = 14 if (head and y < 24) else 13
        items.append(
            f'<text x="{x}" y="{y}" font-family="{mono if num else sans}" '
            f'font-size="{size}" fill="{_color(tone, themed)}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{html_lib.escape(s)}</text>'
        )

    def line(x: float, y: float, u: float, v: float, tone: str = "rule", width: float = 1.0, dash: str = "") -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        items.append(
            f'<path d="M{x} {y} L{u} {v}" stroke="{_color(tone, themed)}" stroke-width="{width}"{extra}/>'
        )

    def rect(x: float, y: float, w: float, h: float, tone: str, opacity: float = 0.92) -> None:
        if w <= 0:
            return
        items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 1.0):.2f}" height="{h:.2f}" '
            f'rx="1.2" fill="{_color(tone, themed)}" fill-opacity="{opacity:.2f}"/>'
        )

    W = 640
    left_label_w = float(chart.get("left_x", 122.0))
    divider_x = float(chart.get("divider_x", 376.0))
    pitch = int(chart.get("pdf_pitch", 34 if len(labels) <= 4 else 28)) if not themed else 36
    header_y = 66
    end = header_y + 2 + len(labels) * pitch

    text(3, 17, chart["title"], head=True)
    line(3, 27, W - 3, 27, "rule", 0.75)
    line(divider_x, 27, divider_x, end, "rule", 0.75)
    line(3, header_y, W - 3, header_y, "rule", 1.0)

    panel_specs = [
        (left_label_w, divider_x - 14.0),
        (divider_x + 14.0, W - 8.0),
    ]
    desc_parts: list[str] = [f"{lbl}:" for lbl in labels]

    for p_idx, (panel, (px0, px1)) in enumerate(zip(panels, panel_specs)):
        heads: list[str] = panel["first"]
        fmt: str = panel["fmt"]
        pdata: list[list[float]] = panel["data"]
        focal_idx: int = int(panel.get("focal_idx", len(heads) - 1))
        row_tones: list[str] = panel.get("row_tones") or []
        cell_tones: list[list[str]] = panel.get("cell_tones") or []
        val_col_w = float(panel.get("val_w", 55.0))
        num_cols = len(heads)
        if num_cols == 1:
            cols = [px1]
            track_end = px1 - val_col_w - 8.0
        else:
            cols = [px1 - val_col_w, px1]
            track_end = px1 - 2 * val_col_w - 8.0

        text(px0, 42, panel["title"], "start", "ink", head=True)
        for j, (pos, h) in enumerate(zip(cols, heads)):
            tone = "teal" if j == focal_idx else "ink"
            text(pos, 59, h, "end", tone, head=True)

        scale, marks, ref = _axis_bounds(panel, left_x=px0, right_x=track_end)
        start = scale(ref)
        line(start, header_y, start, end, "muted", 1.0, "3,2" if panel.get("ref_dashed") else "")
        ref_label = str(panel.get("ref_label", _tick_label(ref, fmt) if ref != 0 else "0"))
        ref_is_num = bool(re.fullmatch(r"[−+\-]?[\d.,]+%?", ref_label))
        text(start, 59, ref_label, "middle", "muted", num=ref_is_num)
        for mark in marks:
            mx = scale(mark)
            if abs(mx - start) < 28 or mx < px0 + 4 or mx > track_end + 8:
                continue
            text(mx, 59, _tick_label(mark, fmt), "middle", "muted", num=True)

        def fmt_val(z: float) -> str:
            return format(z, fmt).replace("-", "−")

        for i, row in enumerate(pdata):
            y = header_y + 2 + pitch // 2 + i * pitch
            r_tone = row_tones[i] if i < len(row_tones) else ""
            if p_idx == 0:
                if chart.get("sep_before") == i:
                    line(3, y - pitch // 2, W - 3, y - pitch // 2, "rule", 0.75)
                text(3, y + 4, labels[i], "start", "ink")
            bits = []
            for j, (pos, val) in enumerate(zip(cols, row)):
                x = scale(val)
                bx0, bx1 = min(start, x), max(start, x)
                c_tone = cell_tones[i][j] if (i < len(cell_tones) and j < len(cell_tones[i])) else ""
                is_focal = (j == focal_idx)
                if num_cols == 1:
                    bar_h = 11.0
                    by = y - bar_h / 2
                    if c_tone:
                        tone = c_tone
                        op = 0.90
                    elif r_tone:
                        tone = r_tone
                        op = 0.62 if r_tone == "ink" else 0.90
                    elif panel.get("muted_single"):
                        tone = "ink"
                        op = 0.62
                    else:
                        tone = "crimson" if val < ref else "teal"
                        op = 0.88
                    txt_tone = tone
                else:
                    bar_h = 8.0
                    by = (y - 9.5) if j == 0 else (y + 1.5)
                    if c_tone:
                        tone = c_tone
                        op = 0.92
                        txt_tone = c_tone
                    elif val < ref and ref == 0:
                        tone = "crimson"
                        op = 0.90 if is_focal else 0.44
                        txt_tone = "crimson"
                    else:
                        tone = "teal" if is_focal else "ink"
                        op = 0.92 if is_focal else 0.38
                        txt_tone = "teal" if is_focal else "ink"
                rect(bx0, by, bx1 - bx0, bar_h, tone, op)
                text(pos, y + 4, fmt_val(val), "end", txt_tone, num=True)
                bits.append(f"{heads[j]} {fmt_val(val)}")
            desc_parts[i] += f" {panel['title']} ({', '.join(bits)})"

    line(3, end, W - 3, end, "rule", 1.0)
    detail = ". ".join(desc_parts) + "."
    return _svg_wrap(W, end + 2, "\n".join(items), title=f"{chart['title']}. {detail}", desc=detail)


def _clean_scale(value: float) -> str:
    if value == 0:
        return "0"
    if float(value).is_integer():
        return str(int(round(value))).replace("-", "−")
    return f"{value:.2f}".rstrip("0").rstrip(".").replace("-", "−")


def _draw_scatter_climb(chart: dict[str, Any], *, themed: bool) -> str:
    """Render a 2-panel 2D speed-vs-round-time scatter with exact (ms, tps) geometry."""
    sans = FONT_SANS_WEB if themed else FONT_SANS_PDF
    mono = FONT_MONO_WEB if themed else FONT_MONO_PDF
    W, H = 640, 276
    items: list[str] = []

    # Strictly 3 uniform font sizes across the entire figure: 14 (title), 13 (subtitle), 12 (all labels/ticks).
    def text(x: float, y: float, s: str, anchor: str = "start", tone: str = "ink", num: bool = False, head: bool = False, sub: bool = False) -> None:
        weight = 600 if (head or sub) else 400
        sz = 14 if head else (13 if sub else 12)
        items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{mono if num else sans}" '
            f'font-size="{sz}" fill="{_color(tone, themed)}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{html_lib.escape(s)}</text>'
        )

    def line(x: float, y: float, u: float, v: float, tone: str = "rule", width: float = 1.0, dash: str = "", opacity: float = 1.0) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        op_attr = f' stroke-opacity="{opacity:.2f}"' if opacity < 1.0 else ""
        items.append(
            f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{_color(tone, themed)}" '
            f'stroke-width="{width}" fill="none"{extra}{op_attr}/>'
        )

    def rect_outline(x: float, y: float, w: float, h: float, tone: str = "muted", dash: str = "2,2") -> None:
        items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="none" stroke="{_color(tone, themed)}" stroke-width="0.9" stroke-dasharray="{dash}"/>'
        )

    def dot(x: float, y: float, r: float, tone: str, hollow: bool = False) -> None:
        if hollow:
            items.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.1f}" '
                f'fill="{_color("paper", themed)}" stroke="{_color(tone, themed)}" stroke-width="1.6"/>'
            )
        else:
            items.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.1f}" fill="{_color(tone, themed)}"/>'
            )

    text(3, 17, chart["title"], head=True)
    line(3, 27, W - 3, 27, "rule", 0.75)

    points: dict[str, dict[str, Any]] = {p["id"]: p for p in chart["points"]}
    desc_parts = [f"{p['label']} {p['ms']:.2f} ms, {p['tps']:.2f} tok/s" for p in chart["points"]]

    for panel in chart["panels"]:
        px0, px1 = float(panel["px"][0]), float(panel["px"][1])
        py0, py1 = float(panel["py"][0]), float(panel["py"][1])
        x0, x1 = float(panel["x_domain"][0]), float(panel["x_domain"][1])
        y0, y1 = float(panel["y_domain"][0]), float(panel["y_domain"][1])

        def sx(v: float) -> float:
            return px0 + (v - x0) * (px1 - px0) / (x1 - x0)

        def sy(v: float) -> float:
            return py1 - (v - y0) * (py1 - py0) / (y1 - y0)

        text(px0, 44, panel["subtitle"], "start", "ink", sub=True)
        line(px0, py1, px1, py1, "rule", 1.0)
        line(px0, py0, px0, py1, "rule", 1.0)

        for tx in panel["x_ticks"]:
            xx = sx(float(tx))
            line(xx, py1, xx, py1 + 4, "muted", 0.8)
            text(xx, py1 + 16, _clean_scale(float(tx)), "middle", "muted", num=True)
        for ty in panel["y_ticks"]:
            yy = sy(float(ty))
            line(px0 - 4, yy, px0, yy, "muted", 0.8)
            text(px0 - 7, yy + 4, _clean_scale(float(ty)), "end", "muted", num=True)

        text((px0 + px1) / 2, py1 + 33, panel.get("x_label", "Time per greedy round (ms)"), "middle", "muted")
        if panel.get("y_label"):
            text(px0 - 4, py0 - 7, panel["y_label"], "end", "muted")

        for h_spec in panel.get("h_lines", []):
            h_val = float(h_spec["value"])
            hy = sy(h_val)
            tone = h_spec.get("tone", "teal")
            line(px0, hy, px1, hy, tone, 1.2, "4,3", 0.95)
            text(sx(float(h_spec["lx"])), sy(float(h_spec["ly"])), h_spec["label"], h_spec.get("anchor", "start"), tone, num=True)
            # Automated geometric invariant: plotted Y position must agree strictly with h_val.
            for p_spec in panel["plot_points"]:
                pt = points[p_spec["id"]]
                if abs(pt["tps"] - h_val) > 1e-9:
                    require(
                        (pt["tps"] > h_val) == (sy(pt["tps"]) < hy),
                        f"scatter_climb geometric invariant failed for {pt['id']} vs {h_val}",
                    )

        if "zoom_box" in panel:
            zb = panel["zoom_box"]
            zx0, zx1 = sx(float(zb["x"][0])), sx(float(zb["x"][1]))
            zy0, zy1 = sy(float(zb["y"][1])), sy(float(zb["y"][0]))
            rect_outline(zx0, zy0, zx1 - zx0, zy1 - zy0, "muted", "2,2")
            text(zx0, zy0 - 5, "Zoom →", "start", "muted")

        for path_spec in panel.get("paths", []):
            ids = path_spec["ids"]
            tone = path_spec.get("tone", "muted")
            dash = path_spec.get("dash", "")
            width = float(path_spec.get("width", 1.2))
            for a_id, b_id in zip(ids, ids[1:]):
                pa, pb = points[a_id], points[b_id]
                line(sx(pa["ms"]), sy(pa["tps"]), sx(pb["ms"]), sy(pb["tps"]), tone, width, dash, 0.85)

        for p_spec in panel["plot_points"]:
            pt = points[p_spec["id"]]
            cx, cy = sx(pt["ms"]), sy(pt["tps"])
            tone = p_spec.get("tone", "ink")
            r = float(p_spec.get("r", 3.3))
            dot(cx, cy, r, tone, hollow=bool(p_spec.get("hollow", False)))
            if p_spec.get("text"):
                dx, dy = float(p_spec.get("dx", 6)), float(p_spec.get("dy", 4))
                anc = p_spec.get("anchor", "start")
                txt_lines = str(p_spec["text"]).split("\n")
                for li, tline in enumerate(txt_lines):
                    ly = cy + dy + li * 14
                    parts = tline.split("|")
                    if len(parts) == 2:
                        # Use non-breaking spaces inside <tspan> so rsvg-convert never collapses middot spacing.
                        left_txt = parts[0].replace(" ", "\u00a0")
                        items.append(
                            f'<text x="{cx + dx:.2f}" y="{ly:.2f}" text-anchor="{anc}" font-size="12" '
                            f'fill="{_color(tone, themed)}" xml:space="preserve">'
                            f'<tspan font-family="{sans}" font-weight="{600 if tone == "teal" else 400}">{html_lib.escape(left_txt)}</tspan>'
                            f'<tspan font-family="{mono}" font-weight="400">{html_lib.escape(parts[1])}</tspan>'
                            f"</text>"
                        )
                    else:
                        text(cx + dx, ly, tline, anc, tone, num=bool(re.fullmatch(r"[\d.,]+", tline.strip())))

    line(3, H - 2, W - 3, H - 2, "rule", 1.0)
    detail = ". ".join(desc_parts) + "."
    return _svg_wrap(W, H, "\n".join(items), title=f"{chart['title']}. {detail}", desc=detail)


def draw_chart(chart: dict[str, Any], *, themed: bool) -> str:
    """Render a strict 2-font Tufte chart (bar, split_bar, scatter_climb, or diverging CI) as SVG."""
    kind = chart.get("kind", "bar")
    if kind == "split_bar":
        return _draw_split_bar(chart, themed=themed)
    if kind in ("scatter_climb", "roofline"):
        return _draw_scatter_climb(chart, themed=themed)

    sans = FONT_SANS_WEB if themed else FONT_SANS_PDF
    mono = FONT_MONO_WEB if themed else FONT_MONO_PDF
    labels: list[str] = chart["labels"]
    data: list[list[float]] = chart["data"]
    heads: list[str] = chart["first"]
    fmt: str = chart["fmt"]
    row_tones: list[str] = chart.get("row_tones") or []
    cell_tones: list[list[str]] = chart.get("cell_tones") or []
    focal_idx: int = int(chart.get("focal_idx", len(heads) - 1))
    cis: list[list[float]] = chart.get("ci") or []

    items: list[str] = []

    def text(x: float, y: float, s: str, anchor: str = "start", tone: str = "ink", num: bool = False, head: bool = False) -> None:
        weight = 600 if head else 400
        size = 14 if head else 13
        items.append(
            f'<text x="{x}" y="{y}" font-family="{mono if num else sans}" '
            f'font-size="{size}" fill="{_color(tone, themed)}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{html_lib.escape(s)}</text>'
        )

    def line(x: float, y: float, u: float, v: float, tone: str = "rule", width: float = 1.0, dash: str = "") -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        items.append(
            f'<path d="M{x} {y} L{u} {v}" stroke="{_color(tone, themed)}" stroke-width="{width}"{extra}/>'
        )

    def rect(x: float, y: float, w: float, h: float, tone: str, opacity: float = 0.92) -> None:
        if w <= 0:
            return
        items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 1.0):.2f}" height="{h:.2f}" '
            f'rx="1.2" fill="{_color(tone, themed)}" fill-opacity="{opacity:.2f}"/>'
        )

    def fmt_val(z: float) -> str:
        return format(z, fmt).replace("-", "−")

    text(3, 17, chart["title"], head=True)
    left_x = float(chart.get("left_x", 158.0))
    if kind == "diverging":
        right_x = float(chart.get("right_x", 365.0))
        cols = [491.0]
        text(491.0, 39, heads[0], "end", "ink", head=True)
    else:
        right_x = float(chart.get("right_x", 398.0 if len(heads) == 1 else 326.0))
        if len(heads) > 1 and max(len(h) for h in heads) >= 7:
            right_x -= 8.0
        cols = [491.0] if len(heads) == 1 else [408.0, 491.0]
        for j, (pos, h) in enumerate(zip(cols, heads)):
            tone = "teal" if j == focal_idx else "ink"
            text(pos, 39, h, "end", tone, head=True)

    scale, marks, ref = _axis_bounds(chart, left_x=left_x, right_x=right_x)
    lo_val, _, _ = _axis_domain(chart)
    start = scale(ref)
    has_neg = lo_val < 0 and ref == 0
    is_ref_threshold = ref > 0
    bar_origin = scale(0.0) if (kind == "bar" and is_ref_threshold and lo_val <= 0) else start
    pitch = int(chart.get("pdf_pitch", 24 if len(labels) >= 6 else 30)) if not themed else 32
    end = 47 + len(labels) * pitch

    line(3, 46, 493, 46, "rule", 1.0)
    if kind == "bar" and is_ref_threshold and lo_val <= 0:
        line(bar_origin, 46, bar_origin, end, "muted", 1.0)
        text(bar_origin, 39, "0", "middle", "muted", num=True)
        line(start, 46, start, end, "muted", 1.0, "3,2")
        ref_label = str(chart.get("ref_label", _tick_label(ref, fmt)))
        ref_is_num = bool(re.fullmatch(r"[−+\-]?[\d.,]+%?", ref_label))
        text(start, 39, ref_label, "middle", "muted", num=ref_is_num)
    else:
        line(start, 46, start, end, "muted", 1.0, "3,2" if chart.get("ref_dashed") else "")
        ref_label = str(chart.get("ref_label", _tick_label(ref, fmt) if ref != 0 else "0"))
        ref_is_num = bool(re.fullmatch(r"[−+\-]?[\d.,]+%?", ref_label))
        text(start, 39, ref_label, "middle", "muted", num=ref_is_num)
    for mark in marks:
        mx = scale(mark)
        if abs(mx - start) < 26 or (is_ref_threshold and abs(mx - bar_origin) < 26):
            continue
        text(mx, 39, _tick_label(mark, fmt), "middle", "muted", num=True)

    desc_parts: list[str] = []
    for i, (label, row) in enumerate(zip(labels, data)):
        y = 47 + pitch // 2 + i * pitch
        row_tone = row_tones[i] if i < len(row_tones) else ""
        label_tone = "crimson" if row_tone == "crimson" else "ink"
        if chart.get("sep_before") == i:
            line(3, y - pitch // 2, 493, y - pitch // 2, "rule", 0.75)
        text(3, y + 4, label, "start", label_tone)

        if kind == "diverging":
            val = float(row[0])
            tone = row_tone or ("teal" if val <= ref else "ink")
            x = scale(val)
            if i < len(cis):
                lo_x, hi_x = scale(float(cis[i][0])), scale(float(cis[i][1]))
                line(lo_x, y, hi_x, y, tone, 1.4)
                line(lo_x, y - 3.5, lo_x, y + 3.5, tone, 1.2)
                line(hi_x, y - 3.5, hi_x, y + 3.5, tone, 1.2)
                desc_parts.append(
                    f"{label}: {heads[0]} {fmt_val(val)} (95% CI {fmt_val(float(cis[i][0]))} to {fmt_val(float(cis[i][1]))})"
                )
            else:
                line(start, y, x, y, tone, 1.3)
                desc_parts.append(f"{label}: {heads[0]} {fmt_val(val)}")
            items.append(
                f'<circle cx="{x}" cy="{y}" r="3.1" fill="{_color(tone, themed)}"/>'
            )
            text(491.0, y + 4, fmt_val(val), "end", tone, num=True)
        else:
            desc_parts.append(
                label + ": " + ", ".join(h + " " + fmt_val(v) for h, v in zip(heads, row))
            )
            for j, (pos, val) in enumerate(zip(cols, row)):
                is_focal = (j == focal_idx)
                c_tone = cell_tones[i][j] if (i < len(cell_tones) and j < len(cell_tones[i])) else ""
                x = scale(val)
                bx0, bx1 = min(bar_origin, x), max(bar_origin, x)
                if len(row) == 1:
                    bar_h = 11.0
                    by = y - bar_h / 2
                    if c_tone:
                        tone = c_tone
                    elif has_neg:
                        tone = "crimson" if val < 0 else "teal"
                    else:
                        tone = row_tone or "teal"
                    op = 0.90
                    txt_tone = tone
                else:
                    bar_h = 8.0
                    by = (y - 9.5) if j == 0 else (y + 1.5)
                    if c_tone:
                        tone = c_tone
                        op = 0.92
                        txt_tone = c_tone
                    elif has_neg and val < 0:
                        tone = "crimson"
                        op = 0.92 if is_focal else 0.44
                        txt_tone = "crimson"
                    else:
                        tone = row_tone if (row_tone and is_focal) else ("teal" if is_focal else "ink")
                        op = 0.92 if is_focal else 0.38
                        txt_tone = "teal" if (is_focal and not row_tone) else (row_tone or "ink")
                rect(bx0, by, bx1 - bx0, bar_h, tone, op)
                text(pos, y + 4, fmt_val(val), "end", txt_tone, num=True)

    if kind == "bar" and is_ref_threshold and lo_val <= 0:
        line(start, 46, start, end, "paper", 1.2, "3,2")
        line(start, 46, start, end, "muted", 0.9, "3,2")

    limit_val = chart.get("limit")
    limit_label = str(chart.get("limit_label", "")) if limit_val is not None else ""
    if kind == "diverging" and limit_val is not None:
        lx = scale(float(limit_val))
        line(lx, 46, lx, end, "crimson", 1.0, "3,2")
        if limit_label:
            label_x = min(max(lx, 36.0), 460.0)
            text(label_x, end + 13, limit_label, "middle", "crimson", num=False)

    line(3, end, 493, end, "rule", 1.0)
    detail = ". ".join(desc_parts) + (f". Limit: {limit_label}." if limit_label else ".")
    svg_h = end + (18 if (kind == "diverging" and limit_label) else 2)
    return _svg_wrap(496, svg_h, "\n".join(items), title=f"{chart['title']}. {detail}", desc=detail)


def _rsvg_env(tmp_dir: Path) -> tuple[dict[str, str], Path]:
    env = os.environ.copy()
    fc_path = tmp_dir / ".rsvg-fonts.conf"
    fc_path.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n'
        "<fontconfig>\n"
        '  <include ignore_missing="yes">/opt/homebrew/etc/fonts/fonts.conf</include>\n'
        f"  <dir>{FONT_DIR}</dir>\n"
        "</fontconfig>\n",
        encoding="utf-8",
    )
    env["FONTCONFIG_FILE"] = str(fc_path)
    env["PANGOCAIRO_BACKEND"] = "fc"
    return env, fc_path


def save_figure_pair(out_dir: Path, name: str, chart: dict[str, Any]) -> tuple[Path, Path]:
    """Write CSS-themed web SVG and font-embedded vector PDF via rsvg-convert."""
    out_dir.mkdir(parents=True, exist_ok=True)
    web_svg = draw_chart(chart, themed=True)
    pdf_svg = _pin_mono_weight(draw_chart(chart, themed=False))

    web_path = out_dir / f"{name}.svg"
    tmp_svg = out_dir / f".{name}-pdf.svg"
    pdf_path = out_dir / f"{name}.pdf"

    web_path.write_text(web_svg, encoding="utf-8")
    tmp_svg.write_text(pdf_svg, encoding="utf-8")
    env, fc_path = _rsvg_env(out_dir)
    try:
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(tmp_svg)],
            check=True,
            env=env,
        )
    finally:
        tmp_svg.unlink(missing_ok=True)
        fc_path.unlink(missing_ok=True)
    return web_path, pdf_path


def _panel_figure_data(panel: dict[str, Any], labels: list[str], row_heading: str) -> str:
    heads = panel["first"]
    focal_idx = int(panel.get("focal_idx", len(heads) - 1))
    row_tones = panel.get("row_tones") or []
    cell_tones = panel.get("cell_tones") or []
    lo, hi, ref = _axis_domain(panel)
    span = hi - lo
    origin = 100.0 * (ref - lo) / span
    zero_origin = 100.0 * (0.0 - lo) / span if (ref > 0 and lo <= 0) else origin
    head_spans = [
        f'<span class="{"is-focal" if j == focal_idx else "is-muted"}">{html_lib.escape(h)}</span>'
        for j, h in enumerate(heads)
    ]
    rows = [f"<span>{html_lib.escape(row_heading)}</span>" + "".join(head_spans)]
    for i, (label, values) in enumerate(zip(labels, panel["data"])):
        r_tone = row_tones[i] if i < len(row_tones) else ""
        formatted = [format(v, panel["fmt"]).replace("-", "−") for v in values]
        val_spans = []
        bars = []
        for j, (value, x_str) in enumerate(zip(values, formatted)):
            x = 100.0 * (float(value) - lo) / span
            base = zero_origin if (ref > 0 and lo <= 0) else origin
            c_tone = cell_tones[i][j] if (i < len(cell_tones) and j < len(cell_tones[i])) else ""
            is_focal = (j == focal_idx)
            if c_tone == "crimson" or (not c_tone and len(values) == 1 and r_tone == "crimson") or (not c_tone and x < origin and ref == 0):
                tone_cls = "is-crimson"
            elif len(values) == 1 and r_tone == "ink":
                tone_cls = "is-muted"
            elif is_focal or (len(values) == 1 and r_tone == "teal"):
                tone_cls = "is-focal"
            else:
                tone_cls = "is-muted"
            val_spans.append(f'<span class="{tone_cls}">{x_str}</span>')
            neg_cls = "negative " if x < origin else ""
            bars.append(
                f'<i style="left:{min(base, x):.3f}%;width:{abs(x - base):.3f}%" class="{neg_cls}{tone_cls}"></i>'
            )
        rows.append(
            f"<span>{html_lib.escape(label)}</span>"
            + "".join(val_spans)
            + f'<b class="measure-line" aria-hidden="true" style="--ref:{origin:.3f}%">{"".join(bars)}</b>'
        )
    if ref == 100:
        scale_label = "Target 100 tok/s"
    elif ref > 0:
        scale_label = f"Ref {panel.get('ref_label', ref)}"
    elif lo < 0 or panel.get("kind") == "diverging":
        scale_label = "Zero"
    else:
        scale_label = ""
    limits = f"{_clean_scale(lo)} to {_clean_scale(hi)}"
    scale_text = f"{html_lib.escape(scale_label)} · scale {limits}" if scale_label else f"Scale {limits}"
    return (
        f'<small class="panel-label">{html_lib.escape(panel["title"])}</small>'
        f'<small class="scale-label">{scale_text}</small>'
        + "".join(f"<div>{line}</div>" for line in rows)
    )


def small_chart_html(chart: dict[str, Any], row_heading: str = "Label") -> str:
    """Emit the compact mobile .figure-data fallback matching shriramsunder-site."""
    kind = chart.get("kind", "bar")
    mode_cls = "figure-data figure-data--bar" if kind in ("bar", "split_bar", "scatter_climb", "roofline") else "figure-data"
    if kind in ("scatter_climb", "roofline"):
        pts = chart["points"]
        hi = max(140.0, max(float(p["tps"]) for p in pts) * 1.05)
        origin = 100.0 * 100.0 / hi
        rows = [f'<span>{html_lib.escape(row_heading)}</span><span class="is-muted">ms/rnd</span><span class="is-focal">tok/s</span>']
        for p in pts:
            x = 100.0 * float(p["tps"]) / hi
            tone_cls = "is-focal" if float(p["tps"]) >= 100 else "is-muted"
            rows.append(
                f"<span>{html_lib.escape(p['label'])}</span>"
                f'<span class="is-muted">{p["ms"]:.2f}</span>'
                f'<span class="{tone_cls}">{p["tps"]:.2f}</span>'
                f'<b class="measure-line" aria-hidden="true" style="--ref:{origin:.3f}%">'
                f'<i style="left:0%;width:{x:.3f}%" class="{tone_cls}"></i></b>'
            )
        return (
            f'<div class="{mode_cls}"><strong>{html_lib.escape(chart["title"])}</strong>'
            f'<small class="scale-label">Target 100 tok/s · scale 0 to {_clean_scale(hi)} tok/s</small>'
            + "".join(f"<div>{line}</div>" for line in rows)
            + "</div>"
        )
    if kind == "split_bar":
        inner = "".join(
            f'<section class="figure-data__panel">{_panel_figure_data(panel, chart["labels"], row_heading)}</section>'
            for panel in chart["panels"]
        )
        return f'<div class="{mode_cls}"><strong>{html_lib.escape(chart["title"])}</strong>{inner}</div>'
    heads = chart["first"]
    focal_idx = int(chart.get("focal_idx", len(heads) - 1))
    row_tones = chart.get("row_tones") or []
    cell_tones = chart.get("cell_tones") or []
    lo, hi, ref = _axis_domain(chart)
    span = hi - lo

    def scale(x: float) -> float:
        return 100.0 * (float(x) - lo) / span

    origin = scale(ref)
    if kind == "diverging" and chart.get("ci"):
        cis = chart["ci"]
        mode_cls = "figure-data figure-data--ci"
        rows = [
            f'<span>{html_lib.escape(row_heading)}</span>'
            f'<span class="is-muted">95% CI</span>'
            f'<span class="is-focal">{html_lib.escape(heads[0])}</span>'
        ]
        for i, (label, values) in enumerate(zip(chart["labels"], chart["data"])):
            val = float(values[0])
            r_tone = row_tones[i] if i < len(row_tones) else ""
            c_tone = cell_tones[i][0] if (i < len(cell_tones) and cell_tones[i]) else ""
            eff_tone = c_tone or r_tone
            if eff_tone == "crimson":
                tone_cls = "is-crimson"
            elif eff_tone == "teal":
                tone_cls = "is-focal"
            elif eff_tone == "ink":
                tone_cls = "is-muted"
            elif lo < 0 and ref == 0 and val < 0:
                tone_cls = "is-crimson"
            else:
                tone_cls = "is-focal"
            ci_lo, ci_hi = float(cis[i][0]), float(cis[i][1])
            lo_x, hi_x, x = scale(ci_lo), scale(ci_hi), scale(val)
            limit_mark = ""
            if chart.get("limit") is not None:
                lim_x = scale(float(chart["limit"]))
                limit_mark = f'<i class="ci-limit" style="left:{lim_x:.3f}%"></i>'
            x_str = format(val, chart["fmt"]).replace("-", "−")
            lo_s = format(ci_lo, chart["fmt"]).replace("-", "−")
            hi_s = format(ci_hi, chart["fmt"]).replace("-", "−")
            rows.append(
                f"<span>{html_lib.escape(label)}</span>"
                f'<span class="is-muted ci-range">[{lo_s}, {hi_s}]</span>'
                f'<span class="{tone_cls}">{x_str}</span>'
                f'<b class="measure-line measure-line--ci" aria-hidden="true" style="--ref:{origin:.3f}%">'
                f'{limit_mark}'
                f'<i class="ci-whisker {tone_cls}" style="left:{min(lo_x, hi_x):.3f}%;width:{abs(hi_x - lo_x):.3f}%"></i>'
                f'<i class="ci-dot {tone_cls}" style="left:{x:.3f}%"></i></b>'
            )
        limits = f"{_clean_scale(lo)} to {_clean_scale(hi)}"
        limit_suffix = f" · {html_lib.escape(str(chart['limit_label']))}" if chart.get("limit_label") else ""
        return (
            f'<div class="{mode_cls}"><strong>{html_lib.escape(chart["title"])}</strong>'
            f'<small class="scale-label">Zero · 95% CI{limit_suffix} · scale {limits}</small>'
            + "".join(f"<div>{line}</div>" for line in rows)
            + "</div>"
        )
    zero_origin = scale(0.0) if (kind == "bar" and ref > 0 and lo <= 0) else origin
    head_spans = [
        f'<span class="{"is-focal" if j == focal_idx else "is-muted"}">{html_lib.escape(h)}</span>'
        for j, h in enumerate(heads)
    ]
    rows = [f"<span>{html_lib.escape(row_heading)}</span>" + "".join(head_spans)]
    for i, (label, values) in enumerate(zip(chart["labels"], chart["data"])):
        r_tone = row_tones[i] if i < len(row_tones) else ""
        formatted = [format(v, chart["fmt"]).replace("-", "−") for v in values]
        val_spans = []
        bars = []
        for j, (value, x_str) in enumerate(zip(values, formatted)):
            x = scale(value)
            base = zero_origin if (kind == "bar" and ref > 0 and lo <= 0) else origin
            c_tone = cell_tones[i][j] if (i < len(cell_tones) and j < len(cell_tones[i])) else ""
            is_focal = (j == focal_idx)
            eff_tone = c_tone or (r_tone if len(values) == 1 else "")
            if eff_tone == "crimson":
                tone_cls = "is-crimson"
            elif eff_tone == "teal":
                tone_cls = "is-focal"
            elif eff_tone == "ink":
                tone_cls = "is-muted"
            elif lo < 0 and ref == 0 and float(value) < 0:
                tone_cls = "is-crimson"
            elif is_focal:
                tone_cls = "is-focal"
            else:
                tone_cls = "is-muted"
            val_spans.append(f'<span class="{tone_cls}">{x_str}</span>')
            neg_cls = "negative " if x < origin else ""
            bars.append(
                f'<i style="left:{min(base, x):.3f}%;width:{abs(x - base):.3f}%" class="{neg_cls}{tone_cls}"></i>'
            )
        rows.append(
            f"<span>{html_lib.escape(label)}</span>"
            + "".join(val_spans)
            + f'<b class="measure-line" aria-hidden="true" style="--ref:{origin:.3f}%">{"".join(bars)}</b>'
        )
    if ref == 100:
        scale_label = "Target 100 tok/s"
    elif ref > 0:
        scale_label = f"Ref {chart.get('ref_label', ref)}"
    elif lo < 0 or kind == "diverging":
        scale_label = "Zero"
    else:
        scale_label = ""
    limits = f"{_clean_scale(lo)} to {_clean_scale(hi)}"
    scale_text = f"{html_lib.escape(scale_label)} · scale {limits}" if scale_label else f"Scale {limits}"
    return (
        f'<div class="{mode_cls}"><strong>{html_lib.escape(chart["title"])}</strong>'
        f'<small class="scale-label">{scale_text}</small>'
        + "".join(f"<div>{line}</div>" for line in rows)
        + "</div>"
    )


def render_roadmap_toc(md_text: str) -> str:
    """Build the inline Tufte roadmap TOC matching Next Chapter PDF Page 1."""
    parts = md_text.split("---\n", 2)
    front = parts[1] if len(parts) >= 3 else ""
    body = parts[2] if len(parts) >= 3 else md_text
    intro_m = re.search(r'^contentsintro:\s*"(.*)"\s*$', front, re.M)
    intro = intro_m.group(1) if intro_m else ""
    items: list[str] = []
    sec_num = 0
    for m in re.finditer(r"^## (.+) \{#([\w-]+)([^}]*)\}\s*$", body, re.M):
        title, hid, attrs = m.groups()
        desc_m = re.search(r'desc="([^"]*)"', attrs)
        desc = desc_m.group(1) if desc_m else ""
        desc_html = f'<span class="essay-toc__desc">{html_lib.escape(desc)}</span>' if desc else ""
        if ".unnumbered" in attrs or hid == "appendix-b":
            items.append(
                f'<li class="essay-toc__item essay-toc__item--unnumbered">'
                f'<a href="#{hid}">{html_lib.escape(title)}</a>{desc_html}</li>'
            )
        else:
            sec_num += 1
            items.append(
                f'<li class="essay-toc__item">'
                f'<span class="essay-toc__num">{sec_num}</span>'
                f'<a href="#{hid}">{html_lib.escape(title)}</a>{desc_html}</li>'
            )
    if not items:
        return ""
    intro_html = f'<p class="essay-toc__intro">{html_lib.escape(intro)}</p>' if intro else ""
    return (
        '<nav class="essay-toc" id="roadmap-toc" aria-label="Contents">'
        '<p class="essay-toc__label">Contents</p>'
        f"{intro_html}"
        f'<ol class="essay-toc__list">{"".join(items)}</ol>'
        "</nav>"
    )


def check_aside_lengths(md_text: str, *, max_bytes: int = 280) -> None:
    """Fail if any margin note exceeds Next Chapter's 280 UTF-8 byte aside ceiling."""
    for match in re.finditer(r"\[((?:(?!\]\{\.aside\}).)+)\]\{\.aside\}", md_text):
        note = match.group(1)
        # Strip simple inline markdown formatting to measure rendered visible text.
        plain = re.sub(r"\*\*([^*]+)\*\*", r"\1", note)
        plain = re.sub(r"`([^`]+)`", r"\1", plain)
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
        plain = re.sub(r"\[([^\]]+)\]\{[^}]+\}", r"\1", plain)
        plain = plain.replace("*T*~0~", "T0").replace("*T*~1~", "T1")
        size = len(plain.encode("utf-8"))
        require(size <= max_bytes, f"margin note exceeds {max_bytes} UTF-8 bytes ({size}): {plain[:60]!r}")


def render_manuscript(
    template_path: Path,
    values: dict[str, Any],
    charts: dict[str, dict[str, Any]],
    figures_map: list[tuple[str, str]],
) -> str:
    """Resolve @{key}, @T0/@T1, @figure, and @break markers in a .md.in template."""
    raw = template_path.read_text(encoding="utf-8")

    def resolve_val(match: re.Match[str]) -> str:
        key = match.group(1)
        require(key in values, f"unknown placeholder @{{{key}}} in {template_path.name}")
        return str(values[key])

    text = re.sub(r"@\{(\w+)\}", resolve_val, raw)
    text = text.replace("@T0", "*T*~0~").replace("@T1", "*T*~1~")

    idx = 0

    def resolve_fig(match: re.Match[str]) -> str:
        nonlocal idx
        require(idx < len(figures_map), f"more @figure entries than configured ({len(figures_map)})")
        key, stem = figures_map[idx]
        idx += 1
        title = charts[key]["title"]
        caption = match.group(1)
        return f'![Figure {idx}. {caption}](figures/{stem}.pdf){{#fig-{stem} alt="{title}" layout="portrait" width="full"}}'

    text = re.sub(r"^@figure (.+)$", resolve_fig, text, flags=re.M)
    text = re.sub(r"^@break$", "::: {.pagebreak}\n:::", text, flags=re.M)
    require("@" not in text, f"unresolved '@' marker in {template_path.name}")
    require(idx == len(figures_map), f"expected {len(figures_map)} figures in {template_path.name}, found {idx}")
    check_aside_lengths(text)
    return text


def _build_env(writing_style: str | None, scene: str) -> dict[str, str]:
    env = os.environ.copy()
    if writing_style:
        env["NC_WRITING_STYLE"] = writing_style
        env["NC_WRITING_SCENE"] = scene
    else:
        env.pop("NC_WRITING_STYLE", None)
        env.pop("NC_WRITING_SCENE", None)
    return env


def _repair_and_check_pdf_worker(pdf_path: Path, expected_footer: str, evidence_url: str, contact_urls: list[str], *, check_only: bool) -> None:
    """Repair unnumbered PDF destinations, cover URI links, and check margins using PyMuPDF."""
    import fitz  # type: ignore

    def headings(doc):
        titles = [row[1] for row in doc.get_toc()]
        found = {}
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                bbox = block["bbox"]
                if not (55 < bbox[1] < 720):
                    continue
                spans = [s for line in block.get("lines", []) for s in line.get("spans", [])]
                if not spans:
                    continue
                max_size = max(s["size"] for s in spans)
                # Ignore Page-1 Table of Contents lines (11bp) and body/aside text; match H2 (24bp) and H3 (14.5bp).
                if max_size < 13.5:
                    continue
                raw = " ".join("".join(s["text"] for s in line.get("spans", [])) for line in block.get("lines", []))
                title = re.sub(r"^\d+\s+", "", " ".join(raw.split()))
                if title in titles and title not in found:
                    found[title] = (page.number, bbox[1] - 3)
        missing = set(titles) - set(found)
        require(not missing and bool(found), f"cannot match PDF headings: {missing}")
        return found

    def destinations(doc):
        for _, title, _, detail in doc.get_toc(False):
            key, name = doc.xref_get_key(detail["xref"], "A/D")
            if key == "string":
                yield title, name

    def running_title(page):
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                spans = line.get("spans") or []
                if spans and spans[0]["bbox"][1] < 55:
                    text = "".join(s["text"] for s in spans)
                    return {"bbox": line["bbox"], "text": text, "size": spans[0]["size"], "origin": spans[0]["origin"], "color": spans[0]["color"]}
        return None

    def repair(doc):
        targets = headings(doc)
        names = dict(destinations(doc))
        refs: dict[str, str] = {}
        for num in range(1, doc.xref_length()):
            if doc.xref_get_key(num, "Names")[0] == "array":
                refs.update(
                    re.findall(r"\(([^)]+)\)\s*(\d+) 0 R", doc.xref_get_key(num, "Names")[1])
                )
        resolved = doc.resolve_names()
        for title, (index, y) in targets.items():
            if title not in names:
                continue
            key = names[title]
            dest = resolved.get(key)
            is_special = title.startswith(("Technical glossary", "Appendix "))
            stale_dest = dest is not None and (
                dest["page"] != index
                or abs((doc[index].rect.height - dest["to"][1]) - y) > 20
            )
            if not (is_special or stale_dest):
                continue
            page = doc[index]
            ref_id = refs.get(key)
            if not ref_id:
                continue
            ref = int(ref_id)
            if "/XYZ" in doc.xref_object(ref):
                doc.update_object(ref, f"[{page.xref} 0 R /XYZ 72 {page.rect.height - y:.2f} null]")
            if title.startswith("Appendix "):
                header = running_title(page)
                if header is not None and header["text"] != title:
                    box = fitz.Rect(header["bbox"])
                    page.add_redact_annot(box, fill=False)
                    page.apply_redactions(images=0, graphics=0)
                    fontpath = subprocess.check_output(
                        ["kpsewhich", "LibertinusSans-Regular.otf"], text=True
                    ).strip()
                    face = fitz.Font(fontfile=fontpath)
                    size = header["size"]
                    page.insert_text(
                        (box.x1 - face.text_length(title, fontsize=size), header["origin"][1]),
                        title,
                        fontname="RunningHead",
                        fontfile=fontpath,
                        fontsize=size,
                        color=fitz.sRGB_to_pdf(header["color"]),
                    )
        cover = doc[0]
        for address in contact_urls:
            hits = cover.search_for(address)
            if hits:
                rect = hits[0]
                if not any(rect.intersects(x["from"]) for x in cover.get_links()):
                    cover.insert_link(
                        {"kind": fitz.LINK_URI, "from": rect, "uri": "https://" + address}
                    )

    def check_margins(page):
        lines = [
            line
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
        ]
        for line in lines:
            if line["bbox"][2] <= 440:
                continue
            spans = line["spans"]
            text = "".join(span["text"] for span in spans)
            if (
                not text.lstrip().startswith("Table ")
                and any(abs(s["size"] - 10.5) < 0.25 for s in spans)
                and re.search(r"\.(?:json|html)\b", text)
            ):
                raise ValueError(f"Page {page.number + 1}: filename outside prose column: {text}")
        # Match both italic margin notes (plain Riso/Horizon) and upright 9.5bp notes (edition: reader).
        notes = [
            fitz.Rect(line["bbox"])
            for line in lines
            if line["bbox"][0] > page.rect.width * 0.68
            and any(
                ("Italic" in span["font"] and span["size"] < 9.2) or span["size"] <= 9.8
                for span in line["spans"]
            )
            and line["bbox"][1] > 55
            and line["bbox"][3] < 710
        ]
        for note in notes:
            for line in lines:
                box = fitz.Rect(line["bbox"])
                if box.x0 >= note.x0 - 1 or box.x1 <= note.x0:
                    continue
                overlap = box & note
                if overlap.width > 0.75 and overlap.height > 0.7:
                    text = "".join(span["text"] for span in line["spans"])
                    raise ValueError(f"Page {page.number + 1}: margin overlap near {text[:50]!r}")

    def verify_doc(doc):
        for page in doc:
            check_margins(page)
            for lnk in page.get_links():
                if lnk.get("kind") == fitz.LINK_GOTOR or lnk.get("file"):
                    raise ValueError(
                        f"Page {page.number + 1}: forbidden GoToR/local file link {lnk.get('file')!r}"
                    )
                if lnk.get("kind") == fitz.LINK_GOTO and lnk.get("page", -1) < 0:
                    raise ValueError(
                        f"Page {page.number + 1}: broken internal GoTo link {lnk!r}"
                    )
        for page in doc:
            bottom_blocks = [block[4].strip() for block in page.get_text("blocks") if block[1] > 700]
            if page.number == 0 and (not bottom_blocks or bottom_blocks == ["1"]):
                continue
            has_footer = any(
                expected_footer in text or ("Contents" in text and re.search(r"\b\d+\b", text))
                for text in bottom_blocks
            )
            require(has_footer, f"missing footer {expected_footer!r} on page {page.number + 1}")
        if evidence_url:
            has_ev = any(
                link.get("uri") == evidence_url for page in doc for link in page.get_links()
            )
            require(has_ev, f"missing evidence link {evidence_url!r}")
        names = doc.resolve_names()
        targets = headings(doc)
        for title, key in destinations(doc):
            if title not in targets or key not in names:
                continue
            index, y = targets[title]
            dest = names[key]
            top = doc[index].rect.height - dest["to"][1]
            require(
                dest["page"] == index and abs(top - y) <= 20,
                f"{title}: expected page {index + 1} at {y:.1f}, got {dest}",
            )
        expected_cover_links = sum(1 for addr in contact_urls if doc[0].search_for(addr))
        cover_links = [x for x in doc[0].get_links() if x["kind"] == fitz.LINK_URI]
        require(
            len(cover_links) >= expected_cover_links,
            f"missing cover links (found {len(cover_links)} < {expected_cover_links})",
        )

    with fitz.open(pdf_path) as doc:
        if check_only:
            verify_doc(doc)
            return
        repair(doc)
        data = doc.tobytes(garbage=3, deflate=True)
    with fitz.open(stream=data, filetype="pdf") as revised:
        verify_doc(revised)
    pdf_path.write_bytes(data)


def repair_and_check_pdf(
    pdf_path: Path,
    *,
    expected_footer: str,
    evidence_url: str,
    contact_urls: list[str],
    check_only: bool = False,
) -> None:
    """Invoke PyMuPDF QA inside Next Chapter's Python venv when fitz is unavailable."""
    try:
        import fitz  # noqa: F401
    except ImportError:
        cmd = [
            str(NEXT_CHAPTER_PYTHON),
            str(Path(__file__).resolve()),
            "--pdf-qa",
            str(pdf_path),
            "--footer",
            expected_footer,
            "--evidence-url",
            evidence_url,
            *(["--check-only"] if check_only else []),
            *[arg for url in contact_urls for arg in ("--contact-url", url)],
        ]
        subprocess.run(cmd, check=True)
        return
    _repair_and_check_pdf_worker(
        pdf_path, expected_footer, evidence_url, contact_urls, check_only=check_only
    )


def build_riso_pdf(
    md_path: Path,
    pdf_path: Path,
    *,
    writing_style: str | None = None,
    scene: str = "sunrise",
    profile: str = "digital",
    expected_footer: str,
    evidence_url: str,
    contact_urls: list[str] | None = None,
) -> None:
    """Lint, build with Next Chapter (plain Two-Ink Riso or Horizon), repair destinations, and run flow QA."""
    contact_urls = contact_urls or ["shriramsunder.com", "github.com/tranquilo12/mlx-dspark"]
    env = _build_env(writing_style, scene)
    subprocess.run([str(NEXT_CHAPTER_LINT), str(md_path)], check=True, env=env)
    subprocess.run(
        [str(NEXT_CHAPTER_BUILD), "--profile", profile, str(md_path), str(pdf_path)],
        check=True,
        env=env,
    )
    repair_and_check_pdf(
        pdf_path,
        expected_footer=expected_footer,
        evidence_url=evidence_url,
        contact_urls=contact_urls,
        check_only=False,
    )
    subprocess.run(
        [str(NEXT_CHAPTER_PYTHON), str(CHECK_PDF_FLOW), str(md_path), str(pdf_path)],
        check=True,
        env=env,
    )


def build_horizon_pdf(
    md_path: Path,
    pdf_path: Path,
    *,
    scene: str = "sunrise",
    profile: str = "digital",
    expected_footer: str,
    evidence_url: str,
    contact_urls: list[str] | None = None,
) -> None:
    """Compatibility wrapper building with NC_WRITING_STYLE=horizon."""
    build_riso_pdf(
        md_path,
        pdf_path,
        writing_style="horizon",
        scene=scene,
        profile=profile,
        expected_footer=expected_footer,
        evidence_url=evidence_url,
        contact_urls=contact_urls,
    )


def build_html_preview(md_path: Path, html_path: Path) -> None:
    """Build self-contained HTML5 preview with Next Chapter heading/caption parity checks."""
    subprocess.run(
        [str(NEXT_CHAPTER_HTML), "--check", str(md_path), str(html_path)],
        check=True,
    )
    txt = html_path.read_text(encoding="utf-8")
    if "\u2014" in txt:
        html_path.write_text(txt.replace(" \u2014 ", " \u00b7 ").replace("\u2014", " - "), encoding="utf-8")


def extract_numbers(text: str) -> Counter[str]:
    cleaned = re.sub(r",(?=\s|$)", "", text.replace("−", "-").replace("–", "-"))
    return Counter(re.findall(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+|/\d+)?%?(?!\w)", cleaned))


def check_pdf_figures(
    md_text: str,
    pdf_text: str,
    ordered_charts: list[dict[str, Any]],
    *,
    label: str = "paper",
) -> None:
    """Verify every figure graphic and its exact matching caption share one PDF page."""
    body = md_text.split("---\n", 2)[2] if md_text.count("---\n") >= 2 else md_text

    def _norm_flow(s: str) -> str:
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        s = re.sub(r"~(\w+)~", r"\1", s)
        s = re.sub(r"\bT\s+([01])\s*\)", r"T\1)", s)
        s = re.sub(r"\bT\s+([01])\b", r"T\1", s)
        s = s.replace("−", "-").replace("–", "-").replace("’", "'").replace("“", '"').replace("”", '"')
        s = s.replace("`", "").replace("*", "").replace("\u00a0", " ")
        return re.sub(r"\s+", " ", s).strip()

    raw_pages = pdf_text.split("\f")
    norm_pages = [_norm_flow(pg) for pg in raw_pages]
    fig_caps = re.findall(r"!\[(Figure (\d+)\. [^\]]+)\]\([^)]+\)", body)
    require(
        len(fig_caps) == len(ordered_charts),
        f"{label} figure count mismatch: {len(fig_caps)} captions vs {len(ordered_charts)} charts",
    )
    for (cap_raw, fig_num), chart in zip(fig_caps, ordered_charts):
        cap_n = _norm_flow(cap_raw)
        cap_pages = [idx + 1 for idx, pg_n in enumerate(norm_pages) if cap_n in pg_n]
        require(
            len(cap_pages) == 1,
            f"{label} Figure {fig_num} full caption split, altered, or missing across pages: matched={cap_pages}",
        )
        pg_idx = cap_pages[0] - 1
        norm_lines = [_norm_flow(ln) for ln in raw_pages[pg_idx].splitlines() if ln.strip()]
        expected_title = _norm_flow(str(chart.get("title", "")))
        require(
            bool(expected_title) and expected_title in norm_lines,
            f"{label} Figure {fig_num} exact graphic title {expected_title!r} missing on caption page {cap_pages[0]}",
        )


def check_pdf_numbers(
    md_text: str,
    pdf_path: Path,
    charts: dict[str, dict[str, Any]],
    *,
    label: str = "paper",
    ordered_charts: list[dict[str, Any]] | None = None,
) -> None:
    """Verify unbroken filenames, numeric parity, and figure atomicity between Markdown+charts and PDF text."""
    pdf_text = subprocess.check_output(["pdftotext", "-layout", str(pdf_path), "-"], text=True)
    body = md_text.split("---\n", 2)[2]
    front = md_text.split("---\n", 2)[1] if md_text.count("---\n") >= 2 else ""
    front_text = " ".join(re.findall(r'^(?:subtitle|contentsintro):\s*"([^"]*)"', front, re.M))
    for filename in re.findall(r"`([\w.-]+\.(?:json(?:\.gz)?|html))`", body):
        require(filename in pdf_text, f"{label} split or missing filename in PDF: {filename}")
    desc_text = " ".join(re.findall(r'desc="([^"]*)"', body))
    stripped = re.sub(
        r"\([^)]*\)\{#fig[^}]+\}|\[[^\]]*\]\(http[^)]+\)|\{#[^}]+\}", "", body
    )
    expected = extract_numbers(front_text + " " + stripped + " " + desc_text)
    for ch in charts.values():
        if ch.get("kind") in ("scatter_climb", "roofline"):
            for panel in ch["panels"]:
                for tx in panel["x_ticks"]:
                    expected[_clean_scale(float(tx)).replace("−", "-")] += 1
                for ty in panel["y_ticks"]:
                    expected[_clean_scale(float(ty)).replace("−", "-")] += 1
                for h_spec in panel.get("h_lines", []):
                    expected.update(extract_numbers(h_spec["label"]))
                for p_spec in panel["plot_points"]:
                    if p_spec.get("text"):
                        expected.update(extract_numbers(p_spec["text"].replace("|", "").replace("\u00a0", " ")))
            continue
        if ch.get("kind") == "split_bar":
            for panel in ch["panels"]:
                _, marks, ref = _axis_bounds(panel)
                expected.update(_tick_label(m, panel["fmt"]).replace("−", "-") for m in marks)
                if ref != 0:
                    ref_lbl = str(panel.get("ref_label", _tick_label(ref, panel["fmt"]))).replace("−", "-")
                    expected[ref_lbl] += 1
                for row in panel["data"]:
                    expected.update(format(v, panel["fmt"]).replace("−", "-") for v in row)
            continue
        scale, marks, ref = _axis_bounds(ch)
        del scale
        expected.update(_tick_label(m, ch["fmt"]).replace("−", "-") for m in marks)
        if ref != 0:
            ref_lbl = str(ch.get("ref_label", _tick_label(ref, ch["fmt"]))).replace("−", "-")
            expected[ref_lbl] += 1
        if ch.get("limit_label"):
            expected.update(extract_numbers(str(ch["limit_label"])))
        for row in ch["data"]:
            expected.update(format(v, ch["fmt"]).replace("−", "-") for v in row)
    actual = extract_numbers(pdf_text)
    missing = expected - actual
    require(not missing, f"{label} missing numbers in PDF: {missing}")
    extra = [x for x in actual - expected if "." in x or "%" in x]
    require(not extra, f"{label} unexpected measurements in PDF: {extra}")

    check_pdf_figures(
        md_text,
        pdf_text,
        ordered_charts if ordered_charts is not None else list(charts.values()),
        label=label,
    )


def check_privacy(texts_by_name: dict[str, str]) -> None:
    """Fail closed if machine paths, personal locations, or tel: links appear."""
    for name, text in texts_by_name.items():
        for pattern, desc in PRIVACY_PATTERNS:
            require(not pattern.search(text), f"{name} contains forbidden {desc}")


def pdf_meta(pdf_path: Path) -> tuple[int, int]:
    """Return (pages, size_kb_rounded) via Poppler pdfinfo."""
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    match = re.search(r"Pages:\s+(\d+)", info)
    require(match is not None, f"pdfinfo did not report page count for {pdf_path}")
    pages = int(match.group(1))
    kb = int(pdf_path.stat().st_size / 1000 + 0.5)
    return pages, kb


def write_site_bundle(
    out_path: Path,
    *,
    series_id: str,
    series_title: str,
    series_subtitle: str,
    writing_style: str,
    writing_scene: str,
    parts: list[dict[str, Any]],
    evidence_html: Path,
    glossary_terms: list[dict[str, str]],
) -> dict[str, Any]:
    """Emit a declarative N-series export manifest for future shriramsunder-site integration."""
    bundle = {
        "schema_version": 1,
        "series": {
            "id": series_id,
            "title": series_title,
            "subtitle": series_subtitle,
            "writing_style": writing_style,
            "writing_scene": writing_scene,
            "palette": "riso",
        },
        "evidence_html": {
            "filename": evidence_html.name,
            "sha256": digest(evidence_html),
        },
        "parts": parts,
        "glossary_terms": glossary_terms,
    }
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bundle


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Next Chapter PDF QA worker")
    parser.add_argument("--pdf-qa", type=Path, required=True)
    parser.add_argument("--footer", required=True)
    parser.add_argument("--evidence-url", default="")
    parser.add_argument("--contact-url", action="append", default=[])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    _repair_and_check_pdf_worker(
        args.pdf_qa, args.footer, args.evidence_url, args.contact_url, check_only=args.check_only
    )
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
