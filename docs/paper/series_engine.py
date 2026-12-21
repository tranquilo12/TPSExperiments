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
        lo = min(lo, 0.0) if ref == 0 and min(vals) >= 0 else lo - pad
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
    return format(value, fmt).replace("-", "−")


def draw_chart(chart: dict[str, Any], *, themed: bool) -> str:
    """Render a strict 2-font Tufte chart (lollipop or diverging CI) as SVG."""
    sans = FONT_SANS_WEB if themed else FONT_SANS_PDF
    mono = FONT_MONO_WEB if themed else FONT_MONO_PDF
    kind = chart.get("kind", "lollipop")
    labels: list[str] = chart["labels"]
    data: list[list[float]] = chart["data"]
    heads: list[str] = chart["first"]
    fmt: str = chart["fmt"]
    row_tones: list[str] = chart.get("row_tones") or []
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
        for pos, h in zip(cols, heads):
            tone = "teal" if pos == 491.0 else "ink"
            text(pos, 39, h, "end", tone, head=True)

    scale, marks, ref = _axis_bounds(chart, left_x=left_x, right_x=right_x)
    start = scale(ref)
    pitch = int(chart.get("pdf_pitch", 22 if len(labels) >= 6 else 30)) if not themed else 30
    end = 47 + len(labels) * pitch

    line(3, 46, 493, 46, "rule", 1.0)
    line(start, 46, start, end, "muted", 1.0, "3,2" if chart.get("ref_dashed") else "")
    ref_label = chart.get("ref_label", _tick_label(ref, fmt) if ref != 0 else "0")
    text(start, 39, str(ref_label), "middle", "muted", num=(ref != 0))
    for mark in marks:
        mx = scale(mark)
        if abs(mx - start) < 26:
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
                    f"{label} — {heads[0]} {fmt_val(val)} (95% CI {fmt_val(float(cis[i][0]))} to {fmt_val(float(cis[i][1]))})"
                )
            else:
                line(start, y, x, y, tone, 1.3)
                desc_parts.append(f"{label} — {heads[0]} {fmt_val(val)}")
            items.append(
                f'<circle cx="{x}" cy="{y}" r="3.1" fill="{_color(tone, themed)}"/>'
            )
            text(491.0, y + 4, fmt_val(val), "end", tone, num=True)
        else:
            desc_parts.append(
                label + " — " + ", ".join(h + " " + fmt_val(v) for h, v in zip(heads, row))
            )
            for j, (pos, val) in enumerate(zip(cols, row)):
                a = y if len(row) == 1 else y - 3.5 + 7.0 * j
                x = scale(val)
                tone = row_tone if row_tone and j == len(row) - 1 else ("teal" if pos == 491.0 else "ink")
                line(start, a, x, a, tone, 1.25)
                if len(row) > 1 and j == 0:
                    items.append(
                        f'<circle cx="{x}" cy="{a}" r="2.7" fill="none" stroke="{_color(tone, themed)}" stroke-width="1.2"/>'
                    )
                else:
                    items.append(
                        f'<circle cx="{x}" cy="{a}" r="2.9" fill="{_color(tone, themed)}"/>'
                    )
                text(pos, y + 4, fmt_val(val), "end", tone, num=True)

    line(3, end, 493, end, "rule", 1.0)
    detail = ". ".join(desc_parts) + "."
    return _svg_wrap(496, end + 2, "\n".join(items), title=f"{chart['title']}. {detail}", desc=detail)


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


def small_chart_html(chart: dict[str, Any], row_heading: str = "Label") -> str:
    """Emit the compact mobile .figure-data fallback matching shriramsunder-site."""
    heads = chart["first"]
    lo, hi, ref = _axis_domain(chart)
    span = hi - lo

    def scale(x: float) -> float:
        return 100.0 * (float(x) - lo) / span

    origin = scale(ref)
    rows = [f"<span>{html_lib.escape(row_heading)}</span>" + "".join(f"<span>{html_lib.escape(h)}</span>" for h in heads)]
    for label, values in zip(chart["labels"], chart["data"]):
        formatted = [format(v, chart["fmt"]).replace("-", "−") for v in values]
        bars = []
        for value in values:
            x = scale(value)
            cls = "negative" if x < origin else "positive"
            bars.append(
                f'<i style="left:{min(origin, x):.3f}%;width:{abs(x - origin):.3f}%" class="{cls}"></i>'
            )
        rows.append(
            f"<span>{html_lib.escape(label)}</span>"
            + "".join(f"<span>{x}</span>" for x in formatted)
            + f'<b class="measure-line" aria-hidden="true" style="--ref:{origin:.3f}%">{"".join(bars)}</b>'
        )
    scale_label = f"Ref {chart.get('ref_label', ref)}" if ref else "Zero"
    limits = f"{lo:.2f} to {hi:.2f}".replace("-", "−")
    return (
        f'<div class="figure-data"><strong>{html_lib.escape(chart["title"])}</strong>'
        f'<small class="scale-label">{html_lib.escape(scale_label)} · scale {limits}</small>'
        + "".join(f"<div>{line}</div>" for line in rows)
        + "</div>"
    )


def check_aside_lengths(md_text: str, *, max_bytes: int = 280) -> None:
    """Fail if any margin note exceeds Next Chapter's 280 UTF-8 byte aside ceiling."""
    for match in re.finditer(r"\[((?:[^\]]|\\\])+)\]\{\.aside\}", md_text):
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
        for title, (index, y) in targets.items():
            if not title.startswith(("Technical glossary", "Appendix ")) or title not in names:
                continue
            page = doc[index]
            ref_id = refs.get(names[title])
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


def extract_numbers(text: str) -> Counter[str]:
    cleaned = re.sub(r",(?=\s|$)", "", text.replace("−", "-").replace("–", "-"))
    return Counter(re.findall(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+|/\d+)?%?(?!\w)", cleaned))


def check_pdf_numbers(md_text: str, pdf_path: Path, charts: dict[str, dict[str, Any]], *, label: str = "paper") -> None:
    """Verify unbroken filenames and numeric parity between Markdown+charts and PDF text."""
    pdf_text = subprocess.check_output(["pdftotext", "-layout", str(pdf_path), "-"], text=True)
    body = md_text.split("---\n", 2)[2]
    for filename in re.findall(r"`([\w.-]+\.(?:json(?:\.gz)?|html))`", body):
        require(filename in pdf_text, f"{label} split or missing filename in PDF: {filename}")
    desc_text = " ".join(re.findall(r'desc="([^"]*)"', body))
    stripped = re.sub(
        r"\([^)]*\)\{#fig[^}]+\}|\[[^\]]*\]\(http[^)]+\)|\{#[^}]+\}", "", body
    )
    expected = extract_numbers(stripped + " " + desc_text)
    for ch in charts.values():
        scale, marks, ref = _axis_bounds(ch)
        del scale
        expected.update(_tick_label(m, ch["fmt"]).replace("−", "-") for m in marks)
        if ref != 0:
            ref_lbl = str(ch.get("ref_label", _tick_label(ref, ch["fmt"]))).replace("−", "-")
            expected[ref_lbl] += 1
        for row in ch["data"]:
            expected.update(format(v, ch["fmt"]).replace("−", "-") for v in row)
    actual = extract_numbers(pdf_text)
    missing = expected - actual
    require(not missing, f"{label} missing numbers in PDF: {missing}")
    extra = [x for x in actual - expected if "." in x or "%" in x]
    require(not extra, f"{label} unexpected measurements in PDF: {extra}")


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
    kb = int(pdf_path.stat().st_size / 1024 + 0.5)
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
