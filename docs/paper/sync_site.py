"""Unified N-series website sync and verifier for shriramsunder-site.

Combines Series 1 (Inkling-2-Mini Parts I-III, docs/paper/publish.py) and
Series 2 (Qwen4-35B-A3B on Metal, docs/paper/qwen4/publish.py) into a single
data-driven /writing/ index and Schema v2 scripts/writing-evidence.json manifest.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape, unescape
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import textwrap
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FORBIDDEN_SITE_PATTERNS = (
    re.compile(r"\bTufte\b", re.IGNORECASE),
    re.compile(r"\bLaTeX\b", re.IGNORECASE),
    re.compile(r"Two-Ink Riso", re.IGNORECASE),
    re.compile(r"Edition & Colophon", re.IGNORECASE),
    re.compile(r"/Users/"),
    re.compile(r"\bdubai\b", re.IGNORECASE),
    re.compile(r"\bvancouver\b", re.IGNORECASE),
)

QWEN4_NAV_LABELS = {
    "exp16": "Exp 16: Audit & roofline",
    "exp17": "Exp 17: Width & shortlists",
    "exp18": "Exp 18: Fusion & rollback",
    "exp19": "Exp 19: Ablations & 32K",
    "champion-qa": "Champion & QA",
    "transfer": "Transfer ledger",
    "glossary": "Glossary",
    "appendix-b": "Evidence ledger",
}


def _nav_from_markdown(md_text: str, short_labels: dict[str, str]) -> list[tuple[str, str]]:
    """Derive ordered #contents nav items directly from H2 headings in markdown."""
    items: list[tuple[str, str]] = []
    sec_num = 0
    for line in md_text.splitlines():
        if not line.startswith("## "):
            continue
        m = re.fullmatch(r"## .+ \{#([\w-]+)([^}]*)\}", line.strip())
        _require(m is not None, f"Unexpected H2 heading for nav: {line!r}")
        assert m is not None
        hid, attrs = m.groups()
        _require(hid in short_labels, f"Missing short nav label for H2 #{hid}")
        label = short_labels[hid]
        if ".unnumbered" in attrs:
            items.append((hid, label))
        else:
            sec_num += 1
            items.append((hid, f"{sec_num}. {label}"))
    return items


def _digest_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _digest_file(path: Path) -> str:
    return _digest_bytes(path.read_bytes())


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_series_modules() -> tuple[Any, Any, Any, Any]:
    """Load Series 1 and Series 2 modules without colliding on `import evidence`."""
    import evidence as s1_evidence  # noqa: PLC0415
    import publish as s1_publish  # noqa: PLC0415

    qwen_dir = HERE / "qwen4"
    saved_evidence = sys.modules.get("evidence")
    saved_path = list(sys.path)
    try:
        s2_evidence = _load_module("qwen4_evidence_mod", qwen_dir / "evidence.py")
        sys.modules["evidence"] = s2_evidence
        sys.path.insert(0, str(qwen_dir))
        s2_publish = _load_module("qwen4_publish_mod", qwen_dir / "publish.py")
    finally:
        sys.path[:] = saved_path
        if saved_evidence is not None:
            sys.modules["evidence"] = saved_evidence
        else:
            sys.modules.pop("evidence", None)

    return s1_evidence, s1_publish, s2_evidence, s2_publish


def _check_forbidden(label: str, text: str) -> None:
    for pat in FORBIDDEN_SITE_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise ValueError(f"Forbidden text {m.group(0)!r} in {label}")


def _theme_svg_fn() -> str:
    return (
        "function themeSvg(raw: string): string {\n"
        "  return raw\n"
        "    .replaceAll(\"'Newsreader', Georgia, serif\", \"var(--reading)\")\n"
        "    .replaceAll(\"'Instrument Sans', 'Helvetica Neue', Arial, sans-serif\", \"var(--sans)\")\n"
        "    .replaceAll(\"'JetBrains Mono', 'SFMono-Regular', Menlo, monospace\", \"var(--mono)\")\n"
        '    .replace(/ width="[^"]+" height="[^"]+"/, "");\n'
        "}\n"
    )


def _inline_html(s: str, evidence_path: str) -> str:
    s = escape(s, quote=False)
    codes: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        codes.append(f"<code>{m.group(1)}</code>")
        return f"\x00C{len(codes) - 1}\x00"

    # Stash inline code spans before bold/italic so **bold `code`** stays intact
    # while globs like `experiments/16-*` are never corrupted by italic regexes.
    s = re.sub(r"`([^`]+)`", _stash_code, s)
    s = re.sub(r"\*T\*~([01])~", r"<i>T</i><sub>\1</sub>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", s)
    for idx, tag in enumerate(codes):
        s = s.replace(f"\x00C{idx}\x00", tag)
    s = re.sub(
        r"\[([^\[\]]+?)\]\{\.(loss|gain|verdict-fail|verdict-pass|caveat)\}",
        r'<span class="\2">\1</span>',
        s,
    )
    s = re.sub(
        r"\[([^\]]+)\]\(https://shriramsunder\.com/writing/glossary/#(gloss-[^)]*)\)",
        r'<a class="term" href="/writing/glossary/#\2">\1</a>',
        s,
    )
    s = re.sub(
        r"\[([^\]]+)\]\(#(gloss-[^)]*)\)",
        r'<a class="term" href="/writing/glossary/#\2">\1</a>',
        s,
    )
    s = re.sub(
        r"\[evidence index\]\(https://shriramsunder\.com/papers/[^)]+\)",
        f'<a href="{evidence_path}#part-i">evidence index</a>',
        s,
    )
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s.replace('href="https://shriramsunder.com/', 'href="/')


def _small_chart_html(ch: dict[str, Any], row_label: str) -> str:
    import series_engine  # noqa: PLC0415

    return series_engine.small_chart_html(ch, row_label)


def _render_md_body_to_html(
    md: str,
    charts: dict[str, dict[str, Any]],
    figures_map: list[tuple[str, str]],
    *,
    evidence_path: str,
    row_labels: dict[str, str],
) -> str:
    import series_engine  # noqa: PLC0415

    stem_to_key = {stem: key for key, stem in figures_map}
    chunks = md.split("---\n", 2)[2].strip().split("\n\n")
    out: list[str] = []
    toc_html = series_engine.render_roadmap_toc(md)
    toc_inserted = False
    sec_num = 0
    fig_num = 0
    in_glossary = False
    ledger = False
    pending_table = ""

    for chunk in chunks:
        if chunk.startswith("::: {.pagebreak}"):
            continue
        if chunk.startswith("## "):
            if toc_html and not toc_inserted:
                out.append(toc_html)
                toc_inserted = True
            m = re.fullmatch(r"## (.+) \{#([\w-]+)([^}]*)\}", chunk)
            _require(m is not None, f"Unexpected H2 heading: {chunk!r}")
            assert m is not None
            title, hid, attrs = m.groups()
            in_glossary = hid == "glossary"
            if hid == "appendix-b":
                ledger = True
                out.append(
                    f'<details class="appendix-ledger" id="appendix-b"><summary>{escape(title)}</summary>'
                )
            elif ".unnumbered" in attrs:
                out.append(f'<h2 id="{hid}" class="unnumbered"><span>{escape(title)}</span></h2>')
            else:
                sec_num += 1
                out.append(
                    f'<h2 id="{hid}"><span class="sec-num">{sec_num}</span><span>{escape(title)}</span></h2>'
                )
        elif chunk.startswith("###"):
            title, _, anchor = chunk.lstrip("# ").partition(" {#")
            hid = anchor[:-1] if anchor.endswith("}") else ""
            attr = f' id="{hid}"' if hid else ""
            if in_glossary and hid.startswith("gloss-"):
                out.append(
                    f'<h3{attr}><a class="term" href="/writing/glossary/#{hid}">{_inline_html(title, evidence_path)}</a></h3>'
                )
            else:
                out.append(f"<h3{attr}>{_inline_html(title, evidence_path)}</h3>")
        elif chunk.startswith("!["):
            fig_num += 1
            caption = chunk[2:].split("](figures/")[0]
            id_match = re.search(r"\{#([\w-]+)", chunk)
            stem_match = re.search(r"\]\(figures/([\w-]+)\.pdf\)", chunk)
            _require(id_match is not None and stem_match is not None, f"Bad figure: {chunk!r}")
            assert id_match is not None and stem_match is not None
            fig_id = id_match.group(1)
            key = stem_to_key[stem_match.group(1)]
            out.append(
                f'<figure class="essay-figure" id="{fig_id}">\n'
                f'  <div class="essay-figure__frame"><Fragment set:html={{fig{fig_num}}} /></div>\n'
                f'  {_small_chart_html(charts[key], row_labels.get(key, "Item"))}\n'
                f"  <figcaption>{_inline_html(caption, evidence_path)}</figcaption>\n"
                f"</figure>"
            )
        elif chunk.startswith("|"):
            head, align, *rows = [line.strip("|").split("|") for line in chunk.splitlines()]

            def tr(row: list[str], tag: str) -> str:
                _require(len(row) == len(align) == len(head), f"Table column mismatch: {row!r}")
                cells = []
                for a, cell in zip(align, row):
                    attr = ""
                    a_s = a.strip()
                    if a_s.endswith(":"):
                        style = "ctr" if a_s.startswith(":") else "num"
                        attr = f' class="{style}"'
                    if tag == "th":
                        attr += ' scope="col"'
                    val = re.sub(
                        r"\b[0-9]+-bit\b",
                        r'<span class="writing-keep">\g<0></span>',
                        _inline_html(cell.strip(), evidence_path),
                    )
                    if tag == "th":
                        # Allow narrow phone table headers like ms/round and Tok/round to wrap after "/".
                        val = re.sub(r"(?<=[A-Za-z0-9])/(?=[A-Za-z]{2,})", "/<wbr>", val)
                    cells.append(f"<{tag}{attr}>{val}</{tag}>")
                return "    <tr>" + "".join(cells) + "</tr>"

            pending_table = (
                tr(head, "th")
                + "\n  </thead><tbody>\n"
                + "\n".join(tr(r, "td") for r in rows)
            )
        elif chunk.startswith(": "):
            m = re.fullmatch(r": (.+) \{#([\w-]+) .+\}", chunk)
            _require(m is not None and pending_table != "", f"Bad table caption: {chunk!r}")
            assert m is not None
            caption, tid = m.groups()
            out.append(
                f'<div class="table-block" id="{tid}">\n'
                f'  <p class="table-caption" id="{tid}-caption">{_inline_html(caption, evidence_path)}</p>\n'
                f'  <div class="table-scroll" tabindex="0" role="region" aria-labelledby="{tid}-caption">'
                f'<table class="booktabs" aria-labelledby="{tid}-caption"><thead>\n'
                f"{pending_table}\n"
                f"  </tbody></table></div>\n"
                f"</div>"
            )
            pending_table = ""
        elif chunk.startswith(":::"):
            m = re.fullmatch(r'::: \{\.callout(.*?) title="([^"]+)"\}\n([\s\S]+?)\n:::', chunk)
            _require(m is not None, f"Unexpected callout: {chunk!r}")
            assert m is not None
            tone, title, body = m.groups()
            kind = tone.strip().lstrip(".").replace("verdict-", "")
            extra = f" callout--{kind}" if kind else ""
            paras = "".join(
                f"<p>{_inline_html(p.strip(), evidence_path)}</p>"
                for p in body.strip().split("\n\n")
            )
            out.append(
                f'<div class="callout{extra}"><p class="callout__title">{_inline_html(title, evidence_path)}</p>{paras}</div>'
            )
        elif re.match(r"^- ", chunk):
            items = [re.sub(r"^- ", "", line) for line in chunk.splitlines() if line.strip()]
            out.append(
                "<ul>\n"
                + "\n".join(f"  <li>{_inline_html(it, evidence_path)}</li>" for it in items)
                + "\n</ul>"
            )
        elif re.match(r"^\d+\. ", chunk):
            items = [re.sub(r"^\d+\. ", "", line) for line in chunk.splitlines() if line.strip()]
            out.append(
                "<ol>\n"
                + "\n".join(f"  <li>{_inline_html(it, evidence_path)}</li>" for it in items)
                + "\n</ol>"
            )
        else:
            if "]{.aside}" in chunk:
                note, chunk = chunk[1:].split("]{.aside}", 1)
                rendered = _inline_html(note, evidence_path)
                visible = unescape(re.sub(r"<[^>]+>", "", rendered))
                _require(
                    len(visible.encode("utf-8")) <= 280,
                    f"Shorten margin note before web sync ({len(visible.encode('utf-8'))} B): {visible[:50]}",
                )
                out.append(f'<aside class="sidenote">{rendered}</aside>')
            out.append(f"<p>{_inline_html(chunk.strip(), evidence_path)}</p>")

    if ledger:
        out.append(
            """</details>
<script>
  const ledger = document.getElementById("appendix-b");
  if (ledger instanceof HTMLDetailsElement) {
    const reveal = () => {
      const target = document.getElementById(location.hash.slice(1));
      if (target && ledger.contains(target)) ledger.open = true;
    };
    reveal();
    window.addEventListener("hashchange", reveal);
    for (const link of document.querySelectorAll('a[href="#appendix-b"]')) {
      link.addEventListener("click", () => { ledger.open = true; });
    }
  }
</script>"""
        )
    return textwrap.indent("\n\n".join(out), "      ")


def render_article_astro(
    *,
    slug: str,
    title: str,
    subtitle: str,
    eyebrow: str,
    date_label: str,
    description: str,
    pdf_filename: str,
    pdf_pages: int,
    pdf_kb: int,
    md: str,
    charts: dict[str, dict[str, Any]],
    figures_map: list[tuple[str, str]],
    nav_items: list[tuple[str, str]],
    series_links: list[tuple[str, str]],
    evidence_path: str,
    row_labels: dict[str, str],
) -> str:
    imports = "\n".join(
        f'import fig{idx}Raw from "../../assets/writing/{slug}/{stem}.svg?raw";'
        for idx, (_, stem) in enumerate(figures_map, 1)
    )
    consts = "\n".join(f"const fig{idx} = themeSvg(fig{idx}Raw);" for idx in range(1, len(figures_map) + 1))
    nav_html = "".join(f'<a href="#{k}">{escape(label)}</a>' for k, label in nav_items)
    series_nav_html = "\n        ".join(
        f'<span class="series-nav__current" aria-current="page">{escape(label)}</span>'
        if href is None
        else f'<a href="{href}">{escape(label)}</a>'
        for href, label in series_links
    )
    body_html = _render_md_body_to_html(
        md,
        charts,
        figures_map,
        evidence_path=evidence_path,
        row_labels=row_labels,
    )
    toc_back = (
        '<a href="#roadmap-toc">Full roadmap</a> &middot; <a href="#contents">Contents menu</a>'
        if 'id="roadmap-toc"' in body_html
        else '<a href="#contents">Back to the contents</a>'
    )
    result = f"""---
import Writing from "../../layouts/Writing.astro";
{imports}

{_theme_svg_fn()}
{consts}
---
<Writing
  title="{escape(title)} · Shriram Sunder"
  description="{escape(description)}"
>
  <article>
    <header class="essay-header">
      <p class="essay-eyebrow">{escape(eyebrow)}</p>
      <hr class="essay-rule-accent" />
      <h1 class="essay-title">{escape(title)}</h1>
      <p class="essay-subtitle">{escape(subtitle)}</p>
      <p class="essay-meta">Shriram Sunder &middot; {escape(date_label)}<br /><a href="https://github.com/tranquilo12/mlx-dspark">github.com/tranquilo12/mlx-dspark</a></p>
      <div class="essay-actions">
        <a class="pdf-download" href="/papers/{pdf_filename}" download>Download PDF</a>
        <span class="pdf-download__meta">{pdf_pages} pages &middot; {pdf_kb} KB</span>
      </div>
      <nav aria-label="Series navigation" class="series-nav">
        <span class="series-nav__label">Series:</span>
        {series_nav_html}
      </nav>
      <hr class="essay-rule-hairline" />
    </header>

    <nav id="contents" class="essay-contents" aria-label="In this article">{nav_html}</nav>
    <div class="essay-body">
{body_html}

      <footer class="essay-colophon">
        <p class="essay-colophon__title">Series</p>
        <p>{toc_back}</p>
        <div class="essay-actions">
          <a class="pdf-download" href="/papers/{pdf_filename}" download>Download PDF</a>
          <span class="pdf-download__meta"><a href="/writing/chasing-100-tps-on-metal/">Part I</a> &middot; <a href="/writing/m3max-turbo-v2-v3/">Part II</a> &middot; <a href="/writing/m3max-ceilings-and-shortlists/">Part III</a> &middot; <a href="/writing/glossary/">Glossary</a> &middot; <a href="/writing/">All writing</a></span>
        </div>
      </footer>
    </div>
  </article>
</Writing>
"""
    ids = re.findall(r' id="([^"]+)"', result)
    _require(len(ids) == len(set(ids)), f"{slug}: duplicate HTML id")
    _require(set(re.findall(r'href="#([^"]+)"', result)) <= set(ids), f"{slug}: broken jump link")
    _require(result.count('class="pdf-download"') == 2, f"{slug}: expected 2 PDF download links")
    _check_forbidden(f"{slug}.astro", result)
    return result


def _render_index_astro(series_groups: list[dict[str, Any]]) -> str:
    sections = []
    for group in series_groups:
        items = []
        for paper in group["papers"]:
            items.append(
                f"""        <li class="series-part">
          <p class="series-part__meta">{escape(paper["meta"])}</p>
          <h3 class="series-part__title"><a class="series-part__link" href="{paper["route"]}">{escape(paper["title"])}</a></h3>
          <p class="series-part__desc">{escape(paper["description"])}</p>
          <div class="series-part__links">
            <a class="series-part__pdf" href="{paper["pdf"]}">PDF ({paper["pages"]} pp, {paper["kb"]} KB)</a>
          </div>
        </li>"""
            )
        sections.append(
            f"""      <section class="series-group" data-series="{escape(group["id"])}" aria-labelledby="series-{escape(group["id"])}">
        <div class="series-group__header">
          <h2 class="series-group__title" id="series-{escape(group["id"])}">{escape(group["title"])}</h2>
          <p class="series-group__meta">{escape(group["meta"])}</p>
        </div>
        <ol class="series-tree" aria-label="{escape(group["title"])}">
{chr(10).join(items)}
        </ol>
      </section>"""
        )

    html = f"""---
import Writing from "../../layouts/Writing.astro";
---
<Writing
  title="Writing · Shriram Sunder"
  description="Technical monographs and systems engineering notes by Shriram Sunder."
  isIndex={{true}}
>
  <section class="index-series" aria-labelledby="series-title">
    <header class="essay-header">
      <h1 class="essay-title" id="series-title">Speculative Decode <span>on Metal</span></h1>
      <p class="essay-subtitle">Technical monographs on Apple Silicon inference</p>
    </header>

    <div class="index-list">
{chr(10).join(sections)}

      <p class="index-methodology">Series I decode rates include the prompt-supplied first token; Series II (Qwen4) rates exclude it. Qwen4 peak GPU memory is reported in binary GiB (1,073,741,824 bytes).</p>

      <div class="series-companion">
        <a class="series-companion__link" href="/writing/glossary/">
          Technical glossary
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h18m-7-7 7 7-7 7"/></svg>
        </a>
      </div>
    </div>
  </section>
</Writing>
"""
    _check_forbidden("index.astro", html)
    return html


def build_site_payload(site: Path) -> tuple[dict[Path, bytes], dict[str, Any]]:
    s1_evidence, s1_publish, s2_evidence, s2_publish = _load_series_modules()
    s1_evidence.collect()
    _, s2_values, s2_charts = s2_evidence.collect()

    files: dict[Path, bytes] = {}
    s1_raw = dict(s1_publish.site_files(site))
    s1_index_path = site / "src/pages/writing/index.astro"
    for p, data in s1_raw.items():
        if p != s1_index_path:
            files[p] = data

    # Build Series 1 manifest entries from the reviewed Series 1 PDFs and teasers.
    s1_labels = ["Part I", "Part II", "Part III"]
    s1_titles = [
        "Chasing 100 TPS on Metal",
        "Turbo v2/v3, D-Cut, and 16k Scaling on Metal",
        "Finding the Ceiling on Metal",
    ]
    s1_papers = []
    for idx, slug in enumerate(s1_publish.SLUGS):
        pdf = HERE / f"{slug}.pdf"
        info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        kb = int(pdf.stat().st_size / 1000 + 0.5)
        s1_papers.append(
            {
                "slug": slug,
                "meta": s1_labels[idx],
                "title": s1_titles[idx],
                "route": f"/writing/{slug}/",
                "pdf": f"/papers/{slug}.pdf",
                "pages": pages,
                "kb": kb,
                "scene": idx,
                "description": s1_publish.resolve(s1_publish.TEASERS[idx]),
            }
        )

    # Build Series 2 from docs/paper/qwen4/site_bundle.json and rendered markdown.
    bundle = json.loads((HERE / "qwen4/site_bundle.json").read_text(encoding="utf-8"))
    s2_papers = []
    for idx, part in enumerate(bundle["parts"]):
        slug = part["slug"]
        md_text = (HERE / "qwen4" / f"{slug}.md").read_text(encoding="utf-8")
        astro_text = render_article_astro(
            slug=slug,
            title=part["title"],
            subtitle=part["subtitle"],
            eyebrow="Apple Silicon Inference · Series II",
            date_label="December 2026",
            description=part["description"],
            pdf_filename=part["pdf"]["filename"],
            pdf_pages=part["pdf"]["pages"],
            pdf_kb=part["pdf"]["kb"],
            md=md_text,
            charts=s2_charts,
            figures_map=s2_publish.FIGURES_MAP,
            nav_items=_nav_from_markdown(md_text, QWEN4_NAV_LABELS),
            series_links=[
                ("/writing/chasing-100-tps-on-metal/", "Part I: Chasing 100 TPS"),
                ("/writing/m3max-turbo-v2-v3/", "Part II: Turbo v2/v3 & 16k Scaling"),
                ("/writing/m3max-ceilings-and-shortlists/", "Part III: Finding the Ceiling on Metal"),
                (None, "Series II: Qwen4-35B-A3B on Metal"),
                ("/writing/glossary/", "Technical Glossary"),
                ("/writing/", "All writing"),
            ],
            evidence_path=f'/papers/{bundle["evidence_html"]["filename"]}',
            row_labels={"12": "Width", "13": "Context", "11": "Workload", "14": "Workload"},
        )
        files[site / "src/pages/writing" / f"{slug}.astro"] = astro_text.encode("utf-8")
        files[site / "public/papers" / part["pdf"]["filename"]] = (
            HERE / "qwen4" / part["pdf"]["filename"]
        ).read_bytes()
        for _, stem in s2_publish.FIGURES_MAP:
            svg_path = HERE / "qwen4/figures" / f"{stem}.svg"
            files[site / "src/assets/writing" / slug / svg_path.name] = svg_path.read_bytes()
        s2_papers.append(
            {
                "slug": slug,
                "meta": "Experiments 16–19",
                "title": part["title"],
                "route": f"/writing/{slug}/",
                "pdf": f'/papers/{part["pdf"]["filename"]}',
                "pages": part["pdf"]["pages"],
                "kb": part["pdf"]["kb"],
                "scene": idx,
                "description": part["description"],
            }
        )

    ev_name = bundle["evidence_html"]["filename"]
    ev_bytes = (HERE / "qwen4" / ev_name).read_bytes()
    _check_forbidden(ev_name, ev_bytes.decode("utf-8"))
    files[site / "public/papers" / ev_name] = ev_bytes

    series_groups = [
        {
            "id": "inkling-metal",
            "title": "Inkling-2-Mini on an M3 Max",
            "meta": "Apple Silicon Inference · Parts I–III",
            "evidence": "/papers/metal-evidence.html",
            "papers": s1_papers,
        },
        {
            "id": bundle["series"]["id"],
            "title": bundle["series"]["title"],
            "meta": "Apple Silicon Inference · Series II (Experiments 16–19)",
            "evidence": f"/papers/{ev_name}",
            "papers": s2_papers,
        },
    ]

    index_text = _render_index_astro(series_groups)
    files[s1_index_path] = index_text.encode("utf-8")

    # Sanity-check glossary links across every generated Series 2 article against site glossary.
    glossary_rel = "src/pages/writing/glossary.astro"
    glossary_text = (site / glossary_rel).read_text(encoding="utf-8")
    glossary_ids = set(re.findall(r'id="(gloss-[^"]+)"', glossary_text))
    for p, data in files.items():
        if p.parent == site / "src/pages/writing" and p.name != "index.astro":
            for target in re.findall(r'href="/writing/glossary/#(gloss-[^"]+)"', data.decode("utf-8")):
                _require(target in glossary_ids, f"Missing glossary target #{target} referenced by {p.name}")

    parts_markup = re.findall(r'<li class="series-part">.*?</li>', index_text, re.S)
    expected_total = sum(len(g["papers"]) for g in series_groups)
    _require(len(parts_markup) == expected_total, "Series index row count mismatch")

    hashes = {
        str(file.relative_to(site)): _digest_bytes(data)
        for file, data in files.items()
    }
    hashes[glossary_rel] = _digest_file(site / glossary_rel)

    receipt = {
        "schema_version": 2,
        "publications": {
            "inkling-metal": _digest_file(HERE / "publication.lock.json"),
            bundle["series"]["id"]: _digest_file(HERE / "qwen4/publication.lock.json"),
        },
        "series": series_groups,
        "files": hashes,
        "parts": parts_markup,
    }
    return files, receipt


def sync_site(site: Path, *, write: bool) -> None:
    files, receipt = build_site_payload(site)
    receipt_bytes = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    files[site / "scripts/writing-evidence.json"] = receipt_bytes
    changed = 0
    for path, data in files.items():
        if not path.exists() or path.read_bytes() != data:
            _require(write, f"Stale site file: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            changed += 1
    total_papers = sum(len(g["papers"]) for g in receipt["series"])
    if write:
        print(f"Synced {len(receipt['series'])} series, {total_papers} papers ({changed} files updated).")
    else:
        print(
            f"Verified site sync: {len(receipt['series'])} series, {total_papers} papers, "
            f"{len(receipt['files'])} hashed files."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sync", "verify"], default="verify", nargs="?")
    parser.add_argument("--site", type=Path, required=True, help="Local shriramsunder-site checkout")
    args = parser.parse_args()
    if args.action == "verify":
        s1_evidence, s1_publish, _, s2_publish = _load_series_modules()
        s1_evidence.collect()
        s1_publish.verify()
        s2_publish.verify()
        sync_site(args.site, write=False)
    else:
        sync_site(args.site, write=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
