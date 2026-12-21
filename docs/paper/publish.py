"""Render the reviewable manuscripts and check the local publication against its evidence."""

import argparse
from collections import Counter
from hashlib import sha256
from html import escape, unescape
import json
from pathlib import Path
import re
import subprocess
import textwrap

from evidence import (
    LABELS,
    PROMPTS,
    HERE,
    VALUES,
    CHARTS,
    SOURCES,
    digest,
    collect,
    require,
)
from figures.generate_figures import (
    c,
    svg_wrap,
    save_pair,
    FONT_MONO_WEB,
    FONT_MONO_PDF,
)
import series_engine

SLUGS = [
    "chasing-100-tps-on-metal",
    "m3max-turbo-v2-v3",
    "m3max-ceilings-and-shortlists",
]
PLANNED_PAGES = {1: 8, 2: 9, 3: 13}
NAMES = [
    ["spine", "ablation", "kl", "roofline"],
    ["roadmap-spine", "dcut-ladder", "context-scaling"],
    [
        "exp12-15-spine",
        "verify-and-union",
        "distill-vs-shortlist",
        "shortlist-paired-tps",
    ],
]
FIGS = {
    f"{p}{f}": f"part{p}-fig{f}-{name}"
    for p, names in enumerate(NAMES, 1)
    for f, name in enumerate(names, 1)
}
LOCK = HERE / "publication.lock.json"


def axis_ends(chart):
    """Label endpoints only if there is enough room beside the reference."""
    ref = chart["ref"]
    xs = [x for row in chart["data"] for x in row] + [ref, 0]
    lo, hi = min(xs), max(xs)
    right = 405 if len(chart["first"]) == 1 else 322
    # Leave room between a long heading and the label at the end of the axis.
    if len(chart["first"]) > 1 and len(chart["first"][0]) >= 7:
        right -= 10

    def scale(x):
        return round(151 + (x - lo) * (right - 151) / (hi - lo), 2)

    marks = []
    if scale(hi) - scale(ref) > 48:
        marks.append(hi)
    if scale(ref) - scale(lo) > 43:
        marks.append(lo)
    return scale, marks


def tick_label(value, chart):
    return "0" if value == 0 else format(value, chart["fmt"]).replace("-", "−")


def draw(chart, *, themed):
    sans = (
        "'Instrument Sans', 'Helvetica Neue', Arial, sans-serif"
        if themed
        else "'Libertinus Sans', sans-serif"
    )
    mono = FONT_MONO_WEB if themed else FONT_MONO_PDF
    items = []
    labels, data, heads = (chart[k] for k in ("labels", "data", "first"))

    def text(x, y, s, anchor="start", tone="ink", num=False, head=False):
        items.append(
            f'<text x="{x}" y="{y}" font-family="{mono if num else sans}" font-size="{14 if head else 13}" fill="{c(tone, themed)}" text-anchor="{anchor}" font-weight="{600 if head else 400}">{escape(s)}</text>'
        )

    def line(x, y, u, v, tone="rule"):
        items.append(
            f'<path d="M{x} {y} L{u} {v}" stroke="{c(tone, themed)}" stroke-width="1"/>'
        )

    text(3, 17, chart["title"], head=True)
    cols = [491] if len(heads) == 1 else [408, 491]

    def fmt(z):
        return format(z, chart["fmt"]).replace("-", "−")

    for pos, h in zip(cols, heads):
        text(pos, 39, h, "end", "teal" if pos == 491 else "ink", head=True)
    ref = chart["ref"]
    scale, marks = axis_ends(chart)
    start = scale(ref)
    # Keep the type size constant when a fifth row shares a printed page.
    pitch = 20 if not themed and len(labels) >= 5 else 30
    end = 47 + len(labels) * pitch
    line(3, 46, 493, 46)
    line(start, 46, start, end, "muted")
    text(start, 39, str(ref), "middle", "muted")
    for value in marks:
        text(
            scale(value),
            39,
            tick_label(value, chart),
            "middle",
            "muted",
            num=True,
        )
    desc = []
    for i, (label, row) in enumerate(zip(labels, data)):
        y = 47 + pitch // 2 + i * pitch
        text(3, y + 4, label)
        desc.append(
            label + " — " + ", ".join(h + " " + fmt(x) for h, x in zip(heads, row))
        )
        for j, (pos, value) in enumerate(zip(cols, row)):
            a = y if len(row) == 1 else y - 3 + 6 * j
            x = scale(value)
            tone = "teal" if pos == 491 else "ink"
            line(start, a, x, a, tone)
            if len(row) > 1 and j == 0:
                items.append(
                    f'<circle cx="{x}" cy="{a}" r="2.7" fill="none" stroke="{c(tone, themed)}" stroke-width="1.2"/>'
                )
            else:
                items.append(
                    f'<circle cx="{x}" cy="{a}" r="2.8" fill="{c(tone, themed)}"/>'
                )
            text(pos, y + 4, fmt(value), "end", tone, num=True)
    line(3, end, 493, end)
    detail = ". ".join(desc) + "."
    return svg_wrap(
        496,
        end + 2,
        "\n".join(items),
        title=chart["title"] + ". " + detail,
        desc=detail,
    )


def resolve(text):
    text = re.sub(r"@\{(\w+)\}", lambda m: str(VALUES[m[1]]), text)
    return text.replace("@T0", "*T*~0~").replace("@T1", "*T*~1~")


def manuscript(part, slug):
    src = resolve((HERE / (slug + ".md.in")).read_text())
    idx = 0

    def figure(m):
        nonlocal idx
        idx += 1
        k = f"{part}{idx}"
        name = FIGS[k]
        title = CHARTS[k]["title"]
        return f'![Figure {idx}. {m[1]}](figures/{name}.pdf){{#fig-{NAMES[part - 1][idx - 1]} alt="{title}" layout="portrait" width="full"}}'

    src = re.sub(r"^@figure (.+)$", figure, src, flags=re.M).replace(
        "@break", "::: {.pagebreak}\n:::"
    )
    require(
        "@" not in src and idx == len(NAMES[part - 1]),
        "unresolved reference or missing figure",
    )
    return src


def inline(s):
    s = escape(s, quote=False)
    s = re.sub(r"\*T\*~([01])~", r"<i>T</i><sub>\1</sub>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = re.sub(
        r"\[(.+?)\]\{\.(loss|gain|verdict-fail|verdict-pass)\}",
        r'<span class="\2">\1</span>',
        s,
    )
    s = re.sub(
        r"\[([^\]]+)\]\(#(gloss-[^)]*)\)",
        r'<a class="term" href="/writing/glossary/#\2">\1</a>',
        s,
    )
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s.replace('href="https://shriramsunder.com/', 'href="/')


def small_chart(k):
    ch = CHARTS[k]
    head = ch["first"]
    label = {
        "11": "Prompt",
        "12": "Engine",
        "13": "Weights",
        "14": "Setup",
        "21": "Prompt",
        "22": "Width",
        "23": "Context",
        "31": "Prompt set",
        "32": "Input",
        "33": "Prompt set",
        "34": "Block",
    }[k]
    rows = [f"<span>{label}</span>" + "".join(f"<span>{h}</span>" for h in head)]
    domain = [0, ch["ref"]] + [v for row in ch["data"] for v in row]

    def scale(x):
        return 100 * (x - min(domain)) / (max(domain) - min(domain))

    origin = scale(ch["ref"])
    for label, values in zip(ch["labels"], ch["data"]):
        formatted = [format(v, ch["fmt"]).replace("-", "−") for v in values]
        bars = []
        for value in values:
            x = scale(value)
            bars.append(
                f'<i style="left:{min(origin, x):.3f}%;width:{abs(x - origin):.3f}%" class="{"negative" if x < origin else "positive"}"></i>'
            )
        rows.append(
            f"<span>{escape(label)}</span>"
            + "".join(f"<span>{x}</span>" for x in formatted)
            + f'<b class="measure-line" aria-hidden="true" style="--ref:{origin:.3f}%">{"".join(bars)}</b>'
        )
    scale_label = "Target 100 tok/s" if ch["ref"] else "Zero"
    if min(domain) >= 0 and not ch["ref"]:
        scale_label = "0"
    limits = f"{min(domain):.2f} to {max(domain):.2f}".replace("-", "−")
    return (
        f'<div class="figure-data"><strong>{escape(ch["title"])}</strong>'
        + f'<small class="scale-label">{scale_label} · scale {limits}</small>'
        + "".join(f"<div>{line}</div>" for line in rows)
        + "</div>"
    )


def web_body(md):
    chunks = md.split("---\n", 2)[2].strip().split("\n\n")
    out = []
    n = fig = 0
    ledger = False
    for chunk in chunks:
        if chunk.startswith("::: {.pagebreak}"):
            continue
        if chunk.startswith("## "):
            title, id, attrs = re.fullmatch(
                r"## (.+) \{#([\w-]+)([^}]*)\}", chunk
            ).groups()
            if id == "appendix-b":
                ledger = True
                out.append(
                    f'<details class="appendix-ledger" id="appendix-b"><summary>{title}</summary>'
                )
            elif ".unnumbered" in attrs:
                out.append(
                    f'<h2 id="{id}" class="unnumbered"><span>{title}</span></h2>'
                )
            else:
                n += 1
                out.append(
                    f'<h2 id="{id}"><span class="sec-num">{n}</span><span>{title}</span></h2>'
                )
        elif chunk.startswith("###"):
            title, _, anchor = chunk.lstrip("# ").partition(" {#")
            attr = f' id="{anchor[:-1]}"' if anchor else ""
            out.append(f"<h3{attr}>{inline(title)}</h3>")
        elif chunk.startswith("!["):
            fig += 1
            caption = chunk[2:].split("](figures/")[0]
            id = re.search(r"\{#([\w-]+)", chunk)[1]
            key = next(k for k, name in FIGS.items() if f"/{name}.pdf" in chunk)
            out.append(
                f'<figure class="essay-figure" id="{id}">\n  <div class="essay-figure__frame"><Fragment set:html={{fig{fig}}} /></div>\n  {small_chart(key)}\n  <figcaption>{inline(caption)}</figcaption>\n</figure>'
            )
        elif chunk.startswith("|"):
            head, align, *rows = [
                line.strip("|").split("|") for line in chunk.splitlines()
            ]

            def tr(row, tag):
                require(len(row) == len(align) == len(head), str(row))
                cells = []
                for i, (a, cell) in enumerate(zip(align, row)):
                    attr = ""
                    if a.strip().endswith(":"):
                        style = "ctr" if a.strip().startswith(":") else "num"
                        attr = f' class="{style}"'
                    if tag == "th":
                        attr += ' scope="col"'
                    value = re.sub(
                        r"\b[0-9]+-bit\b",
                        r'<span class="writing-keep">\g<0></span>',
                        inline(cell.strip()),
                    )
                    cells.append(f"<{tag}{attr}>{value}</{tag}>")
                return "    <tr>" + "".join(cells) + "</tr>"

            table = (
                tr(head, "th")
                + "\n  </thead><tbody>\n"
                + "\n".join(tr(r, "td") for r in rows)
            )
        elif chunk.startswith(": "):
            caption, id = re.fullmatch(r": (.+) \{#([\w-]+) .+\}", chunk).groups()
            out.append(
                f'<div class="table-block" id="{id}">\n  <p class="table-caption" id="{id}-caption">{inline(caption)}</p>\n  <div class="table-scroll" tabindex="0" role="region" aria-labelledby="{id}-caption"><table class="booktabs" aria-labelledby="{id}-caption"><thead>\n{table}\n  </tbody></table></div>\n</div>'
            )
        elif chunk.startswith(":::"):
            tone, title, body = re.fullmatch(
                r'::: \{.callout(.*?) title="([^"]+)"\}\n(.+)\n:::', chunk
            ).groups()
            kind = tone.strip().lstrip(".").replace("verdict-", "")
            extra = " callout--" + kind if kind else ""
            out.append(
                f'<div class="callout{extra}"><p class="callout__title">{inline(title)}</p><p>{inline(body)}</p></div>'
            )
        else:
            if "]{.aside}" in chunk:
                note, chunk = chunk[1:].split("]{.aside}")
                # The PDF filter moves a note into the body above 280 UTF-8 bytes.
                rendered = inline(note)
                visible = unescape(re.sub(r"<[^>]+>", "", rendered))
                require(
                    len(visible.encode("utf-8")) <= 280,
                    f"Shorten the margin note before PDF export: {visible[:45]}",
                )
                out.append(f'<aside class="sidenote">{rendered}</aside>')
            out.append(f"<p>{inline(chunk)}</p>")
    if ledger:
        out.append("""</details>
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
</script>""")
    return textwrap.indent("\n\n".join(out), "      ")


def figures():
    for k, name in FIGS.items():
        save_pair(name, draw, CHARTS[k])


def draft():
    figures()
    for p, slug in enumerate(SLUGS, 1):
        doc = manuscript(p, slug)
        web_body(doc)
        (HERE / (slug + ".md")).write_text(doc)


def build():
    draft()
    for p, slug in enumerate(SLUGS, 1):
        md_path = HERE / (slug + ".md")
        pdf_path = HERE / (slug + ".pdf")
        preview_path = HERE / (slug + ".preview.html")
        series_engine.build_riso_pdf(
            md_path,
            pdf_path,
            writing_style=None,
            profile="digital",
            expected_footer=f"Apple Silicon Inference — Part {'I' * p}",
            evidence_url=f"https://shriramsunder.com/papers/metal-evidence.html#part-{'i' * p}",
        )
        series_engine.build_html_preview(md_path, preview_path)
        pages, kb = series_engine.pdf_meta(pdf_path)
        print(f"Built {pdf_path.name}: {pages} pages, {kb} KB.")


def check_inputs(lock):
    require(
        lock["inputs"] == SOURCES,
        "Evidence changed. Compare evidence.py output against the reviewed ledger.",
    )
    for f, sha in lock["reviewed"].items():
        require(digest(HERE / f) == sha, "Review required for " + f)


TEASERS = [
    "Two setups averaged @{l0} and @{C0} tokens per second during decoding. The faster one reached @{chat} on chat.",
    "Turbo v3 averaged @{turbo3_tps0} tokens per second. On short code, its first run gave more tokens per round than v2.",
    "We changed how we chose the tokens and kept fewer of them. Mean speed rose in both tests. Greedy output changed in @{diffs} of @{total} comparisons.",
]
NAV = [
    [
        ("unified-baseline", "Results"),
        ("mechanism", "Drafters"),
        ("dead-ends", "Shortcuts"),
        ("scrape-through", "Precision"),
        ("quality-contract", "Quality"),
        ("pareto-unsloth", "Methods"),
        ("glossary", "Glossary"),
    ],
    [
        ("roadmap", "Results"),
        ("veins-1-2", "Round times"),
        ("changes", "Changes"),
        ("vein-3", "D-Cut"),
        ("rejected", "Answers"),
        ("vein-4", "Long inputs"),
        ("methods", "Methods"),
        ("glossary", "Glossary"),
    ],
    [
        ("roadmap", "Results"),
        ("exp12-nvfp4-floor", "Four bits"),
        ("exp13-batched-moe", "Batches"),
        ("exp14-distill", "Training"),
        ("exp15-shortlist", "Shortlist"),
        ("losslessness-gate", "Differences"),
        ("next", "Methods"),
        ("glossary", "Glossary"),
        ("appendix-b", "Ledger"),
    ],
]


def replace_once(pattern, replacement, s):
    def replace(m):
        return replacement(m) if callable(replacement) else replacement

    result, count = re.subn(pattern, replace, s)
    require(count == 1, f"expected 1, got {count} for {pattern}")
    return result


# Keep old deep links useful when a result moved from a table to a chart.
ANCHORS = [
    {
        "tbl-unified": "unified-baseline",
        "tbl-dead-ends": "dead-ends",
        "tbl-pareto": "scrape-through",
    },
    {
        "fig-roadmap": "fig-roadmap-spine",
        "tbl-paired": "tbl-speed",
        "fig-dcut": "fig-dcut-ladder",
        "tbl-rejected-exp11": "rejected",
        "fig-ctx": "fig-context-scaling",
        "tbl-ctx": "vein-4",
    },
    {
        "fig-spine": "fig-exp12-15-spine",
        "fig-ceilings": "fig-verify-and-union",
        "tbl-exp13-pincer": "exp13-batched-moe",
        "fig-distill-shortlist": "fig-distill-vs-shortlist",
        "tbl-exp15f-offline": "exp15-shortlist",
        "fig-shortlist-tps": "fig-shortlist-paired-tps",
        "tbl-exp15f-paired": "tbl-exp12-15-ledger",
        "tbl-b0": "tbl-sources",
        "tbl-b1": "tbl-suites",
    },
]


def keep_anchors(body, part):
    for old, new in ANCHORS[part - 1].items():
        body = replace_once(
            r'<(?:h2|figure|div) [^>]*id="' + new + r'"[^>]*>',
            lambda m: f'<span id="{old}" aria-hidden="true"></span>\n      ' + m[0],
            body,
        )
    return body


def evidence_index():
    """Publish aggregate inputs and source fingerprints without private trial data."""

    def table(caption, headers, rows):
        cols = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
        body = []
        for label, *values in rows:
            require(len(values) + 1 == len(headers), caption)
            cells = "".join(f"<td>{escape(str(v))}</td>" for v in values)
            body.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
        return f"<table><caption>{caption}</caption><thead><tr>{cols}</tr></thead><tbody>{''.join(body)}</tbody></table>"

    def records(*suffixes):
        parts = []
        for suffix in suffixes:
            (path,) = [k for k in SOURCES if k.endswith(suffix)]
            parts.append(
                f"<dt>{escape('/'.join(Path(path).parts[-2:]) if Path(path).parent.name != 'runs' else Path(path).name)}</dt><dd><code>{SOURCES[path]['sha256']}</code></dd>"
            )
        return (
            "<details><summary>Source files and SHA-256 hashes</summary><dl>"
            + "".join(parts)
            + "</dl></details>"
        )

    def heading(n, label):
        return f'<h2 id="part-{"i" * n}"><a href="/writing/{SLUGS[n - 1]}/">{label}</a></h2>'

    v = VALUES
    prompts = [(label, v["B_" + p], v["C_" + p]) for label, p in zip(LABELS, PROMPTS)]
    paper1 = [
        ("C · short code", v["shortMean"], v["shortRoundOnly"]),
        ("B · four prompts", v["B0"], v["BRoundOnly"]),
        ("C · four prompts", v["C0"], v["CRoundOnly"]),
    ]
    paper2 = [(label, v["v2_" + p], v["v3_" + p]) for label, p in zip(LABELS, PROMPTS)]
    paper2.append(("Mean", v["turbo2_tps0"], v["turbo3_tps0"]))
    paper3 = [
        (f"Block {i}", f"{x:+.5f}%", f"{y:+.5f}%")
        for i, (x, y) in enumerate(zip(v["procBlocks"], v["branchBlocks"]), 1)
    ]
    paper3.append(("Mean", v["proc"], v["branch"]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Metal experiments · Evidence index</title>
<style>
:root {{color-scheme:light dark;--line:color-mix(in srgb,currentColor 24%,transparent);--link:light-dark(#256258,#9cd2be)}}
body {{max-width:42rem;margin:auto;padding:2rem 5vw 5rem;font:1.0625rem/1.5 Georgia,serif;font-variant-numeric:tabular-nums}}
h1,h2 {{font-size:1.4rem;line-height:1.25}} h2 {{margin:2.25rem 0 .6rem;scroll-margin-top:1rem}}
p {{margin:.6rem 0}} a,summary {{color:var(--link);text-underline-offset:.2em}}
nav {{display:flex;gap:1.4em}} details,nav,table {{font:normal .9rem/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}}
summary {{cursor:pointer}} dd {{margin:0 0 .8em}} code,dt {{font-size:inherit;overflow-wrap:anywhere}}
table {{border-collapse:collapse;width:100%;margin:1rem 0}}
@media (max-width:430px) {{ table {{font-size:.8125rem}} td,th {{padding-inline:.12em}} }} caption {{text-align:left;padding-bottom:.45em}}
td,th {{border-block:1px solid var(--line);text-align:right;padding:.35em .15em .35em .45em}}
th:first-child {{text-align:left;padding-left:0}} tbody th {{font-weight:400}} td {{white-space:nowrap}}
</style></head><body><main>
<h1>Metal experiments · Evidence index</h1>
<nav aria-label="Results"><a href="#part-i">Part I</a><a href="#part-ii">Part II</a><a href="#part-iii">Part III</a></nav>
<p>These tables give the inputs for the main comparisons. The research archive holds the original runs separately from the runtime code. The hashes identify the files used here. This page contains no raw runs.</p>
{heading(1, "I · Which results cleared 100 tok/s?")}
<p>Experiment 10 used two greedy runs per prompt. Each prompt counts once in the mean. Each run for B and C returned 256 tokens. Prompt processing supplied the first token.</p>
{table("Recorded greedy rates in tok/s", ["Prompt", "Setup B", "Setup C"], prompts)}
{table("Same decode time, two token counts (tok/s)", ["Setup", "256 tokens", "255 tokens"], paper1)}
<p>Multiply each recorded rate by 255/256 to count only the tokens from verification rounds. With prompt time included, C averaged {v["e2e"]} tok/s across the four prompts.</p>
<p>At eight rows, Experiment 05 required at least 3% less median time on every prompt in the same session. No session met this condition. The rule also required exact agreement and at most 2% more time at one and six rows.</p>
<p>The initial session recorded one time per program in each block and used a single control. The next two sessions repeated the control and used the median of {v["controlCalls"]} calls per program per block. The tables give medians across blocks. A dash means no second control.</p>
<p>Times are in milliseconds. The last column compares the shared input with Control 1 in that session. We computed percentages before rounding the times.</p>
{table(f"Initial · {v['initialBlocks']} blocks per prompt", ["Prompt", "Control 1", "Control 2", "Shared", "Change"], v["initialRows"])}
{table(f"Repeat · {v['controlBlocks']} blocks per prompt", ["Prompt", "Control 1", "Control 2", "Shared", "Change"], v["joinRows"])}
{table(f"AC power · {v['acBlocks']} blocks per prompt", ["Prompt", "Control 1", "Control 2", "Shared", "Change"], v["acRows"])}
{records("/unified_m3max.json", "/turbo_quality_gates.json", "/turbo_tier4_results.json", "/council_stock_oracle.json", "/fixed_grid_m3max_confirm.json", "/fused_projections_m3max.json", "/fused_projections_m3max_confirm.json", "/fused_projections_m3max_ac.json")}
{heading(2, "II · Where did v3 save time?")}
<p>Experiment 11 used the same inputs for both versions on 29 November. The long code prompt differs from Part I. Average the four prompt rates for each version.</p>
{table("Greedy output in tok/s", ["Prompt", "Turbo v2", "Turbo v3"], paper2)}
<p>On short code, the first v3 run gives {v["tokens3"]} tokens per round. At 256 tokens this corresponds to {v["shortRounds"]} rounds. Exclude the first token and the ratio falls to {v["shortRatioOnly"]}.</p>
<p>Figure 2 times the target alone after 128 input tokens. For each chain and tree size, the benchmark discards three warm-ups and takes the median of the next seven checks.</p>
<p>At 198 tokens, each active row count used two warm-ups for each timing test. The target median uses 11 checks. The separate expert median uses nine replays. These timings cannot be added.</p>
<p>The 29 November record gives the first differences at positions {v["prefixshort_code"] + 1} and {v["prefixlong_code"] + 1} for short and long code. The 30 November replay gives the token pairs. The reference read up to {v["referenceChunk"]} tokens per block.</p>
{records("/m3max_turbo3_final.json", "/m3max_turbo2_final.json", "/dcut_telemetry_0325.json", "chat-diagnosis/summary.json", "chat-followup/summary.json", "code-replay.json.gz", "code-stock-scores.json", "/denominator_audit.json", "/diagnose_chat_throughput.py", "/funnel_and_stages.json", "v3-quality/tier4-visible.json", "/m3max_optimization_roadmap_graph.html")}
{heading(3, "III · What changed with the smaller list?")}
<p>Experiment 15F changed both list size and selection method. Within each block, divide total tokens by total decode seconds for each list. Divide the new rate by the old rate and subtract one. Average the three percentage changes.</p>
{table("Speed change for each test", ["Timing", "One process", "Two versions"], paper3)}
<p>The final test, F3, required both speed checks to pass and all greedy outputs to match. Both speed checks passed. The greedy outputs differed in {v["diffs"]} of 24 comparisons, so F3 still reads <strong>NOT MET</strong>. The timings cannot establish equal answer quality.</p>
<p>In one process the mean gain had to reach 0.5%, with the lower end of the 95% interval above zero. Across software versions the mean gain had to reach zero. No prompt set could lose more than 1% on either model in either mode.</p>
<p>Both builds used the same 65,536-entry list for the timing control. In the first control block, the base model gave identical greedy outputs on the four original prompts. The 95% interval from individual samples excluded zero. Samples in one pass shared timing variation.</p>
{table("Individual samples cited in the amendment · 95% intervals for speed change", ["Control sample", "Interval"], [
    ("Base · 4 greedy prompts", v["firstGreedy"]),
    ("Base · 4 prompts with sampling", v["firstSampled"]),
    ("Uncensored · 12 prompts with sampling", v["uncensoredSampled"]),
])}
<p>We wrote the amendment at {v["amendmentTime"]} UTC on 10 December, during the second base model block. The last pass ended at {v["controlEnd"]} UTC. The eight passes then gave a greedy interval of {v["controlSamples"]} across all 12 prompts. It rounds to the same limits as the first four-prompt result.</p>
<p>Each control pass supplied 12 greedy and 12 sampled runs. The base model sampled four prompts with three seeds each. Uncensored sampled all 12 prompts with one seed. The block calculation uses both modes.</p>
<p>The amendment specified two base model blocks for this control. We recalculated their 95% interval as {v["controlBaseCI"]}. The saved analysis added one Uncensored pass per version as a third block. It reported {v["controlBlocksCI"]}. Both block intervals include zero.</p>
{table("Base model on the four original prompts · tok/s", ["Test", "Lowest", "Highest", "Pooled"], v["originalRanges"])}
<p>Version A used the old 65,536-entry list. Version B used the 49,152-entry frequency list. The first two rates show the range across four passes per version. The pooled rate divides total tokens by total decode time. The observed changes of {v["exp11_anchor_t0_base"]} and {v["exp11_anchor_t1_base"]} could reflect timing variation.</p>
{table("Generated tokens present in each list before adding prompt tokens", ["Sample", "Total", "Old", "New"], v["coverageRows"])}
<p>Divide each list’s count by the total in the same row. The combined sample gives {v["oldCoverage"]} for the old list and {v["newCoverage"]} for the new one. Figure 3 measures agreement on the top 16 candidates in a separate test.</p>
{table("Generated tokens present before and after adding input tokens", ["Test", "Total", "Old", "New"], v["coverageHits"])}
{table("Coverage before and after the input rule", ["Test", "Tokens", "Old", "New"], v["coverageTests"])}
<p>The old list has 65,536 entries. The new frequency list has 49,152. Before processing the input, only the original list entries count. The drafter can add up to 2,048 distinct input tokens absent from the list. If more than 5% of input tokens are non-ASCII, it uses the full vocabulary. Then every output token counts toward coverage after input processing.</p>
<p>Each row compares the two lists on the same generated tokens. The new list had to equal or exceed the old rate in every row. Only the second measure counted for multilingual coverage. Both lists also had to use the full vocabulary on the same prompts.</p>
<p>The mixed set includes code, math and {v["formatSamples"]} tasks with a fixed output format. Those four tasks had no separate pass criterion. After input processing, the old list missed {v["formatOldMiss"]} of their {v["formatSize"]} tokens. The new list missed {v["formatNewMiss"]}.</p>
{table("Draft positions with the same top 16 candidates as the full vocabulary", ["List", "Chat mix", "Code", "Mixed set"], v["candidateRows"])}
<p>Each draft position counts one drafter row. When a round ends early, a later round can propose tokens for some of the same positions. Compare the two methods at 32,768 entries and again at 49,152. For the adoption test, each frequency list had to match or exceed the old 65,536-entry list in all three columns. The mixed set includes {v["formatSamples"]} fixed-format tasks that differ from the structured tasks in the chat mix.</p>
<p>We originally required fallback on all 24 native-language prompts. Even the old list failed that rule. With the revised rule, only the 49,152-entry frequency list passed coverage. The separate requirement for code alone left those decisions unchanged.</p>
<p>Both shorter frequency lists failed coverage on the mixed set before we added input tokens. The 32,768-entry frequency list covered {v['mixed32Hits']} of {v['mixedTokens']} tokens against {v['mixedOldHits']} for the old 65,536-entry list. We kept the 32,768-entry list in the candidate test for comparison.</p>
<p>The plan gave the 32,768-entry frequency list priority over 49,152 if both passed. It reserved the 24,576-entry list for reference only. The old 32,768-entry list was a comparison. The old 65,536-entry list set the minimum rates.</p>
<p>For the four-user forecast, convert {v["forecastMs"]} ms to seconds. Divide {v["shortRatio"]} or {v["longRatio"]} tokens per round by that time. The results are {v["raw"]} and {v["deliveredRate"]} tok/s per user. No four-user service test confirmed either estimate.</p>
{records("exp12a-nvfp4/summary.json", "exp13a-probe/summary.json", "/expert_union_and_latency.json", "exp14-run3/summary.json", "/g1-analysis.json", "/g1_confirmation_rule.json", "/g1-8pass-analysis.json", "/f3_analysis.py", *(f"/g1-{label}.json" for label in ("A1", "A2", "B1", "B2", "Au", "Bu")), *(f"/g1b2-{label}.json" for label in ("A3", "A4", "B3", "B4")), "/f1_f2_preregistration.json", "/f1_f2_f3_amendment.json", "/fullhead-control-base.json", "/fullhead-control-uncensored.json", "/short_width_acceptance.json", "/sweeps_and_generalization.json", "/shortlist_eval.py", "/shortlist_offline_eval.json", "/shortlist_paired_eval.json", *(f"/f3-{arm}{i}.json" for arm in "AB" for i in range(1, 5)))}
</main></body></html>
"""


def site_files(site):
    writing = site / "src/pages/writing"
    index = writing / "index.astro"
    idx = index.read_text()
    template = (writing / (SLUGS[2] + ".astro")).read_text()
    fn = template[template.index("function themeSvg") : template.index("const fig1 =")]
    for p, slug in enumerate(SLUGS, 1):
        md = manuscript(p, slug)
        article = writing / (slug + ".astro")
        pdf = HERE / (slug + ".pdf")
        info = subprocess.check_output(["pdfinfo", pdf], text=True)
        pages = int(re.search(r"Pages:\s+(\d+)", info)[1])
        kb = int(pdf.stat().st_size / 1024 + 0.5)
        desc = escape(resolve(TEASERS[p - 1]))
        title = re.search(r'^subtitle: "(.+)"', md, re.M)[1]
        idx = replace_once(
            r'(<a class="series-part__link" href="/writing/'
            + slug
            + r'/">.*\n\s*<p class="series-part__desc">).*?</p>',
            lambda m: m[1] + desc + "</p>",
            idx,
        )
        idx = replace_once(
            r'href="/papers/' + slug + r'.pdf">PDF \([^)]+\)',
            f'href="/papers/{slug}.pdf">PDF ({pages} pp, {kb} KB)',
            idx,
        )
        current = article.read_text()
        top = current[: current.index("</header>") + len("</header>")] + "\n\n    "
        top = (
            top[: top.index("function themeSvg")]
            + fn
            + top[top.index("const fig1 =") :]
        )
        top = replace_once(
            r'(<p class="essay-eyebrow">).*?</p>',
            f'<p class="essay-eyebrow">Part {"I" * p} &middot; Apple Silicon Inference</p>',
            top,
        )
        top = replace_once(r'description="[^"]*"', f'description="{desc}"', top)
        top = replace_once(
            r'<p class="essay-subtitle">.*?</p>',
            f'<p class="essay-subtitle">{escape(title)}</p>',
            top,
        )
        top = replace_once(
            r"\d+ pages &middot; \d+ KB", f"{pages} pages &middot; {kb} KB", top
        )
        top = re.sub(r" \([\d.]+ tok/s\)", "", top)
        bottom = current[current.index('<footer class="essay-colophon">') :]
        bottom = replace_once(
            r'(<p class="essay-colophon__title">).*?</p>\s*<p>.*?</p>',
            lambda m: m[1]
            + 'Series</p>\n        <p><a href="#contents">Back to the contents</a></p>',
            bottom,
        )
        links = "".join(f'<a href="#{k}">{label}</a>' for k, label in NAV[p - 1])
        nav = f'<nav id="contents" class="essay-contents" aria-label="In this article">{links}</nav>'
        result = (
            top
            + nav
            + '\n    <div class="essay-body">\n'
            + keep_anchors(web_body(md), p)
            + "\n\n      "
            + bottom
        )
        ids = re.findall(r' id="([^"]+)"', result)
        require(len(set(ids)) == len(ids), slug + " duplicate id")
        require(
            set(re.findall(r'href="#([^"]+)"', result)) <= set(ids),
            slug + " broken jump link",
        )
        yield article, result.encode()
        yield site / "public/papers" / pdf.name, pdf.read_bytes()
        for key, name in FIGS.items():
            if int(key[0]) == p:
                svg = HERE / "figures" / (name + ".svg")
                yield site / "src/assets/writing" / slug / svg.name, svg.read_bytes()
    yield site / "public/papers/metal-evidence.html", evidence_index().encode()
    yield index, idx.encode()


def site_receipt(site, files):
    index = site / "src/pages/writing/index.astro"
    parts = re.findall(r'<li class="series-part">.*?</li>', files[index].decode(), re.S)
    require(len(parts) == len(SLUGS), "series index changed")
    hashes = {
        str(file.relative_to(site)): sha256(data).hexdigest()
        for file, data in files.items()
        if file != index
    }
    glossary = "src/pages/writing/glossary.astro"
    hashes[glossary] = digest(site / glossary)
    record = {"publication_sha256": digest(LOCK), "files": hashes, "parts": parts}
    return (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()


def sync(site, write):
    files = dict(site_files(site))
    files[site / "scripts/writing-evidence.json"] = site_receipt(site, files)
    for path, data in files.items():
        if not path.exists() or path.read_bytes() != data:
            require(write, "Stale site file: " + str(path))
            path.write_bytes(data)


def reviewed():
    paths = [HERE / "evidence.py", HERE / "publish.py", HERE / "pdf_navigation.py"] + [
        HERE / (s + ".md.in") for s in SLUGS
    ]
    return {str(p.relative_to(HERE)): digest(p) for p in paths}


def outputs():
    paths = (
        [HERE / (s + ".pdf") for s in SLUGS]
        + [HERE / (s + ".preview.html") for s in SLUGS]
        + [HERE / "figures" / (s + ".pdf") for s in FIGS.values()]
    )
    return {str(p.relative_to(HERE)): digest(p) for p in paths}


def numbers(text):
    text = re.sub(r",(?=\s|$)", "", text.replace("−", "-").replace("–", "-"))
    return Counter(re.findall(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+|/\d+)?%?(?!\w)", text))


def check_pdf(part, md, text):
    body = md.split("---\n", 2)[2]
    for filename in re.findall(r"`([\w.-]+\.(?:json(?:\.gz)?|html))`", body):
        require(filename in text, f"Part {part} split or missing filename: {filename}")
    # Strip paths, links and figure attributes before comparing visible quantities.
    body = re.sub(
        r"\([^)]*\)\{#fig[^}]+\}|\[[^\]]*\]\(http[^)]+\)|\{#[^}]+\}", "", body
    )
    expected = numbers(body)
    for k, ch in CHARTS.items():
        if int(k[0]) == part:
            _, marks = axis_ends(ch)
            expected.update(tick_label(v, ch).replace("−", "-") for v in marks)
            for row in ch["data"]:
                expected.update(format(v, ch["fmt"]) for v in row)
    actual = numbers(text)
    require(not expected - actual, f"Part {part} missing numbers: {expected - actual}")
    extra = [x for x in actual - expected if "." in x or "%" in x]
    require(not extra, f"Part {part} unexpected measurements: {extra}")
    # Match the reviewed Two-Ink Riso Reader page count. Poppler ends each page with FF.
    planned = PLANNED_PAGES[part]
    pages = text.count("\f")
    require(pages == planned, f"Part {part} unplanned page count: {pages} vs {planned}")


def candidate(site=None):
    """Print a candidate record for comparison. Never replace the lock automatically."""
    review = {
        "inputs": SOURCES,
        "reviewed": reviewed(),
        "outputs": outputs(),
        "values": VALUES,
        "charts": CHARTS,
    }
    if site:
        review["website"] = {
            p.name: sha256(data).hexdigest()
            for p, data in site_files(site)
            if p.suffix in (".astro", ".html") and p.name != "index.astro"
        }
        review["website"]["glossary.astro"] = digest(
            site / "src/pages/writing/glossary.astro"
        )
    return json.loads(json.dumps(review))


def verify(site=None):
    lock = json.loads(LOCK.read_text())
    check_inputs(lock)
    proof = candidate(site)
    for field in proof:
        require(proof[field] == lock.get(field), "Review required for " + field)

    for num, slug in enumerate(SLUGS, 1):
        md = manuscript(num, slug)
        require((HERE / (slug + ".md")).read_text() == md, slug + " text drift")
        pdf_path = HERE / (slug + ".pdf")
        text = subprocess.check_output(
            ["pdftotext", "-layout", pdf_path, "-"], text=True
        )
        check_pdf(num, md, text)
        series_engine.repair_and_check_pdf(
            pdf_path,
            expected_footer=f"Apple Silicon Inference — Part {'I' * num}",
            evidence_url=f"https://shriramsunder.com/papers/metal-evidence.html#part-{'i' * num}",
            contact_urls=["shriramsunder.com", "github.com/tranquilo12/mlx-dspark"],
            check_only=True,
        )
    for key, name in FIGS.items():
        require(
            (HERE / "figures" / (name + ".svg")).read_text()
            == draw(CHARTS[key], themed=True),
            name + " graphic drift",
        )
    if site:
        import sync_site  # noqa: PLC0415

        sync_site.sync_site(site, write=False)
    print(
        f"Verified {len(SOURCES)} evidence files, {len(SLUGS)} articles and PDFs, and {len(FIGS)} figure pairs."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        choices=["draft", "figures", "build", "sync", "verify", "record"],
        default="verify",
    )
    parser.add_argument("--site", type=Path, help="Local shriramsunder-site checkout")
    args = parser.parse_args()
    collect()
    if args.action == "record":
        print(json.dumps(candidate(args.site), indent=2, ensure_ascii=False))
    elif args.action == "draft":
        draft()
    elif args.action == "figures":
        figures()
    elif args.action == "build":
        build()
    elif args.action == "sync":
        if not args.site:
            parser.error("sync requires --site")
        verify()
        lock = json.loads(LOCK.read_text())
        require(
            candidate(args.site)["website"] == lock.get("website"),
            "Unreviewed web output",
        )
        import sync_site  # noqa: PLC0415

        sync_site.sync_site(args.site, write=True)
        verify(args.site)
    else:
        verify(args.site)


if __name__ == "__main__":
    main()
