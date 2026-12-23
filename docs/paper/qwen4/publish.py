"""Build, lock, and verify Series 2 (Qwen4-35B-A3B on Metal, Part I) using Next Chapter Horizon."""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
if str(PAPER_DIR) not in sys.path:
    sys.path.append(str(PAPER_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
elif sys.path[0] != str(HERE):
    sys.path.remove(str(HERE))
    sys.path.insert(0, str(HERE))

import evidence  # noqa: E402
from series_engine import (  # noqa: E402
    build_html_preview,
    build_riso_pdf,
    check_pdf_numbers,
    check_privacy,
    digest,
    draw_chart,
    pdf_meta,
    render_manuscript,
    repair_and_check_pdf,
    require,
    save_figure_pair,
    write_site_bundle,
)

SLUG = "qwen4-35b-a3b-on-metal"
SERIES_ID = "qwen4-metal"
SERIES_TITLE = "Qwen4-35B-A3B on Metal"
SERIES_SUBTITLE = "Carrying Inkling’s fused Metal kernels, DFlash 2 drafting, and shortlisting to a 43 GB hybrid model"
WRITING_STYLE = "riso-reader"
WRITING_SCENE = ""
EXPECTED_FOOTER = "Qwen4-35B-A3B on Metal · Experiments 16–19"
EVIDENCE_URL = "https://shriramsunder.com/papers/qwen4-evidence.html"

TEMPLATE = HERE / f"{SLUG}.md.in"
MD_OUT = HERE / f"{SLUG}.md"
PDF_OUT = HERE / f"{SLUG}.pdf"
PREVIEW_HTML = HERE / f"{SLUG}.preview.html"
EVIDENCE_HTML = HERE / "qwen4-evidence.html"
SITE_BUNDLE = HERE / "site_bundle.json"
LOCK_FILE = HERE / "publication.lock.json"
FIG_DIR = HERE / "figures"

# Order matches chronological @figure occurrences inside qwen4-35b-a3b-on-metal.md.in.
FIGURES_MAP: list[tuple[str, str]] = [
    ("12", "qwen4-fig2-moe-and-width"),
    ("13", "qwen4-fig3-context-scaling"),
    ("11", "qwen4-fig1-progression"),
    ("14", "qwen4-fig4-raw-probe"),
]

GLOSSARY_TERMS = [
    {"id": "gloss-gdn", "term": "Gated DeltaNet (GDN)", "summary": "Linear-attention recurrence occupying 30 of Qwen4's 40 layers with fixed-size state."},
    {"id": "gloss-qsa", "term": "Sparse Attention (QSA)", "summary": "Block-selected sparse attention placed every fourth layer (10 of 40 layers)."},
    {"id": "gloss-ple", "term": "Per-Layer Embeddings (PLE)", "summary": "N-gram lookup embedding at layer 2 requiring exact rollback on rejected tokens."},
    {"id": "gloss-hc", "term": "Hyper-Connections (HC=4)", "summary": "Four parallel residual streams mixed and normalized around each block."},
    {"id": "gloss-tapa", "term": "Tap A", "summary": "Captures primary attention hyper-connection outputs at 0-indexed layers 20, 24, 28, 32, and 36."},
    {"id": "gloss-frspec", "term": "Draft-vocabulary shortlist (FR-Spec)", "summary": "65,536-entry drafter token list (26.4% of 248,320) combining merge rank, codebook norm, and anchors."},
    {"id": "gloss-oracle", "term": "Clean-room oracle", "summary": "Independent float32 reference scorer auditing candidate token probabilities."},
    {"id": "gloss-gib-gb", "term": "Gibibytes (GiB) vs gigabytes (GB)", "summary": "Binary 2^30 GiB telemetry units versus decimal 10^9 GB weight sizes."},
]


def render_evidence_html(sources: dict[str, dict[str, str]], v: dict[str, str]) -> str:
    """Emit standalone aggregate evidence and SHA-256 index without raw trial dumps."""

    def table(caption: str, headers: list[str], rows: list[tuple[str, ...]]) -> str:
        th = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
        body = []
        for row_head, *vals in rows:
            cells = "".join(f"<td>{escape(str(val))}</td>" for val in vals)
            body.append(f'<tr><th scope="row">{escape(row_head)}</th>{cells}</tr>')
        return f'<div class="table-wrap"><table><caption>{escape(caption)}</caption><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'

    def hash_rows() -> str:
        parts = []
        for rel, meta in sorted(sources.items()):
            parts.append(
                f"<dt>{escape(rel)}</dt><dd><code>{escape(meta['sha256'])}</code>"
                f" · fields: {escape(meta['fields'])}</dd>"
            )
        return "<dl>" + "".join(parts) + "</dl>"

    stages = table(
        "Guarded 35-block ABBA progression (primary mean n = 20, T=1; champion token-weighted pooled: "
        f"{v['ch_tok_pool_a']} → {v['ch_tok_pool_b']} tok/s, {v['ch_tok_pool_ratio']}; arm IDs: stock-m1, bf16-m6, bf16-frspec-m6, turbo-bf16-m6, turbo-bf16-frspec-m6; "
        "Max A/A offset is the largest between-arm mean gap across retained controls)",
        ["Stage", "Ref", "Cand", "Geo (95% CI)", "Max A/A offset"],
        [
            ("Exp 18 confirm", v["e18c_a"], v["e18c_b"], f"{v['e18c_geo']} {v['e18c_ci']}", v["e18c_noise"]),
            ("Exp 18 turbo", v["e18t_a"], v["e18t_b"], f"{v['e18t_geo']} {v['e18t_ci']}", v["e18t_noise"]),
            ("Exp 19 champion", v["ch_a"], v["ch_b"], f"{v['ch_geo']} {v['ch_ci']}", v["ch_noise"]),
        ],
    )
    workloads = table(
        "Exp 19 champion per-workload breakdown (T=1, 5 seeds each)",
        ["Workload", "Stock tok/s", "Champion tok/s", "Geo-mean", "95% CI"],
        [
            ("Math reasoning (512)", v["ch_math_a"], v["ch_math_b"], v["ch_math_x"], v["ch_math_ci"]),
            ("Short code (512)", v["ch_sc_a"], v["ch_sc_b"], v["ch_sc_x"], v["ch_sc_ci"]),
            ("Long code (4,096)", v["ch_lc4_a"], v["ch_lc4_b"], v["ch_lc4_x"], v["ch_lc4_ci"]),
            ("Long code (16,384)", v["ch_lc16_a"], v["ch_lc16_b"], v["ch_lc16_x"], v["ch_lc16_ci"]),
            ("Chat prose (512)", v["ch_chat_a"], v["ch_chat_b"], v["ch_chat_x"], v["ch_chat_ci"]),
        ],
    )
    scaling = table(
        "Exp 19 context scaling (seed 42, 512 to 32,768 tokens)",
        ["Context", "Stock T1", "Champion T1", "Ratio", "Champion T0", "Peak GPU GiB"],
        [
            ("512", v["sc_512_s"], v["sc_512_c"], v["sc_512_x"], v["sc_512_g"], v["sc_512_m"]),
            ("4,096", v["sc_4K_s"], v["sc_4K_c"], v["sc_4K_x"], v["sc_4K_g"], v["sc_4K_m"]),
            ("8,192", v["sc_8K_s"], v["sc_8K_c"], v["sc_8K_x"], v["sc_8K_g"], v["sc_8K_m"]),
            ("16,384", v["sc_16K_s"], v["sc_16K_c"], v["sc_16K_x"], v["sc_16K_g"], v["sc_16K_m"]),
            ("32,768", v["sc_32K_s"], v["sc_32K_c"], v["sc_32K_x"], v["sc_32K_g"], v["sc_32K_m"]),
        ],
    )
    raw = table(
        "Exp 19 raw_probe (n = 25, T=1.0, top_p=1.0, top_k=0)",
        ["Workload", "Mean excess NLL", "95% CI"],
        [
            ("Short code (512)", v["rp_sc_m"], v["rp_sc_ci"]),
            ("Math reasoning (512)", v["rp_math_m"], v["rp_math_ci"]),
            ("Chat prose (512)", v["rp_chat_m"], v["rp_chat_ci"]),
            ("Long code (16,384)", v["rp_lc16_m"], v["rp_lc16_ci"]),
            ("Long code (4,096)", v["rp_lc4_m"], v["rp_lc4_ci"]),
            ("Overall (n = 25)", v["rp_mean"], v["rp_ci"]),
        ],
    )
    guards_data = json.loads(v["guard_verdicts_json"])
    guard_rows = "".join(
        f'<tr><th scope="row">{escape(g["stage"])}<code class="guard-path">{escape(g["path"])}</code></th>'
        f"<td>{escape(str(g['ok']).lower())}</td>"
        f"<td>{escape(str(g['violations']))}</td></tr>"
        for g in guards_data
    )
    guards = (
        '<div class="table-wrap"><table>'
        '<caption>Hardware guard verdicts for the eight published runs (Experiments 18–19; all 8 selected runs passed with ok = true and zero violations; of 29 archived guard records, 17 earlier failed or aborted attempts with ok = false, including 7 with hardware guard violations, and 4 diagnostic passes supplying no published timing were excluded, along with one unguarded 34-block confirm run)</caption>'
        '<thead><tr><th scope="col">Stage and record</th><th scope="col">ok</th><th scope="col">violations</th></tr></thead>'
        f"<tbody>{guard_rows}</tbody></table></div>"
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4-35B-A3B on Metal · Evidence index</title>
<style>
:root {{color-scheme:light dark;--line:color-mix(in srgb,currentColor 24%,transparent);--link:light-dark(#245a48,#9cd2be)}}
body {{max-width:52rem;margin:auto;padding:2rem 5vw 5rem;font:1.0625rem/1.5 Georgia,serif;font-variant-numeric:tabular-nums}}
h1,h2 {{font-size:1.35rem;line-height:1.25}} h2 {{margin:2.2rem 0 .6rem}}
p {{margin:.6rem 0}} a,summary {{color:var(--link);text-underline-offset:.2em}}
details,table {{font:normal .88rem/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}}
.table-wrap {{overflow-x:auto;max-width:100%}}
table {{border-collapse:collapse;width:100%;margin:1rem 0}}
@media (max-width:430px) {{ table {{font-size:.76rem}} td,th {{padding-inline:.18em}} }}
.scroll-cue {{font:italic .82rem/1.35 system-ui,sans-serif;opacity:.78;margin:.3rem 0 .2rem}}
@media (min-width:601px) {{ .scroll-cue {{display:none}} }}
caption {{text-align:left;padding-bottom:.45em}}
td,th {{border-block:1px solid var(--line);text-align:right;padding:.35em .2em .35em .55em}}
th:first-child {{text-align:left;padding-left:0}} tbody th {{font-weight:400}} td {{white-space:nowrap}}
code,dt,dd {{overflow-wrap:anywhere}} dd {{margin:0 0 .75em}}
.guard-path {{display:block;font-size:.72rem;opacity:.75;overflow-wrap:anywhere;font-weight:400;margin-top:.15em}}
</style></head><body><main>
<h1>Qwen4-35B-A3B on Metal · Evidence index</h1>
<p>Aggregate inputs and SHA-256 fingerprints for Series II (Experiments 16–19). GPU memory peaks are binary GiB (1 GiB = 1,073,741,824 bytes); model weights are {escape(v["tgt_disk_gb"])} GB decimal ({escape(v["tgt_disk_gib"])} GiB binary). No raw trial transcripts or machine-specific paths are published here.</p>
<h2 id="part-i"><a href="/writing/qwen4-35b-a3b-on-metal/">Series II · Qwen4-35B-A3B on Metal</a></h2>
<p class="scroll-cue">Scroll tables horizontally on narrow screens.</p>
{stages}
{workloads}
{scaling}
<p><strong>Locked quality contract (<code>quality.json</code>):</strong> Tier 1 GPU parity, Tier 2 float32 oracle fidelity through 16K, Tier 3 greedy/primary checks, and Tier 4 McNemar’s test passed, while <strong>Tier 3 failed in the locked record</strong> (<code>tier3.passed = false</code>, <code>all_tiers_passed = false</code>; unrestricted <code>n = 5</code> mean {escape(v["q_t3_raw5_mean"])}, 95% CI [{escape(v["q_t3_raw5_lo"])}, {escape(v["q_t3_raw5_hi"])}], lower bound &gt; +0.05 nats). The expanded <code>n = 25</code> probe below spans zero yet fails +0.05 non-inferiority; Tier 4 QA missed its separate −2 pp non-inferiority bound ({escape(v["q_t4_ci_pp"])}).</p>
{raw}
<p>Tier 4 discordant item (36-item visible QA, 29 → 28, McNemar two-sided p = {escape(v["q_t4_p2"])}): <code>{escape(v["q_t4_disc_id"])}</code>.</p>
{guards}
<details><summary>Source files and SHA-256 hashes ({len(sources)} files)</summary>{hash_rows()}</details>
</main></body></html>
"""


def _reviewed_hashes() -> dict[str, str]:
    paths = [PAPER_DIR / "series_engine.py", HERE / "evidence.py", HERE / "publish.py", TEMPLATE]
    return {str(p.relative_to(PAPER_DIR)): digest(p) for p in paths}


def _output_hashes() -> dict[str, str]:
    paths = [MD_OUT, PDF_OUT, EVIDENCE_HTML, SITE_BUNDLE] + [
        FIG_DIR / f"{stem}.{ext}" for _, stem in FIGURES_MAP for ext in ("svg", "pdf")
    ]
    return {str(p.relative_to(HERE)): digest(p) for p in paths}


def _write_figures(charts: dict[str, dict]) -> None:
    for key, stem in FIGURES_MAP:
        save_figure_pair(FIG_DIR, stem, charts[key])


def _write_bundle(v: dict[str, str]) -> dict:
    pages, kb = pdf_meta(PDF_OUT)
    parts = [
        {
            "part": 1,
            "slug": SLUG,
            "title": SERIES_TITLE,
            "subtitle": SERIES_SUBTITLE,
            "description": (
                f"Can Inkling’s fused Metal kernels, DFlash 2 drafting, and shortlisting carry over to a {v['tgt_disk_gb']} GB hybrid model? "
                f"On Qwen4-35B-A3B, they lifted primary decode from {v['ch_a']} to {v['ch_b']} tok/s ({v['ch_geo']} geo-mean) with flat 32K memory, "
                f"though timed math stayed inside reasoning and Tier 3 failed its unrestricted sampling gate."
            ),
            "pdf": {
                "filename": PDF_OUT.name,
                "pages": pages,
                "kb": kb,
                "sha256": digest(PDF_OUT),
            },
            "figures": [
                {"key": key, "svg": f"figures/{stem}.svg", "sha256": digest(FIG_DIR / f"{stem}.svg")}
                for key, stem in FIGURES_MAP
            ],
            "evidence_anchor": "#part-i",
        }
    ]
    return write_site_bundle(
        SITE_BUNDLE,
        series_id=SERIES_ID,
        series_title=SERIES_TITLE,
        series_subtitle=SERIES_SUBTITLE,
        writing_style=WRITING_STYLE,
        writing_scene=WRITING_SCENE,
        parts=parts,
        evidence_html=EVIDENCE_HTML,
        glossary_terms=GLOSSARY_TERMS,
    )


def draft() -> None:
    sources, values, charts = evidence.collect()
    _write_figures(charts)
    md = render_manuscript(TEMPLATE, values, charts, FIGURES_MAP)
    ev_html = render_evidence_html(sources, values)
    check_privacy({MD_OUT.name: md, EVIDENCE_HTML.name: ev_html})
    MD_OUT.write_text(md, encoding="utf-8")
    EVIDENCE_HTML.write_text(ev_html, encoding="utf-8")


def build() -> None:
    draft()
    _, values, charts = evidence.collect()
    build_riso_pdf(
        MD_OUT,
        PDF_OUT,
        writing_style=None,
        profile="digital",
        expected_footer=EXPECTED_FOOTER,
        evidence_url=EVIDENCE_URL,
    )
    build_html_preview(MD_OUT, PREVIEW_HTML)
    md = MD_OUT.read_text(encoding="utf-8")
    check_pdf_numbers(
        md,
        PDF_OUT,
        charts,
        label=SLUG,
        ordered_charts=[charts[k] for k, _ in FIGURES_MAP],
    )
    _write_bundle(values)
    pages, kb = pdf_meta(PDF_OUT)
    print(f"Built {PDF_OUT.name}: {pages} pages, {kb} KB.")


def candidate() -> dict:
    sources, values, charts = evidence.collect()
    return {
        "inputs": sources,
        "reviewed": _reviewed_hashes(),
        "outputs": _output_hashes(),
        "values": values,
        "charts": charts,
    }


def record() -> None:
    print(json.dumps(candidate(), indent=2, ensure_ascii=False))


def verify() -> None:
    lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    proof = candidate()
    for field in ("inputs", "reviewed", "outputs", "values", "charts"):
        require(proof[field] == lock.get(field), f"Review required for {field}")
    sources, values, charts = evidence.collect()
    expected_md = render_manuscript(TEMPLATE, values, charts, FIGURES_MAP)
    require(MD_OUT.read_text(encoding="utf-8") == expected_md, f"{SLUG}.md text drift")
    expected_ev = render_evidence_html(sources, values)
    require(EVIDENCE_HTML.read_text(encoding="utf-8") == expected_ev, "qwen4-evidence.html drift")
    for key, stem in FIGURES_MAP:
        svg_path = FIG_DIR / f"{stem}.svg"
        require(svg_path.read_text(encoding="utf-8") == draw_chart(charts[key], themed=True), f"{stem}.svg drift")
    check_privacy(
        {
            MD_OUT.name: expected_md,
            EVIDENCE_HTML.name: expected_ev,
            **{f"{stem}.svg": (FIG_DIR / f"{stem}.svg").read_text(encoding="utf-8") for _, stem in FIGURES_MAP},
        }
    )
    repair_and_check_pdf(
        PDF_OUT,
        expected_footer=EXPECTED_FOOTER,
        evidence_url=EVIDENCE_URL,
        contact_urls=["shriramsunder.com", "github.com/tranquilo12/mlx-dspark"],
        check_only=True,
    )
    check_pdf_numbers(
        expected_md,
        PDF_OUT,
        charts,
        label=SLUG,
        ordered_charts=[charts[k] for k, _ in FIGURES_MAP],
    )
    pages, kb = pdf_meta(PDF_OUT)
    print(
        f"Verified {len(sources)} evidence files, 1 Two-Ink Riso Reader article/PDF ({pages} pp, {kb} KB), "
        f"and {len(FIGURES_MAP)} figure pairs."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        choices=["draft", "figures", "build", "record", "verify"],
        default="verify",
    )
    args = parser.parse_args()
    if args.action == "figures":
        _, _, charts = evidence.collect()
        _write_figures(charts)
    elif args.action == "draft":
        draft()
    elif args.action == "build":
        build()
    elif args.action == "record":
        record()
    else:
        verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
