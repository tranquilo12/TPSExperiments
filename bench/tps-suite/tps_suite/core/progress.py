"""Small Qwen4 plot snapshots. Call only between complete A/B/B/A blocks."""

from __future__ import annotations

import math
from html import escape
from pathlib import Path
from statistics import mean

from tps_suite.core import comparison as pairs, results

# Special tokens of the pinned Qwen4 tokenizer. The math prompt opens <think>.
OPEN, CLOSE = 248068, 248069
EOS = (248044, 248046)
LABELS = dict(
    zip(pairs.WORKLOADS, ("Short code", "Code · 4K", "Code · 16K", "Math", "Chat"), strict=True)
)
EVERY = 5


def visible_counts(ids, *, reasoning):
    visible = hidden = 0
    for token in ids:
        if token in EOS:
            break
        if token in (OPEN, CLOSE):
            reasoning = token == OPEN
        elif reasoning:
            hidden += 1
        else:
            visible += 1
    return visible, hidden


def _trial_stats(runs, math_prompt):
    counts = [visible_counts(t["token_ids"], reasoning=math_prompt) for t in runs]
    rounds = [item for t in runs for item in t["rounds"]]
    telemetry = [t.get("trial_telemetry") for t in runs]
    mhz = [t["gpu_freq_mhz_mean"] for t in telemetry if t and t.get("gpu_freq_mhz_mean")]
    return dict(
        decode=mean(t["decode_tps"] for t in runs),
        with_prefill=mean(t["e2e_tps"] for t in runs),
        prefill_ms=mean(t["ttft_ms"] for t in runs),
        emitted_per_round=mean(r["emitted_tokens"] for r in rounds),
        verify_ms=mean(r["verify_ms"] for r in rounds),
        draft_ms=mean(r["draft_ms"] for r in rounds),
        accepted_per_round=mean(r["accept_len"] for r in rounds),
        trial_mhz=mean(mhz) if len(mhz) == len(runs) else None,
        trials=len(runs),
        visible_tokens=sum(v for v, h in counts),
        reasoning_tokens=sum(h for v, h in counts),
        visible_completions=sum(
            v > 0 and t["token_ids"][-1] in EOS for t, (v, h) in zip(runs, counts, strict=True)
        ),
    )


def snapshot(rows, *, source, legacy=False):
    if not rows:
        raise ValueError("No paired blocks")
    complete = len(rows) == len(pairs.SCHEDULE)
    pairs.validate(rows, complete=complete, legacy=legacy)
    workloads = {}
    for wk in pairs.WORKLOADS:
        selected = [r for r in rows if r["workload"] == wk and r["mode"] == "primary"]
        if selected:
            workloads[wk] = {
                arm: _trial_stats(
                    [r["runs"][arm + i] for r in selected for i in ("1", "2")],
                    wk == "math_reasoning-512",
                )
                for arm in ("A", "B")
            }
    drift_b = max(
        100 * abs(r["runs"]["B2"]["decode_tps"] / r["runs"]["B1"]["decode_tps"] - 1) for r in rows
    )
    return dict(
        source=source,
        legacy=legacy,
        blocks=len(rows),
        total=len(pairs.SCHEDULE),
        block_ids=[pairs.key(r) for r in rows],
        arm_a=rows[0]["arm_a"],
        arm_b=rows[0]["arm_b"],
        retries=None if legacy else sum(r["attempts"] - 1 for r in rows),
        max_drift_a=max(r["drift_pct"] for r in rows),
        max_drift_b=drift_b,
        min_coverage=min(r["telemetry"]["sample_coverage"] for r in rows),
        workloads=workloads,
        statistics=pairs.summarize(rows, legacy=legacy) if complete else None,
    )


_STYLE = """
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#202124);font:14px/1.45 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
main{--soft:color-mix(in srgb,currentColor 72%,transparent);--rule:color-mix(in srgb,currentColor 19%,transparent);--focus:color-mix(in srgb,var(--chart-1,#386c70) 55%,currentColor)}
p{margin:0} h2{font-size:17px;line-height:1.3;margin:0 0 5px;font-weight:600}
.meta,footer,small,thead,caption{font-size:12px;color:var(--soft)}
table{width:100%;table-layout:fixed;border-collapse:collapse;margin:12px 0}
th,td{text-align:right;font-weight:400;padding:6px 0;vertical-align:middle}
th:first-child{text-align:left;width:17%}
thead,tbody tr:last-child{border-bottom:1px solid var(--rule)}
thead th{vertical-align:bottom;line-height:1.3}
th:nth-child(2){width:34%}
th:nth-child(3), th:nth-child(5){width:12%}
th:nth-child(4){width:14%}
th:nth-child(6){width:11%}
span.plot{position:relative;display:block;height:18px}
i{display:block;position:absolute;left:0;height:5px;background:var(--soft);top:2px}
i.b{top:11px;background:var(--focus)}
strong{color:var(--focus);font-weight:600}
caption{text-align:left;caption-side:bottom;padding-top:7px}
footer{padding-top:6px;border-top:1px solid var(--rule);overflow-wrap:anywhere}
footer p+p{margin-top:4px}
@media(max-width:565px){td,tbody th{font-size:12px}th:first-child{width:25%}th:nth-child(2){width:26%}th:nth-child(3){width:15%}th:nth-child(4){width:17%}th:nth-child(5){width:17%}.extra{display:none}}
"""


def html(data):
    w = data["workloads"]
    scale = max([100] + [item[arm]["decode"] for item in w.values() for arm in ("A", "B")])
    scale = math.ceil(scale / 10) * 10
    status = "Archive replay" if data["legacy"] else "Provisional timings"
    a, b = (escape(data[k]["label"]) for k in ("arm_a", "arm_b"))
    summary = data["statistics"]
    headline = f"{data['blocks']} of {data['total']} blocks"
    if summary:
        p = summary["primary"]
        headline = (
            f"{p['a_pooled_decode_tps']:.2f} → {p['b_pooled_decode_tps']:.2f} tok/s · Primary mean"
        )
    rows = []
    for key, label in LABELS.items():
        if key not in w:
            rows.append(
                f'<tr><th>{label}</th><td colspan="5"><small>No sampled pairs yet</small></td></tr>'
            )
            continue
        x, y = w[key]["A"], w[key]["B"]
        first, second = x["decode"], y["decode"]
        rows.append(f"""<tr><th>{label}</th><td><span class="plot" aria-hidden="true">
            <i style="width:{100 * first / scale:.3f}%"></i><i class="b" style="width:{100 * second / scale:.3f}%"></i>
            </span></td><td>{first:.1f}</td><td><strong>{second:.1f}</strong></td>
            <td>{y["with_prefill"]:.1f}</td><td class="extra">{y["emitted_per_round"]:.2f}</td></tr>""")
    note = (
        "The primary mean excludes chat. Each workload uses five seeds."
        if summary
        else "Partial data. The primary mean requires all blocks."
    )
    if "math_reasoning-512" in w:
        m = w["math_reasoning-512"]["B"]
        note += f" B finished {m['visible_completions']} of {m['trials']} math trials with a visible answer."
    detail = ""
    if summary:
        p = summary["workload_bootstrap"]
        detail = f"<p>Paired geometric mean {p['geo_mean_ratio']:.3f}× · 95% interval {p['ci95_low']:.3f}–{p['ci95_high']:.3f}× across four workload groups.</p>"
    if data["legacy"]:
        detail += (
            "<p>The original drift check applied only to A. The replay shows B separately.</p>"
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 · {a} and {b}</title><style>{_STYLE}</style>
<main><h2>{headline}</h2>
<p class="meta">{status} · {data["blocks"]}/{data["total"]} blocks · T = 1 · Quality review separate</p>
<p>A · {a} &nbsp; <strong>B · {b}</strong></p>
<table><thead><tr><th>Workload</th><th>0–{scale} tok/s</th><th>A</th><th>B</th><th>B with<br>prefill</th><th class="extra">B tokens<br>per round</th></tr></thead>
<tbody>{"".join(rows)}</tbody><caption>Bars show decode rates. The prefill estimate adds the stored prompt time to each trial. {note}</caption></table>
<footer>{detail}<p>Maximum drift · A {data["max_drift_a"]:.2f}% · B {data["max_drift_b"]:.2f}% · Minimum telemetry coverage {data["min_coverage"]:.1%}</p>
<p>Source · {escape(data["source"])}</p></footer></main></html>"""


def publish(base: Path, rows, *, source, legacy=False):
    """Update the latest plot every block. Keep a separate plot every five blocks."""
    data = snapshot(rows, source=source, legacy=legacy)
    page = html(data)
    for suffix in (
        ["latest", f"{len(rows):03}"]
        if len(rows) % EVERY == 0 or data["statistics"]
        else ["latest"]
    ):
        stem = f"{base}.{suffix}"
        results.write_json_atomic(stem + ".json", data)
        results.write_text_atomic(stem + ".html", page)
    return data
