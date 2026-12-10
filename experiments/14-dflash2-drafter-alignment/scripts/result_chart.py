"""Draw the stock throughput measurements at both temperatures."""

from pathlib import Path
import json
import sys


def chart(run):
    base = json.loads((run / "baseline_dual_target.json").read_text())["targets"]
    groups = [
        ("anchor", "Anchor workloads"),
        ("direct", "Direct chat"),
        ("external", "External chat"),
    ]
    maximum = max(c["tok_s"] for d in base.values() for c in d["cells"].values())
    limit = 20 * (int(maximum / 20) + 1)
    parts = []
    for suite, label in groups:
        parts.append(
            f'<tr class="suite"><th scope="rowgroup" colspan="3">{label}</th></tr>'
        )
        for name, target in (("Base", "base"), ("Uncensored", "uncensored")):
            cells = []
            for temp in range(2):
                value = base[target]["cells"][f"{suite}_T{temp}"]["tok_s"]
                cells.append(
                    f'<td><div><i style="width:{100 * value / limit:.2f}%"></i><span>{value:.2f}</span></div></td>'
                )
            parts.append(f'<tr><th scope="row">{name}</th>{"".join(cells)}</tr>')
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<style>
body{font-family:var(--font-sans);color:var(--foreground);font-variant-numeric:tabular-nums}
h2{font-size:18px;font-weight:600;margin:0 0 12px}table{width:100%;border-collapse:collapse;font-size:13px}
thead th{text-align:right;color:var(--muted-foreground);font-weight:500}th:first-child{text-align:left}
th,td{padding:3px 0}.suite th{padding-top:10px;border-top:1px solid var(--border);font-weight:600}
tbody th{font-weight:400}td{width:34%;padding-left:8px}td div{position:relative;display:flex;align-items:center;height:18px;margin-right:47px}
td i{height:3px;background:var(--muted-foreground);display:block}td span{position:absolute;right:-47px;text-align:right}
</style><h2>Stock decode speed, tokens per second</h2><table><thead><tr><th scope="col">Target</th>
<th scope="col">T = 0</th><th scope="col">T = 1</th></tr></thead><tbody>"""
        + "".join(parts)
        + "</tbody></table></html>"
    )
    (run / "stock_throughput.html").write_text(page)


def paired_chart(run):
    data = json.loads((run / "paired_eval.json").read_text())["metric_cells"]
    groups = (
        ("direct", "Direct chat"),
        ("anchor", "Anchor"),
        ("external", "External chat"),
    )
    values = [
        data[k][f"{g}_T{t}"]["throughput_change_pct"]
        for k in data
        for g, _ in groups
        for t in (0, 1)
    ]
    span = max(12, max(abs(v) for v in values)) * 1.05
    rows = []
    for target, title in (("base", "Base"), ("uncensored", "Uncensored")):
        rows.append(f'<tr><th class="group" colspan="5">{title}</th></tr>')
        for key, label in groups:
            required = {"direct": 10.0, "anchor": -1.5}.get(key)
            for t in (0, 1):
                value = data[target][f"{key}_T{t}"]["throughput_change_pct"]
                end = 50 + 50 * value / span
                lo, width = min(50, end), abs(end - 50)
                limit = (
                    ""
                    if required is None
                    else f'<i class="limit" style="left:{50 + 50 * required / span:.4f}%"></i>'
                )
                need = "—" if required is None else f"{required:+.1f}%"
                rows.append(
                    f'<tr><th scope="row">{label}</th><td>{t}</td><td class="plot" aria-hidden="true"><div>'
                    f'<i class="zero"></i><i class="bar" style="left:{lo:.4f}%;width:{width:.4f}%"></i>{limit}</div></td>'
                    f"<td>{value:+.2f}%</td><td>{need}</td></tr>"
                )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Change in decode speed</title>
<style>
body{margin:12px;font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,currentColor);font-variant-numeric:tabular-nums}
h2{font-size:18px;margin:0 0 10px}table{border-collapse:collapse;width:100%;max-width:640px}
th,td{text-align:right;padding:3px 5px;font-weight:400;white-space:nowrap}
th:first-child{text-align:left}thead th{font-size:12px;color:var(--muted-foreground,currentColor)}
.group{border-top:1px solid var(--border,GrayText);font-weight:600;padding-top:8px}
.plot{width:40%}.plot div{position:relative;height:18px}.bar,.zero,.limit{position:absolute;display:block}
.bar{top:8px;height:3px;background:var(--foreground,currentColor)}.zero,.limit{top:3px;height:13px;width:1px}
.zero{left:50%;background:var(--border,GrayText)}.limit{background:var(--muted-foreground,GrayText)}
</style><h2>Change in decode speed after alignment</h2><table><thead><tr><th scope="col">Suite</th><th scope="col">T</th><th></th><th scope="col">Change</th><th scope="col">Minimum</th></tr></thead><tbody>"""
    (run / "paired_throughput.html").write_text(
        page + "".join(rows) + "</tbody></table></html>"
    )


if __name__ == "__main__":
    (paired_chart if sys.argv[2:] == ["paired"] else chart)(Path(sys.argv[1]))
