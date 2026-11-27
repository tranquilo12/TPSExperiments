"""Recompute the selector diagnostic from the compressed records without loading a model."""

import argparse
import gzip
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .selector_diagnostic import summary


def read_results(report_path, traces_path):
    report = json.loads(report_path.read_text())
    if report["status"] != "complete":
        raise ValueError("Run did not finish")
    if hashlib.sha256(traces_path.read_bytes()).hexdigest() != report["trace_sha256"]:
        raise ValueError("Trace hash differs")
    cells = {}
    saved = {(x["case"], x["temp"], x["seed"]): x for x in report["cells"]}
    groups = defaultdict(list)
    greedy_stops = defaultdict(Counter)
    slot_one = defaultdict(list)
    with gzip.open(traces_path, "rt") as f:
        for line in f:
            r = json.loads(line)
            key = (r["case"], r["temp"], r["seed"])
            if key in cells:
                raise ValueError("Duplicate path")
            stats = summary(r)
            if any(v != saved[key][k] for k, v in stats.items()):
                raise ValueError("Stored result differs from replay")
            cells[key] = stats
            groups[key[:2]].append(stats)
            if key[0] != "roofline_control":
                # Only include complete rounds whose rejection precedes the output boundary.
                for start, count in zip(r["starts"], r["commits"], strict=True):
                    first = r["slots"][start][0]
                    slot_one[key[1]].append(first)
                    if key[1] == 0 and count <= 7 and start + count < len(r["ids"]) - 1:
                        missing = r["slots"][start][count - 1][0] == 0
                        greedy_stops[key[0]]["absent" if missing else "in_top16"] += 1
    expected = {
        (case, temp, seed)
        for case in report["prompts"]
        for temp in (0, 1)
        for seed in (report["seeds"] if temp else report["seeds"][:1])
    }
    if set(cells) != expected or set(saved) != expected:
        raise ValueError("Missing or unexpected case")
    display = {}
    for (name, temp), items in groups.items():
        display[f"{name}/T{temp}"] = {
            k: round(statistics.median(r[k] for r in items), 3)
            for k in (
                "tps",
                "round_ms",
                "rounds",
                "support_tps",
                "support_rounds",
                "optimistic_tps",
                "optimistic_rounds",
                "required_tokens_per_round",
                "first_overlap",
                "first_mass",
            )
        }
    for (name, temp), items in groups.items():
        bucket = display[f"{name}/T{temp}"]
        for measure in ("support", "optimistic"):
            bucket[f"{measure}_max_round_ms_at_100"] = round(
                statistics.median(10 * r["tokens"] / r[f"{measure}_rounds"] for r in items), 3
            )
    return dict(
        medians=display,
        greedy_stops=greedy_stops,
        sampled_first_slot={
            "real_rounds": len(slot_one[1]),
            "target_mass": statistics.mean(v[1] for v in slot_one[1]),
            "selector_overlap": statistics.mean(v[2] for v in slot_one[1]),
        },
        eligible_timing_measurements=sum(e["valid"] for e in report["health"]),
        excluded_timing_measurements=sum(not e["valid"] for e in report["health"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("traces", type=Path)
    args = parser.parse_args()
    print(json.dumps(read_results(args.report, args.traces), indent=2))
