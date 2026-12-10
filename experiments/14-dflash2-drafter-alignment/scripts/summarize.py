"""Pool the timed rows, trace replays, and hardware measurements from Stage 1."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys
from host import save


def load(path):
    return json.loads(path.read_text())


def pool(rows):
    n = sum(row["tokens"] for row in rows)
    rounds = sum(row["rounds"] for row in rows)
    secs = sum(row["decode_s"] for row in rows)
    return dict(
        requests=len(rows),
        tokens=n,
        rounds=rounds,
        decode_s=secs,
        tok_s=n / secs,
        accept_rd=n / rounds,
        ms_rd=1000 * secs / rounds,
    )


def quantify(events):
    counts = Counter(e["category"] for e in events)
    eligible = len(events) - counts["full_depth_bonus"]
    eligible_mass = [e for e in events if "unplaced_mass" in e]
    return dict(
        trace_rounds=len(events),
        eligible=eligible,
        counts=dict(counts),
        in_top16_unplaced_pct=100 * counts["in_top16_unplaced"] / eligible,
        outside_top16_pct=100 * counts["outside_top16"] / eligible,
        unplaced_target_mass_pct=100 * mean(e["unplaced_mass"] for e in eligible_mass)
        if eligible_mass
        else None,
        outside_target_mass_pct=100 * mean(e["outside_mass"] for e in eligible_mass)
        if eligible_mass
        else None,
    )


def hardware(run, name, rows):
    names = [name] if isinstance(name, str) else name
    raw = [json.loads(line) for phase in names for line in (run / f"{phase}-hardware.jsonl").read_text().splitlines() if line]
    selected = [r for r in raw if any(t["wall_start"] <= r["t_wall"] <= t["wall_end"] for t in rows)]
    assert selected and all("gpu_freq_mhz" in r and "gpu_watts" in r for r in selected)

    def stats(k):
        vals = [r[k] for r in selected]
        return dict(min=min(vals), median=median(vals), mean=mean(vals), max=max(vals))

    power = [sample for phase in names for sample in load(run / f"{phase}-host.json")["power"]]
    return dict(
        samples=len(selected),
        gpu_watts=stats("gpu_watts"),
        gpu_freq_mhz=stats("gpu_freq_mhz"),
        thermal=dict(Counter(t["thermal_state"] for t in selected)),
        memory_pressure=dict(Counter(t["memory_pressure"] for t in selected)),
        sources=dict(Counter(p["pmset"].splitlines()[0] for p in power)),
        battery_readings=sorted(set(p["pmset"].splitlines()[-1].strip() for p in power)),
    )


def baseline(run):
    both = {}
    all_rows = []
    suites = ("anchor", "direct", "external")
    for key in ("base", "uncensored"):
        data = load(run / f"stock-{key}.json")
        assert data["complete"] and len(data["rows"]) == 60
        rows = data["rows"]
        all_rows.extend(rows)
        cells = {}
        for suite in suites:
            for temp in range(2):
                subset = [r for r in rows if r["suite"] == suite and r["temperature"] == temp]
                assert len(subset) == (12 if temp else 8)
                events = [e for r in subset for e in r.get("terminal_events", [])]
                cells[f"{suite}_T{temp}"] = pool(subset) | quantify(events)
        both[key] = dict(
            revision=data["target"], trace_file=f"stock-{key}.json", all=pool(rows), cells=cells
        )
    gap = abs(both["base"]["all"]["accept_rd"] - both["uncensored"]["all"]["accept_rd"])
    info = dict(
        targets=both,
        overall_accept_gap=gap,
        training_split=[380, 120] if gap <= 0.10 else [250, 250],
        metric="Emitted tokens divided by decode seconds or verify rounds. Decode seconds exclude prefill.",
        funnel="One replay per unique prompt, channel and seed. Denominator is terminal slots 1-7. Full-depth bonuses are excluded. Counts use the actual terminal token and children of its causal parent before masking. T=1 mass uses the verifier distribution at the same parent.",
        hardware=hardware(run, "baseline", all_rows),
    )
    save(run / "baseline_dual_target.json", info)
    return info


if __name__ == "__main__":
    baseline(Path(sys.argv[1]))
