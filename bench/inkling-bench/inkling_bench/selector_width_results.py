"""Validate and summarize the 16/32-candidate test without loading the model."""

import argparse
import gzip
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .selector_diagnostic import BUDGET, PROMPTS, SEEDS, ideal_rounds
from .selector_visible import BUDGET as LONG_BUDGET
from .selector_visible import CASES as VISIBLE_CASES


def records(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_trials(data):
    groups = defaultdict(list)
    ids = set()
    for p in data["pairs"]:
        if not p["valid"]:
            continue
        if sorted(r["width"] for r in p["rows"]) != [16, 32]:
            raise ValueError("Pair missing a width")
        key = p["case"], p["temp"], p["seed"], p["budget"]
        if (*key, p["rep"]) in ids:
            raise ValueError("Duplicate valid pair")
        ids.add((*key, p["rep"]))
        for r in p["rows"]:
            groups[(*key, r["width"])].append(r)
    expect = {
        (n, t, s, BUDGET) for n in PROMPTS for t in (0, 1) for s in (SEEDS[:1] if t == 0 else SEEDS)
    }
    expect.update((n, t, SEEDS[0], LONG_BUDGET) for n in VISIBLE_CASES for t in (0, 1))
    if ids != {(*k, r) for k in expect for r in (0, 1)}:
        raise ValueError("Incomplete timing schedule")
    result = {}
    for key, rows in groups.items():
        first = rows[0]
        if any(first[k] != rows[1][k] for k in ("ids", "commits", "finish")):
            raise ValueError("Nondeterministic timing replicate")
        n = len(first["ids"])
        seconds = mean(r["decode_s"] for r in rows)
        rounds = len(first["commits"])
        result[key] = dict(
            tps=n / seconds,
            round_ms=seconds * 1000 / rounds,
            tokens_per_round=n / rounds,
            num_tokens=n,
            rounds=rounds,
        )
        if first["visible"]:
            v = first["visible"]
            secs = mean(r["visible"]["seconds"] for r in rows)
            result[key].update(
                visible_tps=v["tokens"] / secs,
                visible_round_ms=secs * 1000 / v["rounds"],
                visible_tokens=v["tokens"],
            )
    return result


def reduction(rows):
    return {k: median(r[k] for r in rows) for k in rows[0] if all(k in r for r in rows)}


def aggregate(base):
    def load(name):
        return json.loads((base / name).read_text())

    data = load("selector_width_timing.json")
    repl = load("selector_width_replay.json")
    visible = load("selector_width_visible_replay.json")
    oracle = load("selector_width_oracle.json")
    for d in (data, repl, visible):
        if d["status"] != "complete" or d["before_files"] != d["after_files"]:
            raise ValueError("Incomplete run or changed files")
    for name, h in (
        ("selector_width_traces.jsonl.gz", repl["traces_sha256"]),
        ("selector_width_visible_traces.jsonl.gz", visible["traces_sha256"]),
        ("selector_width_timing.json", repl["timing_sha256"]),
        ("selector_chat_traces.jsonl.gz", repl["reference_sha256"]),
        ("selector_visible_traces.jsonl.gz", visible["reference"]),
        ("selector_width_oracle_input.json.gz", oracle["source_sha256"]),
    ):
        if digest(base / name) != h:
            raise ValueError(f"Hash mismatch: {name}")
    timed = grouped_trials(data)
    micros = defaultdict(list)
    for item in repl["micro"]:
        for r in item["rows"]:
            micros[item["temp"], r["k"]].append(r["ms"])
    if any(
        len(micros[t, w]) != 12 * len(PROMPTS) * (1 if t == 0 else len(SEEDS))
        for t in (0, 1)
        for w in (16, 32)
    ):
        raise ValueError("Missing selector microbenchmark samples")
    captured = defaultdict(list)
    recovered = {
        j: dict(
            n=0, miss16=0, recovered=0, hits_lost=0, mass16=0, mass32=0, overlap16=0, overlap32=0
        )
        for j in range(1, 8)
    }
    nonnested = 0
    for vis, doc in ((False, repl), (True, visible)):
        orig_name = "selector_visible_traces.jsonl.gz" if vis else "selector_chat_traces.jsonl.gz"
        wide_name = (
            "selector_width_visible_traces.jsonl.gz" if vis else "selector_width_traces.jsonl.gz"
        )
        old = {(r["case"], r["temp"], r["seed"]): r for r in records(base / orig_name)}
        wide = records(base / wide_name)
        if len(wide) != len(old) or len(wide) != len(doc["cells"]):
            raise ValueError("Missing replay rows")
        for idx, r in enumerate(wide):
            key = (r["case"], r["temp"], r["seed"])
            prior = old.pop(key)
            oldslots = prior["slots"]
            newslots = r["slots32"]
            if len(oldslots) != len(newslots):
                raise ValueError("Anchor count differs")
            for width, slots in ((16, oldslots), (32, newslots)):
                shortest, path = ideal_rounds([sum(x[0] for x in row) for row in slots])
                if r[f"k{width}"] != {"optimistic_rounds": shortest, "support_rounds": len(path)}:
                    raise ValueError("Ideal round counts differ from raw traces")
                if doc["cells"][idx][f"k{width}"] != r[f"k{width}"]:
                    raise ValueError("Trace summary differs")
                trial = timed[(*key, LONG_BUDGET if vis else BUDGET, width)]
                round_ms = trial.get("visible_round_ms") if vis else trial["round_ms"]
                out = dict(
                    optimistic_max_round_ms=10 * r["tokens"] / shortest,
                    support_rounds=len(path),
                    optimistic_rounds=shortest,
                )
                if round_ms:
                    out.update(
                        optimistic_tps=1000 * r["tokens"] / shortest / round_ms,
                        support_tps=1000 * r["tokens"] / len(path) / round_ms,
                    )
                captured[key[0], key[1], width, vis].append({**trial, **out})
            if vis:
                continue
            nonnested += r["nonnested_ids"]
            if key[0] == "roofline_control" or key[1] != 1:
                continue
            for start in prior["starts"]:
                if len(oldslots) - start < 7:
                    continue
                for j, (a, b) in enumerate(zip(oldslots[start], newslots[start], strict=False), 1):
                    v = recovered[j]
                    v["n"] += 1
                    v["miss16"] += 1 - a[0]
                    v["recovered"] += int(not a[0] and b[0])
                    v["hits_lost"] += int(a[0] and not b[0])
                    for field, val in (
                        ("mass16", a[1]),
                        ("mass32", b[1]),
                        ("overlap16", a[2]),
                        ("overlap32", b[2]),
                    ):
                        v[field] += val
        if old:
            raise ValueError("Replay case missing")
    for v in recovered.values():
        for k in ("mass16", "mass32", "overlap16", "overlap32"):
            v[k] /= v["n"]
    quality = defaultdict(list)
    for o in oracle["rows"]:
        if o["case"].startswith("roofline_control"):
            continue
        quality["visible" if "/" in o["case"] else "short", o["temperature"], o["arm"]].append(
            oracle["scores"][o["score_key"]]
        )
    checks = {}
    for (kind, t, arm), rows in quality.items():
        gaps = [d["gap"] for r in rows for d in r["disagreements"]]
        n = sum(r["tokens"] for r in rows)
        checks[f"{kind}/T{t}/K{arm}"] = dict(
            paths=len(rows),
            tokens=n,
            mean_nll=sum(r["nll_sum"] for r in rows) / n,
            argmax_disagreements=len(gaps) if t == 0 else None,
            gaps_above_025=sum(v > 0.25 for v in gaps) if t == 0 else None,
            max_gap=max(gaps, default=0) if t == 0 else None,
        )
    sampled_seed_means = defaultdict(lambda: defaultdict(list))
    for row in oracle["rows"]:
        if row["case"] in PROMPTS and row["case"] != "roofline_control" and row["temperature"] == 1:
            sampled_seed_means[row["seed"]][row["arm"]].append(
                oracle["scores"][row["score_key"]]["mean_nll"]
            )
    if set(sampled_seed_means) != set(SEEDS) or any(
        len(v.get(w, [])) != len(PROMPTS) - 1
        for v in sampled_seed_means.values()
        for w in ("16", "32")
    ):
        raise ValueError("Incomplete sampled stock comparison")
    differences = [mean(v["32"]) - mean(v["16"]) for v in sampled_seed_means.values()]
    distribution = sorted(
        mean(sample) for sample in itertools.product(differences, repeat=len(SEEDS))
    )
    index = 0.95 * (len(distribution) - 1)
    low = int(index)
    stock_screen = dict(
        paired_seed_differences=differences,
        delta_nats=mean(differences),
        upper_95=distribution[low] + (index - low) * (distribution[low + 1] - distribution[low]),
        note="Four-seed diagnostic bootstrap. Release confirmation uses 16 seeds.",
    )
    # Score the first different greedy token on its common prefix with stock width-one decode.
    short_first = [
        p
        for p in data["pairs"]
        if p["valid"] and p["rep"] == 0 and p["budget"] == BUDGET and p["temp"] == 0
    ]
    oracle_keys = {
        (x["case"], x["temperature"], x["seed"], x["arm"]): x["score_key"] for x in oracle["rows"]
    }
    first_differences = {}
    for pair in short_first:
        small, large = sorted(pair["rows"], key=lambda r: r["width"])
        index = next(
            (i for i, (a, b) in enumerate(zip(small["ids"], large["ids"], strict=False)) if a != b),
            None,
        )
        if index is None and len(small["ids"]) != len(large["ids"]):
            raise ValueError("Greedy lengths differ beyond the shared prefix")
        item = {"position": None if index is None else index + 1}
        for arm in ("16", "32"):
            key = oracle_keys[pair["case"], 0, pair["seed"], arm]
            gaps = {x["position"]: x["gap"] for x in oracle["scores"][key]["disagreements"]}
            if index is not None:
                item["stock_gap_" + arm] = gaps.get(index + 1, 0.0)
        first_differences[pair["case"]] = item
    answer = dict(
        cells={
            f"{n}/T{t}/K{w}/{'visible' if vis else 'short'}": reduction(vals)
            for (n, t, w, vis), vals in captured.items()
        },
        micro_median_ms={f"T{t}/K{w}": median(vals) for (t, w), vals in micros.items()},
        slots=recovered,
        non_nested_ids=nonnested,
        stock=checks,
        sampled_stock_screen=stock_screen,
        greedy_first_difference=first_differences,
        valid_pairs=sum(p["valid"] for p in data["pairs"]),
        all_pairs=len(data["pairs"]),
        collector_sha256=digest(Path(__file__)),
    )
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(aggregate(args.base), indent=2) + "\n")
