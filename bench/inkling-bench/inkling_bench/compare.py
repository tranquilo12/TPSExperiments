"""Evaluate one confirmation from raw committed-token and timing records."""

import argparse
import gzip
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import groupby, takewhile
from pathlib import Path

import numpy as np

from ._paths import find_artifact

DEFAULT_SPEC = find_artifact("council_replay_spec.json")


def load_spec(path):
    spec = json.loads(path.read_text())
    return spec, json.loads((path.parent / spec["baseline_noise_file"]).read_text())[
        "rows"
    ]


_DEFAULT = json.loads(DEFAULT_SPEC.read_text())
CASES = tuple(_DEFAULT["workloads"])
GREEDY_SEEDS = tuple(_DEFAULT["primary_seeds"])
SAMPLED_SEEDS = tuple(_DEFAULT["sampled_seeds"])


def control_variation(records, seeds, cases):
    samples = {}
    for row in records:
        k = (row["seed"], row["workload"], row["temp"], row["tag"])
        if k in samples:
            raise ValueError(f"Duplicate control measurement {k}")
        samples[k] = row
    block_ratios, pair_ratios = [], []
    for seed in seeds:
        ratios = []
        for case in cases:
            for temp in (0, 1):
                a, b = (samples[seed, case, temp, tag] for tag in ("A", "B"))
                if a["ids"] != b["ids"] or len(a["ids"]) == 0:
                    raise ValueError(
                        "Control twins produced different or empty outputs"
                    )
                ratios.append(a["decode_s"] / b["decode_s"])
        block_ratios.append(statistics.geometric_mean(ratios))
        pair_ratios.extend(ratios)
    return dict(
        block_ratios=block_ratios,
        maximum_block_deviation=max(abs(v - 1) for v in block_ratios),
        maximum_pair_deviation=max(abs(v - 1) for v in pair_ratios),
    )


def confidence(matrix):
    # Each column holds a complete seed block across all its cells.
    rng = np.random.default_rng(98173)
    indices = rng.integers(0, matrix.shape[1], size=(12000, matrix.shape[1]))
    replicates = np.exp(np.mean(np.log(np.median(matrix[:, indices], axis=-1)), axis=0))
    lo, hi = np.quantile(replicates, [0.025, 0.975])
    return dict(
        ratio=float(np.exp(np.log(np.median(matrix, axis=1)).mean())),
        lower=float(lo),
        upper=float(hi),
    )


def measured_health(record):
    readings = [record["before"], record["after"]]
    requests = [sample["metrics"]["requests"] for sample in readings]
    sheds = [sample["health"]["memory_guard"]["sheds"] for sample in readings]
    memory = [sample["memory"] for sample in readings]
    return dict(
        requests=requests,
        sheds=sheds,
        memory=memory,
        valid=record.get("health", {}).get("valid", True) is True
        and requests[0] == requests[1]
        and sheds[0] == sheds[1]
        and all(m["pressure"] == "normal" for m in memory),
    )


def valid_blocks(rows):
    if not rows or any("health" not in r for r in rows):
        return False
    for _, block in groupby(
        sorted(rows, key=lambda r: (r["seed"], r.get("timestamps", []))),
        key=lambda r: r["seed"],
    ):
        readings = [r["health"] for r in block]
        if not all(h["valid"] for h in readings):
            return False
        if any(
            len({n for h in readings for n in h[key]}) != 1
            for key in ("requests", "sheds")
        ):
            return False
        memory = [m for h in readings for m in h["memory"]]
        if not memory or any(
            m["pressure"] != "normal"
            or m["swap_used_bytes"] > memory[0]["swap_used_bytes"]
            for m in memory
        ):
            return False
    return True


def select_attempts(rows, control, candidate, spec):
    """Retain a complete repeat only when its first attempt failed the protocol."""
    by_seed = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["arm"] not in (control, candidate):
            continue
        suffix = row.get("tag", "").rsplit("-r", 1)
        attempt = 0
        if len(suffix) == 2 and suffix[1].isdigit():
            attempt = int(suffix[1])
        by_seed[row["seed"]][attempt].append(row)
    selected = []
    repeats = []
    for seed, attempts in by_seed.items():
        if set(attempts) == {0}:
            if any(r.get("block_accepted", True) is not True for r in attempts[0]):
                raise ValueError(
                    f"Rejected block for seed {seed} has no accepted repeat"
                )
            selected.extend(attempts[0])
            continue
        if set(attempts) != {0, 1}:
            raise ValueError(
                f"Missing original block or excess repeats for seed {seed}"
            )
        temps = (0, 1) if seed in spec["primary_seeds"] else (1,)
        twin_seed = seed in spec["control_twin_seeds"]
        expected = Counter(
            (arm, case, temp, twin)
            for case in spec["workloads"]
            for temp in temps
            for arm, twin in [(control, False), (candidate, False)]
            + ([(control, True)] if twin_seed else [])
        )
        for attempt in (0, 1):
            block = attempts[attempt]
            actual = Counter(
                (r["arm"], r["workload"], r["temp"], "-AA-" in r.get("tag", ""))
                for r in block
            )
            valid = (
                all(r.get("block_accepted", True) is True for r in block)
                and actual == expected
                and valid_blocks(block)
            )
            if valid and twin_seed:
                controls = [
                    dict(r, tag="B" if "-AA-" in r["tag"] else "A")
                    for r in block
                    if r["arm"] == control
                ]
                try:
                    variation = control_variation(controls, [seed], spec["workloads"])
                except ValueError:
                    valid = False
                else:
                    valid = variation["maximum_block_deviation"] <= 0.03
            if valid and attempt == 0:
                raise ValueError(
                    f"Unexpected repeat after a valid block for seed {seed}"
                )
            if not valid and attempt == 1:
                raise ValueError(f"Both attempts failed for seed {seed}")
        selected.extend(attempts[1])
        repeats.append(seed)
    return selected, sorted(repeats)


def compare(rows, control, finalist, *, spec_path=DEFAULT_SPEC):
    spec, noise_records = load_spec(spec_path)
    cases = tuple(spec["workloads"])
    primary_seeds = tuple(spec["primary_seeds"])
    sampled_seeds = tuple(spec["sampled_seeds"])
    budget = spec["output_budget"]
    twins = []
    if control == finalist:
        raise ValueError("Specify two different configurations")
    eligible = {}
    rows, repeated_seeds = select_attempts(rows, control, finalist, spec)
    for r in rows:
        arm = r["arm"]
        if arm not in (control, finalist):
            continue
        case, temp, seed = r["workload"], r["temp"], r["seed"]
        twin = "-AA-" in r.get("tag", "")
        if twin and seed not in spec["control_twin_seeds"]:
            raise ValueError("Unexpected control twin seed")
        if twin and arm != control:
            raise ValueError("A control twin used the candidate configuration")

        if (
            temp not in (0, 1)
            or case not in cases
            or seed not in (sampled_seeds if temp == 1 else primary_seeds)
        ):
            raise ValueError("Unexpected trial")
        if "health" in r and not r["health"].get("valid", False):
            raise ValueError("Invalid trial entered the comparison")
        ids = r["ids"]
        tokens = r["tokens"]
        if (
            len(ids) != tokens
            or not (0 < tokens <= budget)
            or not math.isfinite(r["decode_s"])
            or r["decode_s"] <= 0
        ):
            raise ValueError("Incomplete output")
        if tokens < budget and r["finish"] not in ("stop", "eos", "eos_token"):
            raise ValueError("Invalid early stop")
        if twin:
            twins.append(dict(r, tag="B"))
            continue
        k = (arm, case, temp, seed)
        if k in eligible:
            raise ValueError(f"Duplicate trial {k}")
        eligible[k] = r

    def cell(arm, case, temp, seeds):
        return [eligible[arm, case, temp, s] for s in seeds]

    joint = []
    sampled = []
    cells = []
    for case in cases:
        for temp in (0, 1):
            seeds = primary_seeds if temp == 0 else sampled_seeds
            a, b = (cell(arm, case, temp, seeds) for arm in (control, finalist))

            if any(
                x.get("prompt_ids") != y.get("prompt_ids")
                for x, y in zip(a, b, strict=True)
            ):
                raise ValueError("Paired requests used different prompt token IDs")

            def rates(rs):
                return [r["tokens"] / r["decode_s"] for r in rs]

            ar, br = rates(a), rates(b)
            ratios = [x / y for x, y in zip(br, ar, strict=True)]
            primary_ratios = [ratios[seeds.index(seed)] for seed in primary_seeds]
            joint.append(primary_ratios)
            if temp == 1:
                sampled.append(ratios)
            equal = [
                sum(
                    1
                    for _ in takewhile(
                        lambda pair: pair[0] == pair[1],
                        zip(x["ids"], y["ids"], strict=False),
                    )
                )
                for x, y in zip(a, b, strict=True)
            ]
            cells.append(
                dict(
                    case=case,
                    temp=temp,
                    pairs=len(seeds),
                    control=statistics.median(ar),
                    candidate=statistics.median(br),
                    pooled_control=sum(r["tokens"] for r in a)
                    / sum(r["decode_s"] for r in a),
                    pooled_candidate=sum(r["tokens"] for r in b)
                    / sum(r["decode_s"] for r in b),
                    ratio=statistics.median(ratios),
                    primary_ratio=statistics.median(primary_ratios),
                    min_candidate=min(br),
                    min_control=min(ar),
                    common_prefix_tokens=equal,
                )
            )
    j = confidence(np.asarray(joint))
    s = confidence(np.asarray(sampled))
    noise = control_variation(noise_records, spec["noise_seeds"], cases)
    run_noise = None
    if twins:
        control_rows = [
            dict(r, tag="A")
            for (arm, case, temp, seed), r in eligible.items()
            if arm == control and seed in spec["control_twin_seeds"]
        ]
        run_noise = control_variation(
            control_rows + twins, spec["control_twin_seeds"], cases
        )
    health_ok = valid_blocks([*eligible.values(), *twins])
    return dict(
        block_health_verified=health_ok,
        repeated_seeds=repeated_seeds,
        control_noise=noise,
        in_session_noise=run_noise,
        control=control,
        candidate=finalist,
        cells=cells,
        joint=j,
        sampled=s,
        mean_cell_median=statistics.mean(c["candidate"] for c in cells),
        worst_cell_median=min(c["candidate"] for c in cells),
        control_mean_cell_median=statistics.mean(c["control"] for c in cells),
        worst_trial=min(c["min_candidate"] for c in cells),
        floor_100=all(c["candidate"] >= 100 for c in cells),
        numeric_speed_criteria=(
            j["ratio"] >= 1.03
            and j["lower"] > 1
            and s["lower"] > 1
            and j["ratio"] - 1 > noise["maximum_block_deviation"]
            and health_ok
            and run_noise is not None
            and run_noise["maximum_block_deviation"] <= 0.03
            and all(c["primary_ratio"] >= 0.98 for c in cells)
            and all(c["ratio"] >= 0.98 for c in cells)
        ),
    )


def read_trials(path, *, include_twins=False, include_rejected=False):
    """Load saved evidence, including the JSONL files from the experiment CLI."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        if path.name.endswith((".jsonl", ".jsonl.gz")):
            records = (json.loads(line) for line in stream)
            rows = []
            for record in records:
                if record.get("event") != "result":
                    continue
                job = record["row"]
                arm = (
                    record["precision"]
                    if record["precision"] != "native"
                    else job["arm"]
                )
                rows.append(
                    dict(
                        arm=arm,
                        workload=job.get("workload"),
                        temp=job["temp"],
                        seed=job["seed"],
                        tag=job["tag"],
                        prompt_ids=record["prompt_ids"],
                        ids=record["output_ids"],
                        tokens=record["num_tokens"],
                        decode_s=record["decode_seconds"],
                        finish=record["finish_reason"],
                        block_accepted=(
                            record.get("block_accepted", True) is True
                            and job.get("block_accepted", True) is True
                        ),
                        health=measured_health(record),
                        timestamps=[record["before"]["time"], record["after"]["time"]],
                    )
                )
        else:
            rows = json.load(stream)["rows"]
    return [
        r
        for r in rows
        if (include_rejected or r.get("block_accepted", True) is True)
        and (include_twins or "-AA-" not in r.get("tag", ""))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--control", default="fixed7")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--spec",
        default=DEFAULT_SPEC,
        type=Path,
        help="Workloads, evaluation seeds, and control-noise evidence",
    )
    args = parser.parse_args()
    rows = [
        r
        for path in args.inputs
        for r in read_trials(path, include_twins=True, include_rejected=True)
    ]
    result = compare(rows, args.control, args.candidate, spec_path=args.spec)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
