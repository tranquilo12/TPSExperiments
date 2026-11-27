"""Compare a candidate's stock-reference scores with the control on the same workload set."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import DEFAULT_SPEC


def compare_scores(data, control, candidate, *, spec_path=DEFAULT_SPEC):
    spec = json.loads(spec_path.read_text())
    cases = spec["workloads"]
    primary_seeds = spec["primary_seeds"]
    sampled_seeds = spec["sampled_seeds"]
    by_trial = {}
    for row in data["rows"]:
        key = (row["arm"], row["case"], row["temperature"], row["seed"])
        if key in by_trial:
            raise ValueError(f"Duplicate score {key}")
        by_trial[key] = data["scores"][row["score_key"]]
    greedy = {}
    for arm in (control, candidate):
        total = medium = large = count = 0
        for case in cases:
            scores = [by_trial[arm, case, 0, seed] for seed in primary_seeds]
            if any(s != scores[0] for s in scores):
                raise ValueError(
                    f"Greedy output varied across repeats for {arm}, {case}"
                )
            s = scores[0]
            if s["width"] != 1:
                raise ValueError("Greedy reference must decode one token at a time")
            events = s["disagreements"]
            total += s["tokens"]
            count += len(events)
            medium += sum(0.25 < e["gap"] <= 0.5 for e in events)
            large += sum(e["gap"] > 0.5 for e in events)
        greedy[arm] = dict(
            tokens=total, disagreements=count, medium=medium, large=large
        )
    a, b = greedy[control], greedy[candidate]
    greedy_pass = (
        a["tokens"] == b["tokens"] == spec["output_budget"] * len(cases)
        and b["large"] <= a["large"]
        and b["medium"] <= a["medium"] + 1
    )
    totals = []
    for arm in (control, candidate):
        seeds = []
        for seed in sampled_seeds:
            scores = [by_trial[arm, case, 1, seed] for case in cases]
            if any(s["width"] != 16 for s in scores):
                raise ValueError("Sampled reference used a different scoring width")
            seeds.append(
                [sum(s["nll_sum"] for s in scores), sum(s["tokens"] for s in scores)]
            )
        totals.append(np.asarray(seeds))

    def pooled(x):
        return x[..., 0].sum(axis=-1) / x[..., 1].sum(axis=-1)

    count = len(sampled_seeds)
    chosen = np.random.default_rng(31871).integers(0, count, size=(12000, count))
    a, b = totals
    delta = float(pooled(b) - pooled(a))
    bounds = np.quantile(pooled(b[chosen]) - pooled(a[chosen]), [0.05, 0.95])
    return dict(
        greedy=greedy,
        greedy_pass=greedy_pass,
        control_nll=float(pooled(a)),
        candidate_nll=float(pooled(b)),
        delta_nats=delta,
        upper_one_sided_95=float(bounds[1]),
        lower_one_sided_95=float(bounds[0]),
        sampled_pass=bool(bounds[1] <= 0.05),
        sampled_tokens_per_arm=[int(x[:, 1].sum()) for x in totals],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--control", default="fixed7")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args()
    result = compare_scores(
        json.loads(args.scores.read_text()),
        args.control,
        args.candidate,
        spec_path=args.spec,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
