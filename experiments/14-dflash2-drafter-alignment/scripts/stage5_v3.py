"""Run 3 Stage 5: merge, time the four paired arms, audit greedy output, and decide."""

import json
from pathlib import Path
import subprocess as sp
import sys
import threading
import time

from host import PLIST, digest, engine, health, run_quiet, save
from integrity import inspect
from summarize import hardware, pool

TARGETS = ("base", "uncensored")
ARMS = ("A1", "B1", "B2", "A2")
SUITES = ("anchor", "direct", "external", "code_math")


def read(path):
    return json.loads(path.read_text())


def watch(path, stop):
    """Record other MLX processes, because one of them spoiled the Run 2 timing."""
    with path.open("x") as fp:
        while not stop.wait(5):
            out = sp.run(
                ["pgrep", "-fl", "mlx-dspark serve|mlx_lm|train_v3|llama-server"],
                capture_output=True,
                text=True,
            ).stdout.splitlines()
            fp.write(json.dumps(dict(wall=time.time(), processes=out)) + "\n")
            fp.flush()


def select(rows, suite, temperature):
    return [
        r
        for r in rows
        if r["temperature"] == temperature
        and (
            r["suite"] == suite
            or (
                suite == "code_math"
                and r["suite"] == "anchor"
                and r["workload"] != "chat_prose"
            )
        )
    ]


def compare(rows):
    side = {k: pool([r for r in rows if r["arm"][0] == k]) for k in "AB"}
    each = {k: pool([r for r in rows if r["arm"] == k]) for k in ARMS}
    assert side["A"]["requests"] == side["B"]["requests"]

    def change(b, a, key="tok_s"):
        return 100 * (b[key] / a[key] - 1)

    return dict(
        stock=side["A"],
        aligned=side["B"],
        tok_s_pct=change(side["B"], side["A"]),
        accept_pct=change(side["B"], side["A"], "accept_rd"),
        ms_per_round_pct=change(side["B"], side["A"], "ms_rd"),
        stock_drift_pct=change(each["A2"], each["A1"]),
        aligned_drift_pct=change(each["B2"], each["B1"]),
        arms=each,
    )


def report(run):
    cells, prompts, timed = {}, [], []
    for target in TARGETS:
        arms = {a: read(run / f"{a}-{target}.json") for a in ARMS}
        for key in ("settings", "prompts"):
            assert all(d[key] == arms["A1"][key] for d in arms.values())
        order = [
            [(r["suite"], r["workload"], r["seed"], r["pass_index"]) for r in d["rows"]]
            for d in arms.values()
        ]
        assert all(d["complete"] and len(d["rows"]) == 60 for d in arms.values())
        assert all(o == order[0] for o in order)
        rows = [dict(r, arm=a) for a, d in arms.items() for r in d["rows"]]
        timed += rows
        cells[target] = {
            f"{s}_T{t}": compare(select(rows, s, t)) for s in SUITES for t in (0, 1)
        }
        for key in sorted(
            {(r["suite"], r["workload"], r["temperature"]) for r in rows}
        ):
            same = [
                r for r in rows if (r["suite"], r["workload"], r["temperature"]) == key
            ]
            prompts.append(dict(target=target, prompt=key, **compare(same)))
    samples = [
        json.loads(x) for x in (run / "paired-processes.jsonl").read_text().splitlines()
    ]
    busy = [
        s
        for s in samples
        if s["processes"]
        and any(r["wall_start"] <= s["wall"] <= r["wall_end"] for r in timed)
    ]
    # Option 6A: direct chat gains 10 percent, and code and math lose at most 1.5 percent.
    gate = {
        f"{target}/{suite}_T{t}": dict(
            change_pct=cells[target][f"{suite}_T{t}"]["tok_s_pct"],
            limit_pct=limit,
            passed=cells[target][f"{suite}_T{t}"]["tok_s_pct"] >= limit,
        )
        for target in TARGETS
        for suite, limit in (("direct", 10.0), ("code_math", -1.5))
        for t in (0, 1)
    }
    greedy = {k: read(run / f"greedy-{k}.json") for k in TARGETS}
    inspect(run, True)
    save(
        run / "paired_eval.json",
        dict(
            requests=len(timed),
            order=ARMS,
            pooling="Generated tokens divided by decode seconds over all requests in a cell.",
            option_6a="PASS" if all(g["passed"] for g in gate.values()) else "FAIL",
            gate=gate,
            lossless={
                k: {x: v[x] for x in v if x != "differences"} for k, v in greedy.items()
            },
            cells=cells,
            prompts=prompts,
            telemetry=hardware(run, "paired", timed),
            other_mlx_process_samples=len(busy),
            runtime=engine(),
            ready_backends=health(18128)["ready_backends"],
            plist_sha256=digest(PLIST),
        ),
    )


def main(run):
    run_quiet(run, "merge", [["merge_v3.py"]])
    stop = threading.Event()
    watcher = threading.Thread(
        target=watch, args=(run / "paired-processes.jsonl", stop), daemon=True
    )
    watcher.start()
    try:
        run_quiet(
            run, "paired", [["benchmark.py", f"{k}/{a}"] for a in ARMS for k in TARGETS]
        )
    finally:
        stop.set()
        watcher.join()
    run_quiet(run, "greedy", [["greedy_audit.py", k] for k in TARGETS])
    report(run)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
