"""Score both selector widths against stock mlx-vlm in a separate process."""

import argparse
import fcntl
import gzip
import json
import subprocess
import sys
from pathlib import Path

from .expert_tile import GPU_LOCK


def select_paths(timing):
    if timing["status"] != "complete":
        raise ValueError("Incomplete timing record")
    rows = []
    seen = set()
    for pair in timing["pairs"]:
        if not pair["valid"] or pair["rep"] != 0:
            continue
        for trial in pair["rows"]:
            name = pair["case"]
            ids = trial["ids"]
            prompt = timing["prompt_ids"][name]
            if pair["budget"] != 192:
                span = trial["visible"]
                if span is None:
                    continue
                # Score up to 192 visible tokens conditional on the actual preceding text.
                start = span["start"] + 1
                prompt = prompt + ids[:start]
                ids = ids[start : min(span["end"] + 1, start + 192)]
                name += "/visible"
            key = (name, pair["temp"], pair["seed"], trial["width"])
            if key in seen or not ids:
                raise ValueError("Duplicate or empty oracle path")
            seen.add(key)
            rows.append(
                dict(
                    arm=str(trial["width"]),
                    workload=name,
                    temp=pair["temp"],
                    seed=pair["seed"],
                    prompt_ids=prompt,
                    ids=ids,
                )
            )
    return rows


def main(args):
    with open(GPU_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.inputs.exists() or args.output.exists():
            raise FileExistsError("Use new evidence paths")
        data = json.loads(args.timing.read_text())
        with gzip.open(args.inputs, "xt") as f:
            json.dump({"rows": select_paths(data)}, f, separators=(",", ":"))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "inkling_bench.stock_oracle",
                str(args.inputs),
                str(args.output),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("timing", "inputs", "output"):
        p.add_argument(field, type=Path)
    main(p.parse_args())
