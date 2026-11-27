"""Compare candidate coverage on the same visible answer text from the longer conversations."""

import argparse
import gzip
import json
from pathlib import Path

from .fixed_grid import sha
from .selector_width import BASE, generate_row, local_stack, stamp, write_json
from .selector_width_replay import PairedTrace, describe


def run(output, traces):
    if output.exists() or traces.exists():
        raise FileExistsError("Use new output filenames")
    reference = BASE / "selector_visible_traces.jsonl.gz"
    prior = json.loads((BASE / "selector_visible.json").read_text())
    if prior["status"] != "complete" or sha(reference) != prior["trace_sha256"]:
        raise ValueError("Invalid visible-answer reference")
    meta = dict(status="running", start=stamp(), reference=sha(reference), cells=[])
    try:
        with local_stack(meta) as (target, tok, draft), gzip.open(reference, "rt") as source:
            with gzip.open(traces, "xt") as sink:
                for line in source:
                    old = json.loads(line)
                    trace = PairedTrace(target, draft)
                    with trace.capture():
                        row = generate_row(
                            target,
                            tok,
                            draft,
                            old["prompt_ids"],
                            16,
                            old["temp"],
                            old["seed"],
                            prior["budget"],
                        )
                    if row["ids"] != old["output_ids"] or row["visible"] is None:
                        raise ValueError("Visible answer differs from the reference")
                    left, right = old["bounds"]
                    start, end = old["starts"][left], old["starts"][right]
                    if (row["visible"]["start"], row["visible"]["end"]) != (start, end):
                        raise ValueError("Visible interval differs")
                    narrow = trace.score(row["ids"], row["commits"], old["temp"])[start:end]
                    wide = trace.wider().score(row["ids"], row["commits"], old["temp"])[start:end]
                    if narrow != old["slots"]:
                        raise ValueError("K16 reference coverage differs")
                    cell = dict(
                        case=old["case"],
                        temp=old["temp"],
                        seed=old["seed"],
                        tokens=end - start,
                        start=start,
                        end=end,
                        k16=describe(narrow),
                        k32=describe(wide),
                    )
                    sink.write(json.dumps({**cell, "slots32": wide}, separators=(",", ":")) + "\n")
                    sink.flush()
                    meta["cells"].append(cell)
                    print("Matched visible answer", cell, flush=True)
                    del trace
        meta.update(status="complete", traces_sha256=sha(traces), collector_sha256=sha(__file__))
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["end"] = stamp()
        write_json(output, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("traces", type=Path)
    args = p.parse_args()
    run(args.output, args.traces)
