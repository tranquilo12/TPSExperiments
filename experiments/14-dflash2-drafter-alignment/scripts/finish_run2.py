"""Run the remaining stages after the teacher worker restores the live service."""

from pathlib import Path
import json
import sys
import time
from host import run_quiet
from paired_report import finish
from seal_cache import seal


def main(run):
    teacher = run / "teacher-host.json"
    while True:
        receipt = json.loads(teacher.read_text())
        if receipt.get("error"):
            raise RuntimeError(receipt["error"])
        if "end" in receipt:
            assert (
                receipt["worker_success"] and receipt["restored"]["ready_backends"] == 1
            )
            break
        time.sleep(5)
    seal(run)
    run_quiet(
        run, "training", [["parity.py", "audit"], ["train.py"], ["merge_best.py"]]
    )
    labels = ("A1", "B1", "B2", "A2")
    targets = ("base", "uncensored")
    run_quiet(
        run, "paired", [["benchmark.py", k + "/" + a] for a in labels for k in targets]
    )
    run_quiet(run, "greedy", [["greedy_audit.py", k] for k in targets])
    finish(run)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
