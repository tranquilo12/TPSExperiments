"""Run benchmark passes in a fixed (ABBA) order, one process per pass, beside the idle live server.

Usage: python3 bench_run.py <run> <phase> LABEL=TREE[@BRANCH]:TARGET:SCHEDULE ...
  TREE is `baseline` (detached fcc1d88 worktree) or `staging` (exp15f worktree).
  @BRANCH checks that branch out in the staging worktree before the pass (clean tree required).
Writes <run>/<phase>-<LABEL>.json per pass, <run>/<phase>-runtime.json, <run>/<phase>-hardware.jsonl.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp15f_common as C  # noqa: E402

TREES = {"baseline": C.BASELINE, "staging": C.STAGING}
TELEMETRY = C.ROOT / "bench/serving-bench/hw_telemetry"


def ensure_calibration(run: Path) -> dict:
    dest = run / "calibration"
    if not dest.exists():
        shutil.copytree(C.LIVE_CAL.parent, dest)
    return dict(copy=str(dest), sha256=C.sha256(dest / "calibration.json"),
                live_sha256=C.sha256(C.LIVE_CAL))


def main():
    run, phase, specs = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    assert str(run).startswith(str(C.EXP / "runs")), run
    passes = []
    for spec in specs:
        label, rest = spec.split("=", 1)
        tree_part, key, schedule = rest.split(":")
        alias, _, branch = tree_part.partition("@")
        passes.append(dict(label=label, tree=TREES[alias], branch=branch or None, key=key, schedule=schedule))
    runtime = dict(phase=phase, passes=passes, calibration=ensure_calibration(run), host=[], workers=[])
    runtime["preflight"] = C.phase_preflight(run, phase)
    rt_path = run / f"{phase}-runtime.json"
    C.save(rt_path, runtime)
    trace = (run / f"{phase}-hardware.jsonl").open("a")
    monitor = subprocess.Popen([str(TELEMETRY), "500"], stdout=trace, stderr=subprocess.DEVNULL)
    try:
        for p in passes:
            if p["branch"]:
                st = C.tree_state(p["tree"])
                assert st["status"] == "", st
                if st["branch"] != p["branch"]:
                    subprocess.run(["git", "-C", p["tree"], "checkout", "-q", p["branch"]], check=True)
            tree = C.tree_state(p["tree"])
            assert tree["status"] == "" and (p["branch"] is None or tree["branch"] == p["branch"]), tree
            out = run / f"{phase}-{p['label']}.json"
            if out.exists() and C.read(out).get("complete"):
                print("skip complete", out.name, flush=True)
                continue
            sample = C.wait_quiet()
            sample["before"] = p["label"]
            runtime["host"].append(sample)
            env = C.worker_env(p["tree"])
            argv = [str(C.PYTHON), "-B", "-u", str(HERE / "bench_worker.py"), str(run), str(out),
                    p["tree"], p["key"], p["schedule"]]
            rec = dict(label=p["label"], argv=argv, tree=tree, start=C.utc(),
                       server_log_before=C.SERVER_LOG.stat().st_size,
                       swap_before=C.cmd("sysctl", "-n", "vm.swapusage"))
            runtime["workers"].append(rec)
            C.save(rt_path, runtime)
            print(phase, p["label"], tree["branch"], tree["head"][:7], p["key"], p["schedule"], flush=True)
            with (run / f"{phase}-worker.log").open("a") as log:
                proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(run))
                rec["pid"] = proc.pid
                try:
                    while True:
                        try:
                            rc = proc.wait(timeout=10)
                            break
                        except subprocess.TimeoutExpired:
                            s = C.host_sample()
                            s["during"] = p["label"]
                            runtime["host"].append(s)
                            C.check_host(s, max_load=40.0)       # AC + thermal stop; load is logged
                            assert monitor.poll() is None
                            C.save(rt_path, runtime)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    rec.update(end=C.utc(), returncode=proc.wait(),
                               server_log_after=C.SERVER_LOG.stat().st_size,
                               swap_after=C.cmd("sysctl", "-n", "vm.swapusage"))
                    rec["server_log_grew"] = rec["server_log_after"] != rec["server_log_before"]
                    if rec["server_log_grew"]:
                        with C.SERVER_LOG.open("rb") as fh:
                            fh.seek(rec["server_log_before"])
                            rec["server_log_new"] = fh.read(4000).decode("utf-8", "replace")
                        print("CONTAMINATION", p["label"], rec["server_log_new"][:300], flush=True)
                    C.save(rt_path, runtime)
            if rc:
                raise RuntimeError(f"{p['label']} exited with {rc}")
    finally:
        monitor.terminate()
        monitor.wait()
        trace.close()
        runtime["postflight"] = C.phase_postflight(run, phase)
        C.save(rt_path, runtime)
    print(json.dumps({k: runtime["postflight"][k] for k in ("server_log_grew", "live_calibration_unchanged",
                                                            "upgrade_state_unchanged")}))


if __name__ == "__main__":
    main()
