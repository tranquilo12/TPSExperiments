"""Run one experiment stage on the quiet host, then restore the live service."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = Path.home() / ".local/share/inkling-mlx/venv/bin/python"
PLIST = Path.home() / "Library/LaunchAgents/local.inkling-mlx.plist"
GUI = f"gui/{os.getuid()}"
SERVICE = GUI + "/local.inkling-mlx"
ENGINE = ROOT / "mlx-dspark"
REV = "fcc1d889d124d5c1f5036bfa963dd7adf3308eae"
TELEMETRY = ROOT / "bench/serving-bench/hw_telemetry"


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def output(*cmd):
    return sp.check_output(cmd, text=True).strip()


def health(port):
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
        return json.load(response)


def engine():
    state = dict(
        revision=output("git", "-C", ENGINE, "rev-parse", "HEAD"),
        status=output("git", "-C", ENGINE, "status", "--short"),
    )
    assert state == dict(revision=REV, status=""), state
    return state


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loaded():
    return sp.run(["launchctl", "print", SERVICE], capture_output=True).returncode == 0


def wait_for(fn, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if result := fn():
                return result
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(fn.__name__)


def run_quiet(run, label, workers):
    assert run.is_dir() and run.parent == HERE.parent / "runs"
    assert Path(sys.executable) == PYTHON
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert [version(x) for x in ("mlx", "mlx-dspark")] == ["0.32.5", "0.21.4"]
    assert output("sysctl", "-n", "machdep.cpu.brand_string") == "Apple M3 Max"
    before = health(18129)
    assert before["active_requests"] == before["queued_requests"] == 0
    assert health(18128)["ready_backends"] == 1 and loaded()
    receipt = dict(
        start=time.time(),
        original=before,
        engine_start=engine(),
        config_start=digest(PLIST),
        commands=workers,
        power=[],
    )
    monitor = None
    logfile = run / f"{label}-host.json"
    save(logfile, receipt)
    cal = run / "calibration"
    if not cal.exists():
        shutil.copytree(Path.home() / ".cache/mlx_dspark", cal)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        sp.run(["launchctl", "bootout", SERVICE], check=True)
        wait_for(lambda: not loaded(), 120)

        # Wait for the previous server process to exit before allocating the next model.
        def old_pid_gone():
            try:
                os.kill(before["pid"], 0)
            except ProcessLookupError:
                return True
            return False

        wait_for(old_pid_gone, 120)
        with (run / f"{label}-hardware.jsonl").open("x") as trace:
            monitor = sp.Popen([TELEMETRY, "500"], stdout=trace)
            for script, *args in workers:
                with (run / f"{label}-worker.log").open("a") as log:
                    proc = sp.Popen(
                        [PYTHON, "-Bu", HERE / script, run, *args],
                        stdout=log,
                        stderr=sp.STDOUT,
                        env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
                    )
                    try:
                        while True:
                            assert monitor.poll() is None
                            receipt["power"].append(
                                dict(wall=time.time(), pmset=output("pmset", "-g", "batt"))
                            )
                            save(logfile, receipt)
                            try:
                                rc = proc.wait(timeout=10)
                                break
                            except sp.TimeoutExpired:
                                continue
                        if rc:
                            raise RuntimeError(f"{script} {args} exited with {rc}")
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                        proc.wait()
        receipt["worker_success"] = True
    except BaseException as exc:
        receipt["error"] = repr(exc)
        raise
    finally:
        if monitor is not None:
            monitor.terminate()
            monitor.wait()
        if not loaded():
            sp.run(["launchctl", "bootstrap", GUI, PLIST], check=True)

        def restored():
            p, r = health(18129), health(18128)
            return (
                r
                if (
                    p["status"] == "ok"
                    and p["target"] == before["target"]
                    and r["ready_backends"] == 1
                    and p["model"] in r["models"]
                    and r["backends"][0]["pid"] == p["pid"]
                )
                else None
            )

        receipt["restored"] = wait_for(restored, 420)
        receipt.update(end=time.time(), engine_end=engine(), config_end=digest(PLIST))
        save(logfile, receipt)
        assert receipt["config_start"] == receipt["config_end"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("label")
    parser.add_argument("script")
    parser.add_argument("arguments", nargs="*")
    a = parser.parse_args()
    run_quiet(a.run.resolve(), a.label, [[a.script, arg] for arg in a.arguments] or [[a.script]])
