"""Shared paths, host checks and isolation guards for Experiment 15F.

Isolation rules (Option 4A):
- No code runs from the live checkout. Controls run from a detached fcc1d88 worktree.
- Every worker sets PYTHONPATH to one worktree's src and asserts mlx_dspark.__file__ on it.
- The live server on :18129 gets one GET /health idle check per GPU phase, nothing more.
- Calibration reads a run-local copy of ~/.cache/mlx_dspark (CACHE_DIR redirect).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path("/Users/shriramsunder/Projects/MLResearch/TPSExperiments")
EXP = ROOT / "experiments/15-upstream-and-drafter-audit"
LIVE = ROOT / "mlx-dspark"
STAGING = "/tmp/mlx-dspark-exp15f-staging"
BASELINE = "/tmp/mlx-dspark-exp15f-baseline"
PYTEST_DIR = "/tmp/exp15f-pytest"
PYTHON = Path.home() / ".local/share/inkling-mlx/venv/bin/python"
REV = "fcc1d889d124d5c1f5036bfa963dd7adf3308eae"
LIVE_CAL = Path.home() / ".cache/mlx_dspark/calibration.json"
LIVE_STATE = Path.home() / ".local/share/inkling-mlx/upgrade-state.json"
SERVER_LOG = Path.home() / ".local/share/inkling-mlx/server.log"
E11 = ROOT / "experiments/11-m3max-turbo-v2-v3"
E12 = ROOT / "experiments/12-nvfp4-and-chat-probes"
E14 = ROOT / "experiments/14-dflash2-drafter-alignment"
E14_RUN1 = E14 / "runs/20261207T105929Z-exp14"
E14_RUN2 = E14 / "runs/20261207T112711Z-exp14-run2"

TARGETS = {
    "base": ("thinkingmachines/Inkling-2-Mini", "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"),
    "uncensored": ("OpenUncensored/Inkling-2-Mini-Uncensored", "4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487"),
}
DRAFTER = ("incoai/Inkling-2-Mini-DFlash2", "4f9088ea66c21f2b99ed657d1941c306b03e84d2")

# Exp 12 / Exp 14 locked engine settings (bench_nvfp4_paired.SETTINGS, arm_env(False)).
SETTINGS = dict(
    INKLING_TURBO="1",
    INKLING_TURBO_PRECISION="qvgo8",
    DRAFTER_Q8="1",
    FRSPEC="1",
    METAL_TREE="1",
    DCUT="1",
    DCUT_TAU_T0="0.20",
    DCUT_GAMMA_T0="1.0",
    DCUT_TAU_T1="0.08",
    DCUT_GAMMA_T1="1.35",
    SMART_LOOKUP="0",
    TREE_NODES_T0="0",
    TREE_NODES_T1="0",
    INKLING_MXFP8_TO_NVFP4="0",
)
ENGINE_ENV = {"MLX_DSPARK_" + k: v for k, v in SETTINGS.items()}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path: Path):
    return json.loads(Path(path).read_text())


def cmd(*args, cwd=None) -> str:
    return subprocess.check_output([str(a) for a in args], text=True, cwd=cwd).rstrip()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_state(path: str) -> dict:
    return dict(
        path=path,
        head=cmd("git", "-C", path, "rev-parse", "HEAD"),
        branch=cmd("git", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"),
        status=cmd("git", "-C", path, "status", "--short"),
    )


def live_state() -> dict:
    """The live checkout must stay on main at fcc1d88 with an empty status."""
    st = tree_state(str(LIVE))
    assert st["head"] == REV and st["branch"] == "main" and st["status"] == "", st
    return st


def host_sample() -> dict:
    return dict(
        utc=utc(),
        load=list(os.getloadavg()),
        power=cmd("pmset", "-g", "ps"),
        thermal=cmd("pmset", "-g", "therm"),
    )


def check_host(sample: dict, max_load: float = 12.0) -> None:
    """Stop conditions: battery power, a thermal warning, a CPU speed limit, high load."""
    if "AC Power" not in sample["power"]:
        raise RuntimeError(f"Not on AC power: {sample['power']}")
    therm = sample["thermal"].lower()
    for line in therm.splitlines():
        if "warning level" in line and "no " not in line and not any(
            w in line for w in ("normal", "nominal")
        ):
            raise RuntimeError(f"Thermal warning: {line}")
        for key in ("cpu_speed_limit", "speed_limit", "scheduler_limit"):
            if key in line and "=" in line:
                try:
                    if int(line.split("=")[-1].strip()) < 100:
                        raise RuntimeError(f"Thermal limit: {line}")
                except ValueError:
                    pass
    if sample["load"][0] > max_load:
        raise RuntimeError(f"Host load too high: {sample['load']}")


def wait_quiet(max_load: float = 12.0, timeout_s: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        s = host_sample()
        try:
            check_host(s, max_load)
            return s
        except RuntimeError as exc:
            if "load" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(5)


def live_idle_check() -> dict:
    """One read-only GET /health on :18129, before a GPU phase. Not polled."""
    with urlopen("http://127.0.0.1:18129/health", timeout=5) as r:
        h = json.load(r)
    keep = {k: h.get(k) for k in ("status", "model", "target", "pid", "active_requests",
                                   "queued_requests", "mode", "turbo")}
    assert h.get("active_requests") == 0 and h.get("queued_requests") == 0, keep
    return keep


def phase_preflight(run: Path, name: str) -> dict:
    """AC power + host load + one idle check + live-tree state, logged to <run>/preflight-<name>.json."""
    sample = wait_quiet()
    rec = dict(
        phase=name,
        host=sample,
        live_idle=live_idle_check(),
        live_tree=live_state(),
        server_log_bytes=SERVER_LOG.stat().st_size,
        live_calibration_sha256=sha256(LIVE_CAL),
        upgrade_state_sha256=sha256(LIVE_STATE),
    )
    save(run / f"preflight-{name}.json", rec)
    return rec


def phase_postflight(run: Path, name: str) -> dict:
    pre = read(run / f"preflight-{name}.json")
    rec = dict(
        phase=name,
        host=host_sample(),
        live_tree=live_state(),
        server_log_bytes=SERVER_LOG.stat().st_size,
        live_calibration_sha256=sha256(LIVE_CAL),
        upgrade_state_sha256=sha256(LIVE_STATE),
    )
    rec["server_log_grew"] = rec["server_log_bytes"] != pre["server_log_bytes"]
    rec["live_calibration_unchanged"] = rec["live_calibration_sha256"] == pre["live_calibration_sha256"]
    rec["upgrade_state_unchanged"] = rec["upgrade_state_sha256"] == pre["upgrade_state_sha256"]
    save(run / f"postflight-{name}.json", rec)
    return rec


def worker_env(src_root: str, extra: dict | None = None) -> dict:
    """Production-default engine env for one worktree, independent of the login shell."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLX_DSPARK_")}
    env.pop("PYTHONPATH", None)
    env.update(ENGINE_ENV)
    env.update(
        PYTHONPATH=f"{src_root}/src",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    if extra:
        env.update(extra)
    return env


def assert_engine(src_root: str):
    """Call inside a worker after import: the engine must come from the named worktree."""
    import mlx_dspark

    f = mlx_dspark.__file__
    assert f.startswith(src_root + "/src/"), (f, src_root)
    assert Path(sys.executable) == PYTHON, sys.executable
    return f


def snapshot(repo: str, rev: str) -> str:
    from huggingface_hub import snapshot_download

    p = snapshot_download(repo, revision=rev, local_files_only=True)
    assert Path(p).name == rev, p
    return p
