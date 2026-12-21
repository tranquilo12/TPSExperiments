"""Give one benchmark exclusive use of the GPU, then restore the managed server.

Protocol:
  1. Lock ``/tmp/tps-suite-gpu.lock``.
  2. Record the ``local.inkling-mlx`` service state and server identity.
  3. Poll until no foreign process, upgrade window or runtime drift is present.
  4. With auto handover, unload the server and confirm its processes and ports are gone.
  5. Calibrate idle GPU memory and check the pre-run gates.
  6. Run the child command and cancel only that child on a violation.
  7. Reload the server if this guard unloaded it, then release the lock.

``--check`` performs steps 1 to 3 and reads telemetry. It cannot unload or load a
service. ``SIGKILL`` of the guard skips step 7; reload by hand in that case.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import http.client
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from tps_suite.core.power import CommandRunner, check_ac_power, check_power_and_memory, run_command
from tps_suite.core.results import MLX_DSPARK_ROOT
from tps_suite.core.telemetry import INVALID_THERMAL_STATES, TelemetryError, read_oneshot_telemetry

EXPECTED_MLX_DSPARK_HEAD = "2d35faeb607a22adb4bedada5f07b9528a9287de"
LOCK_PATH = Path("/tmp/tps-suite-gpu.lock")
SERVICE_LABEL = "local.inkling-mlx"
ROUTER_LABEL = "local.inkling-mlx.router"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
HEALTH_URL = "http://127.0.0.1:18129/health"
INKLING_HOME = Path.home() / ".local" / "share" / "inkling-mlx"
VENV_MARKER = "inkling-mlx/venv"
ROUTER_ARGV = (str(INKLING_HOME / "venv/bin/python"), str(INKLING_HOME / "bin/mlx-router.py"))
ROUTER_MAX_CPU_PCT = 20.0
SERVER_PORTS = "18129-18160"
NON_QWEN_EXPERIMENT = re.compile(r"experiments/(0[1-9]|1[0-5])-")
TMUX_PREFIX = "tps-exp"
QWEN_TMUX = re.compile(r"tps-exp1[6-9](\D|$)")
BLACKOUT_START = dt.time(4, 5)
BLACKOUT_END = dt.time(4, 30)
IDLE_GPU_PCT = 5.0
IDLE_MEMORY_MARGIN_GB = 0.5

EXIT_OK = 0
EXIT_ABORT = 1
EXIT_CANCELLED = 3
EXIT_RESTORE_FAILED = 4
_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class GuardError(RuntimeError):
    """The guard cannot give or keep exclusive GPU use."""

    def __init__(self, message: str, violations: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.violations = list(violations) or [message]


class GuardInterrupted(BaseException):
    """A termination signal arrived; unwind through the restore step."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"signal {signum}")
        self.signum = signum


@dataclass(frozen=True)
class Proc:
    """One row of the process table."""

    pid: int
    ppid: int
    pgid: int
    pcpu: float
    lstart: str
    command: str

    @property
    def identity(self) -> tuple[int, str]:
        return (self.pid, self.lstart)


def fetch_json(url: str, *, timeout_s: float = 3.0) -> dict[str, Any] | None:
    """GET a local JSON document without proxies; ``None`` when it is not ready."""
    try:
        with _OPENER.open(url, timeout=timeout_s) as response:
            payload = json.load(response)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return payload if isinstance(payload, dict) else None


def list_tmux_sockets(uid: int) -> list[str]:
    """Names of this user's tmux sockets; a name does not imply a live server."""
    base = Path(os.environ.get("TMUX_TMPDIR") or "/tmp") / f"tmux-{uid}"
    return sorted(p.name for p in base.iterdir()) if base.is_dir() else []


def _log(message: str) -> None:
    print(f"[gpu_guard] {message}", file=sys.stderr, flush=True)


@dataclass
class GuardConfig:
    """Policy values; the defaults are the live protocol."""

    auto_handover: bool = True
    poll_count: int = 3
    poll_interval_s: float = 20.0
    wait_timeout_s: float = 0.0
    block_max_duration_s: float = 3600.0
    allow_upgrade_window: bool = False
    watch_interval_s: float = 5.0
    watch_error_limit: int = 3
    kill_grace_s: float = 10.0
    exit_timeout_s: float = 60.0
    restore_timeout_s: float = 600.0
    restore_stable_s: float = 10.0
    calibration_samples: int = 3
    calibration_attempts: int = 30
    calibration_interval_s: float = 2.0
    expected_head: str = EXPECTED_MLX_DSPARK_HEAD
    check_idle_gpu: bool = True


@dataclass
class GuardDeps:
    """Every side effect of the guard, so that tests can replace each one."""

    runner: CommandRunner = run_command
    popen: Callable[..., Any] = subprocess.Popen
    killpg: Callable[[int, int], None] = os.killpg
    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic
    now: Callable[[], dt.datetime] = dt.datetime.now
    http_json: Callable[[str], dict[str, Any] | None] = fetch_json
    read_telemetry: Callable[[], Mapping[str, Any]] = read_oneshot_telemetry
    tmux_sockets: Callable[[int], list[str]] = list_tmux_sockets
    log: Callable[[str], None] = _log
    uid: int = os.getuid()
    own_pid: int = os.getpid()
    lock_path: Path = LOCK_PATH
    plist_path: Path = PLIST_PATH
    repo_path: Path = MLX_DSPARK_ROOT


# --- host inspection (read-only) -------------------------------------------


def service_state(deps: GuardDeps, label: str = SERVICE_LABEL) -> dict[str, Any]:
    """Loaded flag, state and PID of a user launchd service."""
    res = deps.runner(["launchctl", "print", f"gui/{deps.uid}/{label}"])
    loaded = res.returncode == 0
    state = re.search(r"^\tstate = (.+)$", res.stdout, re.MULTILINE) if loaded else None
    pid = re.search(r"^\tpid = (\d+)$", res.stdout, re.MULTILINE) if loaded else None
    return {
        "loaded": loaded,
        "state": state.group(1) if state else None,
        "pid": int(pid.group(1)) if pid else None,
    }


def parse_ps(text: str) -> list[Proc]:
    """Parse ``pid ppid pgid pcpu lstart(5 fields) command`` rows."""
    procs = []
    for line in text.splitlines():
        parts = line.split(None, 9)
        if len(parts) == 10:
            pid, ppid, pgid = (int(p) for p in parts[:3])
            procs.append(Proc(pid, ppid, pgid, float(parts[3]), " ".join(parts[4:9]), parts[9]))
    return procs


def list_processes(deps: GuardDeps) -> list[Proc]:
    """Current process table; an unreadable table is an error, never 'clear'."""
    res = deps.runner(["ps", "-axww", "-o", "pid=,ppid=,pgid=,pcpu=,lstart=,command="])
    procs = parse_ps(res.stdout) if res.returncode == 0 else []
    if not procs:
        raise GuardError(f"cannot read the process table (exit {res.returncode})")
    return procs


def _lineage(procs: Sequence[Proc], pid: int) -> set[int]:
    """``pid``, its ancestors and its descendants."""
    parents = {p.pid: p.ppid for p in procs}
    family = {pid}
    cursor = parents.get(pid)
    while cursor and cursor > 1 and cursor not in family:
        family.add(cursor)
        cursor = parents.get(cursor)
    below = {pid}
    while True:
        more = {p.pid for p in procs if p.ppid in below and p.pid not in below}
        if not more:
            return family | below
        below |= more


def classify_process(proc: Proc, router_pid: int | None) -> str | None:
    """Reason why ``proc`` breaks exclusivity, or ``None``."""
    if NON_QWEN_EXPERIMENT.search(proc.command):
        return "non-Qwen experiment process"
    if VENV_MARKER not in proc.command:
        return None
    is_router = (
        router_pid is not None
        and tuple(proc.command.split()) == ROUTER_ARGV
        and (proc.pid == router_pid or proc.ppid == router_pid)
    )
    if is_router:
        return None if proc.pcpu <= ROUTER_MAX_CPU_PCT else f"router is busy ({proc.pcpu:.0f}% CPU)"
    return "inkling-mlx venv process"


def process_violations(
    deps: GuardDeps,
    *,
    allowed: set[tuple[int, str]] = frozenset(),
    child_pgid: int | None = None,
) -> list[str]:
    """Foreign processes, ignoring this guard's family and allowed identities."""
    procs = list_processes(deps)
    family = _lineage(procs, deps.own_pid)
    router_pid = service_state(deps, ROUTER_LABEL)["pid"]
    found = []
    for proc in procs:
        if proc.pid in family or proc.identity in allowed or proc.pgid == child_pgid:
            continue
        reason = classify_process(proc, router_pid)
        if reason:
            found.append(f"{reason}: pid {proc.pid}: {proc.command[:160]}")
    return found


def tmux_violations(deps: GuardDeps) -> list[str]:
    """Live non-Qwen experiment tmux servers (stale sockets do not count)."""
    found = []
    for name in deps.tmux_sockets(deps.uid):
        if not name.startswith(TMUX_PREFIX) or QWEN_TMUX.match(name):
            continue
        res = deps.runner(["tmux", "-L", name, "list-sessions"])
        if res.returncode == 0:
            found.append(f"live experiment tmux server: {name}")
        elif res.returncode in (124, 127):
            found.append(f"cannot verify tmux server {name} (exit {res.returncode})")
    return found


def blackout_overlap(start: dt.datetime, duration_s: float) -> dt.datetime | None:
    """First daily 04:05-04:30 upgrade window that ``[start, start+duration]`` enters."""
    end = start + dt.timedelta(seconds=duration_s)
    day = start.date()
    while day <= end.date():
        opens = dt.datetime.combine(day, BLACKOUT_START)
        closes = dt.datetime.combine(day, BLACKOUT_END)
        if start < closes and end > opens:
            return opens
        day += dt.timedelta(days=1)
    return None


def repo_violations(deps: GuardDeps, expected_head: str) -> list[str]:
    """Require the pinned ``mlx-dspark`` commit and a clean tree."""
    repo = str(deps.repo_path)
    head = deps.runner(["git", "--no-optional-locks", "-C", repo, "rev-parse", "HEAD"])
    status = deps.runner(["git", "--no-optional-locks", "-C", repo, "status", "--porcelain"])
    if head.returncode != 0 or status.returncode != 0:
        return ["cannot read the mlx-dspark git state"]
    found = []
    if head.stdout.strip() != expected_head:
        found.append(f"mlx-dspark HEAD is {head.stdout.strip()[:12]}, expected {expected_head[:12]}")
    if status.stdout.strip():
        found.append(f"mlx-dspark tree is dirty ({len(status.stdout.strip().splitlines())} paths)")
    return found


def clear_violations(
    deps: GuardDeps,
    cfg: GuardConfig,
    *,
    allowed: set[tuple[int, str]] = frozenset(),
    child_pgid: int | None = None,
    horizon_s: float | None = None,
) -> list[str]:
    """One clear check: processes, tmux, upgrade window and runtime pin."""
    found = process_violations(deps, allowed=allowed, child_pgid=child_pgid)
    found += tmux_violations(deps)
    if not cfg.allow_upgrade_window:
        opens = blackout_overlap(deps.now(), cfg.block_max_duration_s if horizon_s is None else horizon_s)
        if opens:
            found.append(f"planned window overlaps the upgrade blackout at {opens:%Y-%m-%d %H:%M}")
    return found + repo_violations(deps, cfg.expected_head)


def port_violations(deps: GuardDeps) -> list[str]:
    """Require no listener on the server ports."""
    res = deps.runner(["lsof", "-nP", f"-iTCP:{SERVER_PORTS}", "-sTCP:LISTEN"])
    if res.returncode == 1 and not res.stdout.strip():
        return []
    if res.returncode == 0:
        return [f"a process listens on ports {SERVER_PORTS}: {res.stdout.strip().splitlines()[-1][:120]}"]
    return [f"cannot check ports {SERVER_PORTS} (exit {res.returncode})"]


# --- lock and signals -------------------------------------------------------


@contextlib.contextmanager
def gpu_lock(deps: GuardDeps, wait_timeout_s: float = 0.0) -> Iterator[None]:
    """Hold an exclusive ``flock`` for the whole protocol."""
    fd = os.open(deps.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        deadline = deps.monotonic() + wait_timeout_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if deps.monotonic() >= deadline:
                    raise GuardError(f"another guarded run holds {deps.lock_path}") from None
                deps.sleep(min(5.0, max(0.1, wait_timeout_s)))
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def _interrupt_on_signals() -> Iterator[None]:
    """Turn the first termination signal into an exception; drop later ones."""
    raised = []

    def handler(signum: int, _frame: object) -> None:
        if not raised:
            raised.append(signum)
            raise GuardInterrupted(signum)

    # A signal that is already ignored (nohup, a background job) stays ignored.
    previous = {s: signal.signal(s, handler) for s in _SIGNALS if signal.getsignal(s) != signal.SIG_IGN}
    try:
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


@contextlib.contextmanager
def _signals_ignored() -> Iterator[None]:
    """Ignore signals here and in child commands (ignored state survives exec)."""
    previous = {s: signal.signal(s, signal.SIG_IGN) for s in _SIGNALS}
    try:
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


# --- steps 3 to 7 -----------------------------------------------------------


def wait_until_clear(deps: GuardDeps, cfg: GuardConfig, allowed: set[tuple[int, str]]) -> None:
    """Step 3: require ``poll_count`` consecutive clear checks."""
    deadline = deps.monotonic() + cfg.wait_timeout_s
    clean = 0
    while True:
        found = clear_violations(deps, cfg, allowed=allowed)
        clean = 0 if found else clean + 1
        if clean >= cfg.poll_count:
            return
        if found and deps.monotonic() >= deadline:
            raise GuardError("clear check failed", found)
        deps.log(f"clear check {clean}/{cfg.poll_count}: {found or 'clear'}")
        deps.sleep(cfg.poll_interval_s)


def hand_over(deps: GuardDeps, cfg: GuardConfig, managed: Proc | None) -> None:
    """Step 4: unload the server and wait until its process is gone."""
    deps.log(f"booting out {SERVICE_LABEL} (pid {managed.pid if managed else 'none'})")
    deps.runner(["launchctl", "bootout", f"gui/{deps.uid}/{SERVICE_LABEL}"])
    deadline = deps.monotonic() + cfg.exit_timeout_s
    while True:
        alive = managed is not None and any(p.identity == managed.identity for p in list_processes(deps))
        if not alive and not service_state(deps)["loaded"]:
            return
        if deps.monotonic() >= deadline:
            raise GuardError(f"{SERVICE_LABEL} did not exit within {cfg.exit_timeout_s:.0f} s")
        deps.sleep(0.5)


def calibrate_idle(deps: GuardDeps, cfg: GuardConfig) -> float:
    """Step 5: median GPU memory over samples taken while the GPU is idle."""
    values: list[float] = []
    for _ in range(cfg.calibration_attempts):
        record = deps.read_telemetry()
        if record.get("gpu_device_pct", 100.0) <= IDLE_GPU_PCT and "gpu_in_use_gb" in record:
            values.append(float(record["gpu_in_use_gb"]))
            if len(values) >= cfg.calibration_samples:
                return statistics.median(values)
        deps.sleep(cfg.calibration_interval_s)
    raise GuardError(f"GPU did not stay at or below {IDLE_GPU_PCT:.0f}% for calibration")


def environment_violations(record: Mapping[str, Any], power: Mapping[str, Any]) -> list[str]:
    """AC power, nominal thermals and normal memory pressure."""
    found = list(power["failures"])
    thermal = record.get("thermal_state", "unknown")
    if thermal != "nominal":
        found.append(f"thermal state is {thermal}, not nominal")
    return found


def gate_violations(deps: GuardDeps, idle_gb: float) -> list[str]:
    """Step 5: pre-run gates on a fresh sample."""
    record = deps.read_telemetry()
    found = environment_violations(record, check_power_and_memory(runner=deps.runner))
    device = record.get("gpu_device_pct", 100.0)
    if device > IDLE_GPU_PCT:
        found.append(f"GPU utilization is {device:.0f}%, above {IDLE_GPU_PCT:.0f}%")
    in_use = record.get("gpu_in_use_gb", float("inf"))
    if in_use > idle_gb + IDLE_MEMORY_MARGIN_GB:
        found.append(f"GPU memory {in_use:.2f} GB is above idle {idle_gb:.2f} + {IDLE_MEMORY_MARGIN_GB} GB")
    return found


def watch_violations(
    deps: GuardDeps, cfg: GuardConfig, child_pgid: int, elapsed_s: float, horizon_s: float
) -> list[str]:
    """Step 6: conditions that cancel the child or invalidate its result."""
    found = clear_violations(deps, cfg, child_pgid=child_pgid, horizon_s=horizon_s)
    if not check_ac_power(runner=deps.runner)["ok"]:
        found.append("AC power was lost")
    thermal = deps.read_telemetry().get("thermal_state", "unknown")
    if thermal in INVALID_THERMAL_STATES:
        found.append(f"thermal state reached {thermal}")
    if elapsed_s > cfg.block_max_duration_s:
        found.append(f"child ran longer than the planned {cfg.block_max_duration_s:.0f} s")
    return found


def _signal_group(deps: GuardDeps, pgid: int, signum: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        deps.killpg(pgid, signum)


def _stop_child(deps: GuardDeps, cfg: GuardConfig, proc: Any) -> None:
    """TERM the child's process group, then KILL it after the grace period."""
    _signal_group(deps, proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=cfg.kill_grace_s)
    except subprocess.TimeoutExpired:
        _signal_group(deps, proc.pid, signal.SIGKILL)
        proc.wait()


def run_child(deps: GuardDeps, cfg: GuardConfig, argv: Sequence[str]) -> tuple[int, list[str], bool]:
    """Step 6: run the child in its own process group and watch it.

    Returns the exit status, the violations, and whether the guard cancelled the
    child. One more check follows a normal exit, so a short child is checked too.
    """
    proc = deps.popen(list(argv), start_new_session=True)
    started = deps.monotonic()
    errors = 0
    try:
        while True:
            try:
                proc.wait(timeout=cfg.watch_interval_s)
                exited = True
            except subprocess.TimeoutExpired:
                exited = False
            try:
                horizon = 0.0 if exited else cfg.watch_interval_s
                found = watch_violations(deps, cfg, proc.pid, deps.monotonic() - started, horizon)
                errors = 0
            except Exception as exc:  # noqa: BLE001 - any failed check counts
                errors += 1
                deps.log(f"watcher check failed ({errors}/{cfg.watch_error_limit}): {exc}")
                give_up = exited or errors >= cfg.watch_error_limit
                found = [f"watcher cannot verify the host: {exc}"] if give_up else []
            if exited:
                return proc.returncode, found, False
            if found:
                deps.log(f"cancelling child {proc.pid}: {found}")
                _stop_child(deps, cfg, proc)
                return proc.returncode, found, True
    finally:
        if proc.poll() is None:
            _stop_child(deps, cfg, proc)
        # Stragglers in the child's group must not hold GPU memory during restore.
        _signal_group(deps, proc.pid, signal.SIGKILL)


def restore_server(deps: GuardDeps, cfg: GuardConfig) -> bool:
    """Step 7: load the service again and wait for a stable healthy reply.

    ``bootstrap`` fails with error 5 while the old GPU process tears down, so the
    loop repeats it until the service is loaded. One healthy reply is not enough:
    a server that is about to exit after ``bootout`` still answers, so the reply
    must stay healthy for ``restore_stable_s``.
    """
    deadline = deps.monotonic() + cfg.restore_timeout_s
    next_kick = deps.monotonic() + 30.0
    healthy_since: float | None = None
    while True:
        health = None
        try:
            state = service_state(deps)
            if not state["loaded"]:
                deps.runner(["launchctl", "bootstrap", f"gui/{deps.uid}", str(deps.plist_path)])
            elif state["pid"] is None:
                if deps.monotonic() >= next_kick:
                    deps.runner(["launchctl", "kickstart", f"gui/{deps.uid}/{SERVICE_LABEL}"])
                    next_kick = deps.monotonic() + 30.0
            else:
                health = deps.http_json(HEALTH_URL)
        except Exception as exc:  # noqa: BLE001 - the restore must keep trying
            deps.log(f"restore step failed, will retry: {exc}")
        if health and health.get("status") == "ok":
            healthy_since = deps.monotonic() if healthy_since is None else healthy_since
            if deps.monotonic() - healthy_since >= cfg.restore_stable_s:
                return True
        else:
            healthy_since = None
            if deps.monotonic() >= deadline:
                return False
        deps.sleep(2.0)


def _restore_into(report: dict[str, Any], deps: GuardDeps, cfg: GuardConfig) -> None:
    """Restore with signals ignored and record the result."""
    with _signals_ignored():
        deps.log(f"restoring {SERVICE_LABEL}")
        report["server_restored"] = restore_server(deps, cfg)
    if report["server_restored"]:
        return
    report["ok"] = False
    report["exit_code"] = EXIT_RESTORE_FAILED
    report["violations"].append(f"{SERVICE_LABEL} is not healthy after restore")
    deps.log(f"RESTORE FAILED. Run: launchctl bootstrap gui/{deps.uid} {deps.plist_path}")


def run_guarded(argv: Sequence[str], cfg: GuardConfig, deps: GuardDeps) -> dict[str, Any]:
    """Run steps 1 to 7 around one child command."""
    report: dict[str, Any] = {
        "mode": "run",
        "ok": False,
        "violations": [],
        "child_returncode": None,
        "cancelled": False,
        "server_unloaded": False,
        "server_restored": None,
        "idle_gpu_gb": None,
        "exit_code": EXIT_ABORT,
    }
    try:
        with gpu_lock(deps, cfg.wait_timeout_s), _interrupt_on_signals():
            initial = service_state(deps)
            managed = next((p for p in list_processes(deps) if p.pid == initial["pid"]), None)
            report["service_before"] = {**initial, "lstart": managed.lstart if managed else None}
            if initial["loaded"] and not cfg.auto_handover:
                # Abort before the polls: manual handover never unloads a service.
                raise GuardError(f"{SERVICE_LABEL} is loaded and handover is manual")
            try:
                wait_until_clear(deps, cfg, {managed.identity} if managed else set())
                if initial["loaded"]:
                    # Set before bootout so an interrupt inside it still restores.
                    report["server_unloaded"] = True
                    hand_over(deps, cfg, managed)
                after = process_violations(deps) + port_violations(deps)
                if after:
                    raise GuardError("the host is not clear after handover", after)
                if cfg.check_idle_gpu:
                    report["idle_gpu_gb"] = calibrate_idle(deps, cfg)
                    gates = gate_violations(deps, report["idle_gpu_gb"])
                else:
                    record = deps.read_telemetry()
                    gates = environment_violations(record, check_power_and_memory(runner=deps.runner))
                if gates:
                    raise GuardError("pre-run gates failed", gates)
                code, found, cancelled = run_child(deps, cfg, argv)
                report["child_returncode"] = code
                report["violations"] = found
                report["cancelled"] = cancelled
                report["ok"] = not found and code == 0
                if found:
                    report["exit_code"] = EXIT_CANCELLED
                else:
                    report["exit_code"] = 128 - code if code < 0 else code
            finally:
                if report["server_unloaded"]:
                    try:
                        _restore_into(report, deps, cfg)
                    except GuardInterrupted:
                        # The handler raises only once, so this call completes.
                        _restore_into(report, deps, cfg)
                        raise
    except GuardError as exc:
        report["violations"] += exc.violations
    except TelemetryError as exc:
        report["violations"].append(f"telemetry failed: {exc}")
    except OSError as exc:
        report["violations"].append(f"operating system error: {exc}")
    except GuardInterrupted as exc:
        report["violations"].append(f"interrupted by signal {exc.signum}")
        if report["exit_code"] != EXIT_RESTORE_FAILED:
            report["exit_code"] = 128 + exc.signum
    return report


def check_only(cfg: GuardConfig, deps: GuardDeps) -> dict[str, Any]:
    """Steps 1 to 3 plus read-only telemetry. Never changes a service."""
    report: dict[str, Any] = {"mode": "check", "ok": False, "violations": [], "polls": []}
    try:
        with gpu_lock(deps, cfg.wait_timeout_s):
            initial = service_state(deps)
            managed = next((p for p in list_processes(deps) if p.pid == initial["pid"]), None)
            report["service"] = {**initial, "lstart": managed.lstart if managed else None}
            allowed = {managed.identity} if managed and cfg.auto_handover else set()
            found: list[str] = []
            for index in range(cfg.poll_count):
                if index:
                    deps.sleep(cfg.poll_interval_s)
                poll = clear_violations(deps, cfg, allowed=allowed)
                report["polls"].append(poll)
                found += [v for v in poll if v not in found]
            if initial["loaded"] and not cfg.auto_handover:
                found.append(f"{SERVICE_LABEL} is loaded and handover is manual")
            power = check_power_and_memory(runner=deps.runner)
            record = deps.read_telemetry()
            found += environment_violations(record, power)
            report["power"] = power
            report["telemetry"] = dict(record)
            report["expected_mlx_dspark_head"] = cfg.expected_head
            report["planned_block_s"] = cfg.block_max_duration_s
            report["violations"] = found
            report["ok"] = not found
    except GuardError as exc:
        report["violations"] += exc.violations
    except TelemetryError as exc:
        report["violations"].append(f"telemetry failed: {exc}")
    except OSError as exc:
        report["violations"].append(f"operating system error: {exc}")
    report["exit_code"] = EXIT_OK if report["ok"] else EXIT_ABORT
    return report


# --- CLI --------------------------------------------------------------------

_VALUE_FLAGS = frozenset(
    {"--poll-count", "--poll-interval", "--wait-timeout", "--block-max-duration", "--watch-interval"}
)


def split_command(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split guard flags from the child command, with or without ``--``."""
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            return list(argv[:index]), list(argv[index + 1 :])
        if not token.startswith("-"):
            return list(argv[:index]), list(argv[index:])
        index += 2 if token in _VALUE_FLAGS else 1
    return list(argv), []


def build_parser() -> argparse.ArgumentParser:
    """Flags of ``python -m tps_suite guard``."""
    defaults = GuardConfig()
    parser = argparse.ArgumentParser(
        prog="tps_suite guard",
        usage="%(prog)s [options] (--check | -- COMMAND ...)",
        description="Run a command with exclusive GPU use.",
    )
    parser.add_argument("--check", action="store_true", help="read-only clear check")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    parser.add_argument("--poll-count", type=int, default=defaults.poll_count)
    parser.add_argument("--poll-interval", type=float, default=defaults.poll_interval_s)
    parser.add_argument("--wait-timeout", type=float, default=defaults.wait_timeout_s)
    parser.add_argument("--block-max-duration", type=float, default=defaults.block_max_duration_s)
    parser.add_argument("--watch-interval", type=float, default=defaults.watch_interval_s)
    parser.add_argument("--manual-handover", action="store_true", help="never unload the server")
    parser.add_argument("--allow-upgrade-window", action="store_true")
    parser.add_argument(
        "--skip-idle-gpu-check",
        action="store_true",
        help="for non-timed numerical parity checks only; skip GPU idle calibration",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, deps: GuardDeps | None = None) -> int:
    """CLI entry; returns the child exit status or a guard status."""
    parser = build_parser()
    flags, command = split_command(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(flags)
    if args.check and command:
        parser.error("--check does not take a command")
    if not args.check and not command:
        parser.error("give --check or a command after --")
    if args.poll_count < 1 or args.watch_interval <= 0 or args.block_max_duration <= 0:
        parser.error("poll count, watch interval and block duration must be positive")
    cfg = GuardConfig(
        auto_handover=not args.manual_handover,
        poll_count=args.poll_count,
        poll_interval_s=args.poll_interval,
        wait_timeout_s=args.wait_timeout,
        block_max_duration_s=args.block_max_duration,
        watch_interval_s=args.watch_interval,
        allow_upgrade_window=args.allow_upgrade_window,
        check_idle_gpu=not args.skip_idle_gpu_check,
    )
    deps = deps or GuardDeps()
    report = check_only(cfg, deps) if args.check else run_guarded(command, cfg, deps)
    # A child owns stdout, so a run report goes to stderr.
    stream = sys.stdout if args.check else sys.stderr
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True), file=stream)
    else:
        print(f"guard {report['mode']}: {'OK' if report['ok'] else 'NOT OK'}", file=stream)
        for violation in report["violations"]:
            print(f"  - {violation}", file=stream)
    return report["exit_code"]
