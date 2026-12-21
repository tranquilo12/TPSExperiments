"""Tests for the GPU exclusivity guard, on a simulated host.

No test may touch the real host: :class:`FakeHost` supplies each dependency, and
an autouse fixture makes real commands, signals and HTTP requests raise.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import http.client
import io
import json
import os
import signal
import subprocess
from pathlib import Path

import pytest

from tps_suite.core import gpu_guard as guard
from tps_suite.core.power import CommandResult
from tps_suite.core.telemetry import TelemetryError

LSTART = "Fri Dec 11 00:18:18 2026"
VENV_PY = guard.ROUTER_ARGV[0]
ROUTER_CMD = " ".join(guard.ROUTER_ARGV)
SERVER_CMD = f"{VENV_PY} {guard.INKLING_HOME}/venv/bin/mlx-dspark serve --port 18129"
CHILD_PID = 9000


@pytest.fixture(autouse=True)
def forbid_real_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **_kwargs: object):
        raise AssertionError(f"real side effect attempted: {args}")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "killpg", refuse)
    monkeypatch.setattr(guard._OPENER, "open", refuse)


class FakeChild:
    def __init__(self, host: "FakeHost") -> None:
        self.host = host
        self.pid = CHILD_PID
        self.returncode: int | None = None
        self.ends_at = 0.0

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        if self.host.on_child_wait:
            self.host.on_child_wait(self.host)
        if timeout is None or self.host.t + timeout >= self.ends_at:
            self.host.t = max(self.host.t, self.ends_at)
            self.returncode = self.host.child_code
            return self.returncode
        self.host.t += timeout
        raise subprocess.TimeoutExpired("child", timeout)


class FakeHost:
    """A small model of launchd, the process table, git and the sensors."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.t = 0.0
        self.base = dt.datetime(2026, 12, 13, 12, 0, 0)
        self.calls: list[list[str]] = []
        self.events: list[str] = []
        self.logs: list[str] = []
        self.loaded = True
        self.server_pid: int | None = 31854
        self.server_lstart = LSTART
        self.router_pid = 1641
        self.router_cpu = 0.2
        self.extra_procs: list[tuple[int, str]] = []
        self.head = guard.EXPECTED_MLX_DSPARK_HEAD
        self.dirty = ""
        self.git_rc = 0
        self.ps_rc = 0
        self.power = "AC Power"
        self.pressure = "1"
        self.listeners = ""
        self.lsof_rc: int | None = None
        self.sockets: list[str] = []
        self.tmux_rc: dict[str, int] = {}
        self.telemetry = {"gpu_device_pct": 2, "gpu_in_use_gb": 1.0, "thermal_state": "nominal"}
        self.telemetry_error = False
        self.bootout_unloads = True
        self.bootstrap_errors = 0
        self.healthy = True
        self.pid_after_bootstrap: int | None = 40000
        self.child_duration = 12.0
        self.child_code = 0
        self.child_ignores_term = False
        self.child: FakeChild | None = None
        self.popen_error: Exception | None = None
        self.on_child_wait = None
        self.on_run = None

    # -- dependencies ------------------------------------------------------
    def deps(self) -> guard.GuardDeps:
        return guard.GuardDeps(
            runner=self.runner,
            popen=self.popen,
            killpg=self.killpg,
            sleep=self.sleep,
            monotonic=lambda: self.t,
            now=lambda: self.base + dt.timedelta(seconds=self.t),
            http_json=self.http_json,
            read_telemetry=self.read_telemetry,
            tmux_sockets=lambda _uid: list(self.sockets),
            log=self.logs.append,
            uid=501,
            own_pid=500,
            lock_path=self.tmp_path / "gpu.lock",
            plist_path=self.tmp_path / "server.plist",
            repo_path=self.tmp_path / "mlx-dspark",
        )

    def sleep(self, seconds: float) -> None:
        self.t += seconds

    def ps_text(self) -> str:
        rows = [
            # The guard, and a parent shell whose text would match the rules.
            (400, 1, 400, 0.0, LSTART, "zsh -c 'run experiments/14-x/run.sh'"),
            (500, 400, 400, 0.0, LSTART, "python -m tps_suite guard"),
            (self.router_pid, 1, self.router_pid, self.router_cpu, LSTART, ROUTER_CMD),
            (91528, 1, 91528, 0.0, LSTART, f"{guard.INKLING_HOME}/MLXMonitor.app/Contents/MacOS/MLXMonitor"),
        ]
        if self.loaded and self.server_pid:
            rows.append((self.server_pid, 1, self.server_pid, 0.0, self.server_lstart, SERVER_CMD))
        rows += [(pid, 1, pid, 0.0, LSTART, cmd) for pid, cmd in self.extra_procs]
        if self.child and self.child.returncode is None:
            rows.append((CHILD_PID, 500, CHILD_PID, 99.0, LSTART, f"{VENV_PY} child.py"))
            rows.append((9001, 1, CHILD_PID, 99.0, LSTART, f"{VENV_PY} grandchild.py"))
        return "".join(f"{p:>6} {pp:>5} {g:>5} {c:>5} {ls}     {cmd}\n" for p, pp, g, c, ls, cmd in rows)

    def runner(self, argv, **_kwargs) -> CommandResult:
        argv = list(argv)
        self.calls.append(argv)
        if self.on_run:
            self.on_run(self, argv)
        tool = argv[0]
        if tool == "launchctl":
            return self.launchctl(argv)
        if tool == "ps":
            return CommandResult(self.ps_rc, self.ps_text())
        if tool == "git":
            out = self.head + "\n" if "rev-parse" in argv else self.dirty
            return CommandResult(self.git_rc, out)
        if tool == "tmux":
            return CommandResult(self.tmux_rc.get(argv[2], 1))
        if tool == "lsof":
            if self.lsof_rc is not None:
                return CommandResult(self.lsof_rc)
            return CommandResult(0 if self.listeners else 1, self.listeners)
        if tool == "pmset":
            return CommandResult(0, f"Now drawing from '{self.power}'\n 100%;\n")
        if tool == "memory_pressure":
            return CommandResult(0, "Swapins: 1\nSwapouts: 2\nSystem-wide memory free percentage: 70%\n")
        if argv[-1] == "vm.swapusage":
            return CommandResult(0, "total = 1.00M  used = 0.00M\n")
        return CommandResult(0, self.pressure)

    def launchctl(self, argv: list[str]) -> CommandResult:
        action = argv[1]
        if action == "print":
            if argv[2].endswith(guard.ROUTER_LABEL):
                return CommandResult(0, f"x = {{\n\tstate = running\n\tpid = {self.router_pid}\n}}\n")
            if not self.loaded:
                return CommandResult(113, "", "Could not find service")
            pid = f"\tpid = {self.server_pid}\n" if self.server_pid else ""
            return CommandResult(0, f"x = {{\n\tstate = running\n{pid}}}\n")
        self.events.append(action)
        if action == "bootout" and self.bootout_unloads:
            self.loaded = False
        if action == "bootstrap":
            if self.bootstrap_errors:
                self.bootstrap_errors -= 1
                return CommandResult(5, "", "Bootstrap failed: 5: Input/output error")
            self.loaded, self.server_pid = True, self.pid_after_bootstrap
        if action == "kickstart":
            self.server_pid = 40001
        return CommandResult(0)

    def http_json(self, url: str):
        assert url == guard.HEALTH_URL
        return {"status": "ok"} if self.healthy and self.loaded and self.server_pid else None

    def read_telemetry(self):
        if self.telemetry_error:
            raise TelemetryError("no telemetry record")
        return dict(self.telemetry)

    def popen(self, argv, **kwargs) -> FakeChild:
        assert kwargs == {"start_new_session": True}
        if self.popen_error:
            raise self.popen_error
        self.events.append("popen")
        self.child = FakeChild(self)
        self.child.ends_at = self.t + self.child_duration
        return self.child

    def killpg(self, pgid: int, signum: int) -> None:
        assert pgid == CHILD_PID, "only the child's process group may be signalled"
        assert self.child is not None
        if self.child.returncode is not None:
            raise ProcessLookupError
        self.events.append(f"kill:{signal.Signals(signum).name}")
        if signum == signal.SIGKILL or not self.child_ignores_term:
            self.child.returncode = -signum

    # -- helpers -----------------------------------------------------------
    def run(self, **config) -> dict:
        return guard.run_guarded(["python", "child.py"], guard.GuardConfig(**config), self.deps())

    def check(self, **config) -> dict:
        return guard.check_only(guard.GuardConfig(**config), self.deps())


@pytest.fixture
def host(tmp_path: Path) -> FakeHost:
    return FakeHost(tmp_path)


def text(report: dict) -> str:
    return "\n".join(report["violations"])


def service_actions(host: FakeHost) -> list[str]:
    return [c[1] for c in host.calls if c[0] == "launchctl" and c[1] != "print"]


# --- the normal protocol ----------------------------------------------------


def test_auto_handover_full_protocol(host: FakeHost) -> None:
    report = host.run()
    assert report["ok"], report
    assert report["exit_code"] == 0 and report["server_restored"] is True
    assert report["idle_gpu_gb"] == 1.0
    assert report["service_before"] == {"loaded": True, "state": "running", "pid": 31854, "lstart": LSTART}
    assert host.events == ["bootout", "popen", "bootstrap"]
    # Step 2 is the first command, and three clear polls precede the bootout.
    assert host.calls[0] == ["launchctl", "print", "gui/501/local.inkling-mlx"]
    before = host.calls[: next(i for i, c in enumerate(host.calls) if c[1] == "bootout")]
    assert sum(c[0] == "git" and "rev-parse" in c for c in before) == 3
    assert all("--no-optional-locks" in c for c in host.calls if c[0] == "git")
    # The lock is free afterwards.
    with guard.gpu_lock(host.deps()):
        pass


def test_server_not_loaded_is_never_touched(host: FakeHost) -> None:
    host.loaded = False
    report = host.run()
    assert report["ok"] and not report["server_unloaded"] and report["server_restored"] is None
    assert host.events == ["popen"]


def test_manual_handover_aborts_at_once(host: FakeHost) -> None:
    report = host.run(auto_handover=False)
    assert report["exit_code"] == guard.EXIT_ABORT
    assert "handover is manual" in text(report)
    assert host.events == [] and host.t == 0.0


def test_manual_handover_runs_when_server_is_unloaded(host: FakeHost) -> None:
    host.loaded = False
    assert host.run(auto_handover=False)["ok"]


# --- step 3 -----------------------------------------------------------------


def set_attr(name, value):
    return lambda host: setattr(host, name, value)


def live_tmux(name: str, rc: int = 0):
    def apply(host: FakeHost) -> None:
        host.sockets = [name]
        host.tmux_rc = {name: rc}

    return apply


def restart_server_after_first_ps(host: FakeHost) -> None:
    def hook(h: FakeHost, argv: list[str]) -> None:
        if argv[0] == "ps" and sum(c[0] == "ps" for c in h.calls) == 2:
            h.server_lstart = "Sun Dec 13 12:00:00 2026"

    host.on_run = hook


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (set_attr("extra_procs", [(777, "python /r/experiments/14-dflash/run.py")]), "non-Qwen experiment"),
        (set_attr("extra_procs", [(778, f"{VENV_PY} upgrade.py")]), "inkling-mlx venv process"),
        (set_attr("extra_procs", [(779, ROUTER_CMD)]), "inkling-mlx venv process: pid 779"),
        (set_attr("router_cpu", 90.0), "router is busy"),
        (live_tmux("tps-exp14"), "live experiment tmux server: tps-exp14"),
        (live_tmux("tps-exp15b", 127), "cannot verify tmux server"),
        (set_attr("head", "0" * 40), "HEAD is 000000000000"),
        (set_attr("dirty", " M a.py\n"), "tree is dirty (1 paths)"),
        (set_attr("git_rc", 128), "cannot read the mlx-dspark git state"),
        (set_attr("base", dt.datetime(2026, 12, 13, 4, 0)), "upgrade blackout at 2026-12-13 04:05"),
        (restart_server_after_first_ps, "inkling-mlx venv process: pid 31854"),
    ],
)
def test_clear_check_failures_abort_before_bootout(host: FakeHost, mutate, expected: str) -> None:
    mutate(host)
    report = host.run()
    assert report["exit_code"] == guard.EXIT_ABORT and not report["server_unloaded"]
    assert expected in text(report), text(report)
    assert host.events == []


def test_unreadable_process_table_fails_closed(host: FakeHost) -> None:
    host.ps_rc = 1
    report = host.run()
    assert "cannot read the process table" in text(report) and host.events == []


def test_router_pre_exec_fork_child_is_allowed() -> None:
    assert guard.classify_process(guard.Proc(99009, 1641, 1641, 0.2, LSTART, ROUTER_CMD), 1641) is None
    assert "router is busy" in str(
        guard.classify_process(guard.Proc(99009, 1641, 1641, 90.0, LSTART, ROUTER_CMD), 1641)
    )
    assert guard.classify_process(guard.Proc(99009, 1, 99009, 0.2, LSTART, ROUTER_CMD), 1641) == "inkling-mlx venv process"
    assert guard.classify_process(guard.Proc(99009, 1641, 1641, 0.2, LSTART, ROUTER_CMD), None) == "inkling-mlx venv process"


@pytest.mark.parametrize(
    "mutate",
    [
        live_tmux("tps-exp14", 1),  # stale socket
        live_tmux("tps-exp16"),  # a Qwen experiment
        live_tmux("snip-test"),
        set_attr("extra_procs", [(780, "python /r/experiments/16-qwen4/run.py")]),
    ],
)
def test_allowed_neighbours(host: FakeHost, mutate) -> None:
    mutate(host)
    assert host.run()["ok"]


def test_wait_timeout_waits_for_a_clear_host(host: FakeHost) -> None:
    host.extra_procs = [(777, "python experiments/09-x/a.py")]

    def hook(h: FakeHost, _argv) -> None:
        if h.t >= 40:
            h.extra_procs = []

    host.on_run = hook
    report = host.run(wait_timeout_s=200)
    assert report["ok"] and host.t >= 80


@pytest.mark.parametrize(
    ("start", "duration", "expected"),
    [
        (dt.datetime(2026, 12, 13, 3, 0), 3900, None),  # ends exactly at 04:05
        (dt.datetime(2026, 12, 13, 3, 0), 3901, dt.datetime(2026, 12, 13, 4, 5)),
        (dt.datetime(2026, 12, 13, 4, 29, 59), 10, dt.datetime(2026, 12, 13, 4, 5)),
        (dt.datetime(2026, 12, 13, 4, 30), 3600, None),
        (dt.datetime(2026, 12, 13, 23, 30), 6 * 3600, dt.datetime(2026, 12, 14, 4, 5)),
        (dt.datetime(2026, 12, 13, 4, 10), 0, dt.datetime(2026, 12, 13, 4, 5)),
    ],
)
def test_blackout_overlap(start, duration, expected) -> None:
    assert guard.blackout_overlap(start, duration) == expected


def test_allow_upgrade_window(host: FakeHost) -> None:
    host.base = dt.datetime(2026, 12, 13, 4, 10)
    assert host.run(allow_upgrade_window=True)["ok"]


# --- steps 4 and 5: failures after bootout must restore ---------------------


def test_server_that_does_not_exit(host: FakeHost) -> None:
    host.bootout_unloads = False
    report = host.run()
    assert "did not exit" in text(report)
    assert report["server_restored"] is True and host.events == ["bootout"]


def on_bootout(change):
    def apply(host: FakeHost) -> None:
        def hook(h: FakeHost, argv: list[str]) -> None:
            if argv[:2] == ["launchctl", "bootout"]:
                change(h)

        host.on_run = hook

    return apply


def memory_grows_after_calibration(host: FakeHost) -> None:
    reads = []

    def read():
        reads.append(1)
        return {**host.telemetry, "gpu_in_use_gb": 1.0 if len(reads) <= 3 else 2.0}

    host.read_telemetry = read


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (set_attr("listeners", "python 1 u TCP 127.0.0.1:18130 (LISTEN)\n"), "listens on ports"),
        (set_attr("lsof_rc", 127), "cannot check ports"),
        (on_bootout(lambda h: h.extra_procs.append((55, f"{VENV_PY} worker.py"))), "not clear after handover"),
        (set_attr("telemetry", {"gpu_device_pct": 60, "gpu_in_use_gb": 1.0}), "did not stay at or below"),
        (set_attr("telemetry", {"gpu_device_pct": 1}), "did not stay at or below"),
        (memory_grows_after_calibration, "above idle"),
        (set_attr("telemetry", {"gpu_device_pct": 1, "gpu_in_use_gb": 1, "thermal_state": "fair"}), "not nominal"),
        (set_attr("power", "Battery Power"), "not on AC power"),
        (set_attr("pressure", "2"), "memory pressure is warn"),
        (set_attr("telemetry_error", True), "telemetry failed"),
        (set_attr("popen_error", FileNotFoundError("no such command")), "operating system error"),
    ],
)
def test_failure_after_bootout_restores_server(host: FakeHost, mutate, expected: str) -> None:
    mutate(host)
    report = host.run()
    assert report["exit_code"] == guard.EXIT_ABORT
    if expected == "not clear after handover":
        assert "inkling-mlx venv process: pid 55" in text(report)
    else:
        assert expected in text(report), text(report)
    assert "popen" not in host.events
    assert report["server_restored"] is True and host.events == ["bootout", "bootstrap"]


def test_gate_reports_busy_gpu(host: FakeHost) -> None:
    host.telemetry = {"gpu_device_pct": 40, "gpu_in_use_gb": 1.0, "thermal_state": "nominal"}
    assert "GPU utilization is 40%" in "\n".join(guard.gate_violations(host.deps(), 1.0))


# --- step 6: the watcher ----------------------------------------------------


def after(seconds: float, change):
    """Apply ``change`` once the child has run for ``seconds``."""

    def apply(host: FakeHost) -> None:
        def hook(h: FakeHost) -> None:
            if h.child and h.t - (h.child.ends_at - h.child_duration) >= seconds:
                change(h)

        host.on_child_wait = hook

    return apply


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (set_attr("power", "Battery Power"), "AC power was lost"),
        (set_attr("head", "f" * 40), "HEAD is ffffffffffff"),
        (set_attr("telemetry", {"thermal_state": "serious"}), "thermal state reached serious"),
        (lambda h: h.extra_procs.append((60, "python experiments/11-x/a.py")), "non-Qwen experiment"),
        (lambda h: h.extra_procs.append((61, SERVER_CMD)), "inkling-mlx venv process: pid 61"),
    ],
)
def test_watcher_cancels_only_the_child(host: FakeHost, change, expected: str) -> None:
    host.child_duration = 100.0
    after(10.0, change)(host)
    report = host.run()
    assert report["cancelled"] and report["exit_code"] == guard.EXIT_CANCELLED
    assert expected in text(report), text(report)
    assert host.events == ["bootout", "popen", "kill:SIGTERM", "bootstrap"]
    assert report["server_restored"] is True


def test_watcher_escalates_to_sigkill(host: FakeHost) -> None:
    host.child_duration, host.child_ignores_term = 100.0, True
    after(5.0, set_attr("power", "Battery Power"))(host)
    report = host.run(kill_grace_s=0.0)
    # wait(grace) times out before SIGKILL ends the child.
    assert host.events[2:4] == ["kill:SIGTERM", "kill:SIGKILL"]
    assert report["child_returncode"] == -signal.SIGKILL


def test_duration_limit_cancels(host: FakeHost) -> None:
    host.child_duration = 100.0
    report = host.run(block_max_duration_s=8.0)
    assert "ran longer than the planned 8 s" in text(report) and report["cancelled"]


def test_fair_thermal_state_does_not_cancel(host: FakeHost) -> None:
    after(0.0, set_attr("telemetry", {"thermal_state": "fair"}))(host)
    assert host.run()["ok"]


def test_short_child_is_still_checked(host: FakeHost) -> None:
    host.child_duration = 1.0
    after(0.0, set_attr("power", "Battery Power"))(host)
    report = host.run()
    assert not report["ok"] and not report["cancelled"]
    assert report["exit_code"] == guard.EXIT_CANCELLED and "AC power" in text(report)


@pytest.mark.parametrize(("duration", "cancelled"), [(100.0, True), (1.0, False)])
def test_unverifiable_host_invalidates(host: FakeHost, duration: float, cancelled: bool) -> None:
    host.child_duration = duration
    after(0.0, set_attr("telemetry_error", True))(host)
    report = host.run()
    assert report["cancelled"] is cancelled and report["exit_code"] == guard.EXIT_CANCELLED
    assert "watcher cannot verify" in text(report)


def test_one_watcher_error_is_tolerated(host: FakeHost) -> None:
    host.child_duration = 30.0
    seen = []

    def hook(h: FakeHost) -> None:
        h.telemetry_error = not seen
        seen.append(1)

    host.on_child_wait = hook
    assert host.run()["ok"]
    assert any("watcher check failed (1/3)" in line for line in host.logs)


@pytest.mark.parametrize(("code", "expected"), [(7, 7), (-signal.SIGSEGV, 128 + signal.SIGSEGV)])
def test_child_status_passes_through(host: FakeHost, code: int, expected: int) -> None:
    host.child_code = code
    report = host.run()
    assert not report["ok"] and report["exit_code"] == expected and report["server_restored"]


def raise_signal(host: FakeHost) -> None:
    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)


def test_signal_stops_child_and_restores(host: FakeHost) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    host.child_duration = 100.0
    after(5.0, raise_signal)(host)
    seen = []

    def hook(_h, argv: list[str]) -> None:
        if argv[:2] == ["launchctl", "bootstrap"]:
            seen.append(signal.getsignal(signal.SIGINT))

    host.on_run = hook
    report = host.run()
    assert report["exit_code"] == 128 + signal.SIGTERM
    assert host.events == ["bootout", "popen", "kill:SIGTERM", "bootstrap"]
    assert report["server_restored"] is True
    assert seen == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGTERM) == previous


def test_second_signal_is_dropped() -> None:
    prev = signal.signal(signal.SIGHUP, signal.SIG_DFL)
    try:
        with guard._interrupt_on_signals():
            handler = signal.getsignal(signal.SIGHUP)
            with pytest.raises(guard.GuardInterrupted):
                handler(signal.SIGHUP, None)
            assert handler(signal.SIGHUP, None) is None
    finally:
        signal.signal(signal.SIGHUP, prev)


# --- step 7 -----------------------------------------------------------------


def test_bootstrap_is_retried_through_error_5(host: FakeHost) -> None:
    host.bootstrap_errors = 3
    report = host.run()
    assert report["ok"] and host.events.count("bootstrap") == 4


def test_loaded_service_without_pid_is_kickstarted(host: FakeHost) -> None:
    host.pid_after_bootstrap = None
    report = host.run()
    assert report["server_restored"] is True and "kickstart" in host.events


def test_restore_failure_is_loud(host: FakeHost) -> None:
    host.healthy = False
    report = host.run(restore_timeout_s=90.0)
    assert report["exit_code"] == guard.EXIT_RESTORE_FAILED and report["server_restored"] is False
    assert not report["ok"]
    assert any("RESTORE FAILED. Run: launchctl bootstrap gui/501" in line for line in host.logs)


def test_restore_failure_outranks_interrupt(host: FakeHost) -> None:
    host.healthy, host.child_duration = False, 100.0
    after(5.0, raise_signal)(host)
    report = host.run(restore_timeout_s=10.0)
    assert report["exit_code"] == guard.EXIT_RESTORE_FAILED


def test_restore_waits_out_a_slow_bootout(host: FakeHost) -> None:
    """The old server answers health for a while after bootout, then exits."""
    host.bootout_unloads = False
    unloaded = []

    def hook(h: FakeHost, argv: list[str]) -> None:
        if not unloaded and h.t >= 46.0 and h.events == ["bootout"]:
            unloaded.append(h.t)
            h.loaded = False

    host.on_run = hook
    report = host.run(exit_timeout_s=2.0)
    assert "did not exit" in text(report)
    assert host.events == ["bootout", "bootstrap"]
    assert report["server_restored"] is True and host.loaded


def test_restore_survives_a_failing_step(host: FakeHost) -> None:
    real = host.http_json
    calls = []

    def flaky(url: str):
        calls.append(url)
        if len(calls) == 1:
            raise RuntimeError("half-open socket")
        return real(url)

    host.http_json = flaky
    assert host.run()["server_restored"] is True
    assert any("restore step failed" in line for line in host.logs)


def test_signal_just_before_restore_still_restores(host: FakeHost, monkeypatch: pytest.MonkeyPatch) -> None:
    real = guard._signals_ignored
    calls = []

    def first_call_is_interrupted():
        calls.append(1)
        if len(calls) == 1:
            raise guard.GuardInterrupted(signal.SIGINT)
        return real()

    monkeypatch.setattr(guard, "_signals_ignored", first_call_is_interrupted)
    report = host.run()
    assert report["server_restored"] is True
    assert report["exit_code"] == 128 + signal.SIGINT
    assert host.events == ["bootout", "popen", "bootstrap"]


def test_inherited_ignored_signal_stays_ignored() -> None:
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with guard._interrupt_on_signals():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) != signal.SIG_IGN
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_unopenable_lock_is_reported(host: FakeHost) -> None:
    (host.tmp_path / "gpu.lock").mkdir()
    for report in (host.run(), host.check()):
        assert not report["ok"] and "operating system error" in text(report)
    assert host.events == []


# --- lock -------------------------------------------------------------------


def hold_lock(host: FakeHost) -> int:
    fd = os.open(host.tmp_path / "gpu.lock", os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def test_held_lock_blocks_everything(host: FakeHost) -> None:
    fd = hold_lock(host)
    try:
        report = host.run()
        assert "another guarded run holds" in text(report) and host.calls == []
        check = host.check()
        assert not check["ok"] and "another guarded run holds" in text(check)
    finally:
        os.close(fd)


def test_lock_wait_succeeds_when_released(host: FakeHost) -> None:
    fd = hold_lock(host)
    deps = host.deps()
    deps.sleep = lambda seconds: (os.close(fd), host.sleep(seconds))
    with guard.gpu_lock(deps, 30.0):
        assert host.t > 0


# --- check mode -------------------------------------------------------------


def test_check_is_read_only(host: FakeHost) -> None:
    report = host.check()
    assert report["ok"] and report["exit_code"] == 0, report
    assert report["polls"] == [[], [], []] and host.t == 40.0
    assert report["service"]["pid"] == 31854
    assert report["telemetry"]["thermal_state"] == "nominal"
    assert service_actions(host) == [] and host.events == []


def test_check_reports_every_problem_without_changes(host: FakeHost) -> None:
    host.head, host.power = "0" * 40, "Battery Power"
    host.telemetry = {"thermal_state": "fair"}
    report = host.check(auto_handover=False)
    body = text(report)
    for expected in ("HEAD is", "inkling-mlx venv process", "handover is manual", "not on AC", "not nominal"):
        assert expected in body
    assert len(report["violations"]) == len(set(report["violations"]))
    assert report["exit_code"] == 1 and service_actions(host) == []


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [(set_attr("telemetry_error", True), "telemetry failed"), (set_attr("ps_rc", 1), "process table")],
)
def test_check_fails_closed(host: FakeHost, mutate, expected: str) -> None:
    mutate(host)
    report = host.check()
    assert not report["ok"] and expected in text(report)


# --- CLI and default dependencies -------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--check", "--json"], (["--check", "--json"], [])),
        (["python", "x.py", "--", "-y"], ([], ["python", "x.py", "--", "-y"])),
        (["--manual-handover", "--", "cmd", "--json"], (["--manual-handover"], ["cmd", "--json"])),
        (["--poll-count", "2", "cmd"], (["--poll-count", "2"], ["cmd"])),
        (["--poll-interval=0", "cmd", "-v"], (["--poll-interval=0"], ["cmd", "-v"])),
    ],
)
def test_split_command(argv, expected) -> None:
    assert guard.split_command(argv) == expected


def test_main_check_and_run(host: FakeHost, capsys: pytest.CaptureFixture[str]) -> None:
    assert guard.main(["--check", "--json", "--poll-count", "1"], deps=host.deps()) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    host.head = "0" * 40
    assert guard.main(["--check", "--poll-count", "1"], deps=host.deps()) == 1
    out = capsys.readouterr().out
    assert "guard check: NOT OK" in out and "HEAD is" in out

    host.head = guard.EXPECTED_MLX_DSPARK_HEAD
    assert guard.main(["--poll-count", "1", "--", "python", "child.py"], deps=host.deps()) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "guard run: OK" in captured.err


def test_main_builds_default_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def fake_check(cfg, deps) -> dict:
        seen.update(cfg=cfg, deps=deps)
        return {"mode": "check", "ok": True, "violations": [], "exit_code": 0}

    sentinel = object()
    monkeypatch.setattr(guard, "GuardDeps", lambda: sentinel)
    monkeypatch.setattr(guard, "check_only", fake_check)
    monkeypatch.setattr(guard.sys, "argv", ["guard", "--check"])
    assert guard.main() == 0
    assert seen["deps"] is sentinel
    assert seen["cfg"].poll_count == 3 and seen["cfg"].poll_interval_s == 20.0


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "give --check or a command"),
        (["--check", "--", "cmd"], "does not take a command"),
        (["--check", "--poll-count", "0"], "must be positive"),
    ],
)
def test_main_usage_errors(argv, message, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        guard.main(argv, deps=None)
    assert message in capsys.readouterr().err


def test_fetch_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(body: bytes):
        return lambda *_a, **_k: io.BytesIO(body)

    monkeypatch.setattr(guard._OPENER, "open", respond(b'{"status": "ok"}'))
    assert guard.fetch_json("http://x") == {"status": "ok"}
    monkeypatch.setattr(guard._OPENER, "open", respond(b"[1]"))
    assert guard.fetch_json("http://x") is None
    monkeypatch.setattr(guard._OPENER, "open", respond(b"nope"))
    assert guard.fetch_json("http://x") is None

    def refused(*_a, **_k):
        raise ConnectionRefusedError

    monkeypatch.setattr(guard._OPENER, "open", refused)
    assert guard.fetch_json("http://x") is None

    def garbled(*_a, **_k):
        raise http.client.BadStatusLine("junk")

    monkeypatch.setattr(guard._OPENER, "open", garbled)
    assert guard.fetch_json("http://x") is None


def test_list_tmux_sockets_and_log(tmp_path, monkeypatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("TMUX_TMPDIR", str(tmp_path))
    assert guard.list_tmux_sockets(501) == []
    (tmp_path / "tmux-501").mkdir()
    for name in ("tps-exp14", "a"):
        (tmp_path / "tmux-501" / name).touch()
    assert guard.list_tmux_sockets(501) == ["a", "tps-exp14"]
    guard._log("hello")
    assert "[gpu_guard] hello" in capsys.readouterr().err


def test_skip_idle_gpu_check_allows_desktop_gpu_but_keeps_env_and_handover(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    host.telemetry = {"gpu_device_pct": 27, "gpu_in_use_gb": 2.9, "thermal_state": "nominal"}

    cfg = guard.GuardConfig(poll_count=1, poll_interval_s=0.0, check_idle_gpu=False)
    report = guard.run_guarded(["python", "parity.py"], cfg, host.deps())
    assert report["ok"] is True
    assert report["idle_gpu_gb"] is None
    assert report["server_unloaded"] is True
    assert report["server_restored"] is True
    assert host.events == ["bootout", "popen", "bootstrap"]

    host_hot = FakeHost(tmp_path)
    host_hot.telemetry = {"gpu_device_pct": 2, "gpu_in_use_gb": 1.0, "thermal_state": "serious"}
    hot_report = guard.run_guarded(["python", "parity.py"], cfg, host_hot.deps())
    assert hot_report["ok"] is False
    assert "thermal state is serious, not nominal" in hot_report["violations"]
    assert hot_report["server_restored"] is True


def test_main_skip_idle_gpu_cli_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    host = FakeHost(tmp_path)
    host.telemetry = {"gpu_device_pct": 31, "gpu_in_use_gb": 3.4, "thermal_state": "nominal"}
    rc = guard.main(
        ["--skip-idle-gpu-check", "--poll-count", "1", "--", "python", "parity.py"],
        deps=host.deps(),
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "guard run: OK" in captured.err
    assert host.loaded is True
