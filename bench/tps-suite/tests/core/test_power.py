"""Tests for the power, memory and swap checks."""

from __future__ import annotations

import subprocess
import sys

import pytest

from tps_suite.core import power
from tps_suite.core.power import CommandResult

PMSET_AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining\n"
PMSET_BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t78%; discharging\n"
MEMORY = """The system has 137438953472 (8388608 pages with a page size of 16384).

Swap I/O:
Swapins: 615675
Swapouts: 2930512

System-wide memory free percentage: 70%
"""
SWAP = "total = 6144.00M  used = 5009.56M  free = 1134.44M  (encrypted)\n"


def make_runner(pmset: str = PMSET_AC, level: str = "1\n", memory: str = MEMORY, swap: str = SWAP, rc: int = 0):
    """Fake runner keyed on the command line."""

    def runner(argv, **_kwargs):
        line = " ".join(argv)
        table = {
            "pmset -g batt": pmset,
            "sysctl -n kern.memorystatus_vm_pressure_level": level,
            "memory_pressure": memory,
            "sysctl -n vm.swapusage": swap,
        }
        return CommandResult(rc, table[line])

    return runner


def test_ac_power_states() -> None:
    assert power.check_ac_power(runner=make_runner()) == {"ok": True, "source": "AC Power", "battery_pct": 100}
    batt = power.check_ac_power(runner=make_runner(pmset=PMSET_BATT))
    assert batt == {"ok": False, "source": "Battery Power", "battery_pct": 78}
    broken = power.check_ac_power(runner=make_runner(pmset="", rc=1))
    assert broken == {"ok": False, "source": "unknown", "battery_pct": None}


def test_read_memory_state_parses_real_formats() -> None:
    state = power.read_memory_state(runner=make_runner())
    assert state == {
        "level": "normal",
        "free_percent": 70,
        "swapins": 615675,
        "swapouts": 2930512,
        "swap_used_mb": 5009.56,
    }


@pytest.mark.parametrize(("level", "name"), [("2\n", "warn"), ("4\n", "critical"), ("7\n", "unknown"), ("x", "unknown")])
def test_memory_pressure_levels_fail(level: str, name: str) -> None:
    out = power.check_memory_pressure(runner=make_runner(level=level))
    assert out["level"] == name and not out["ok"]
    assert out["failures"] == [f"memory pressure is {name}"]


def test_unreadable_commands_fail_closed() -> None:
    out = power.check_memory_pressure(runner=make_runner(rc=1))
    assert not out["ok"] and out["swapouts"] is None and out["swap_used_mb"] is None


def test_swap_delta_gate() -> None:
    baseline = power.read_memory_state(runner=make_runner())
    ok = power.check_memory_pressure(runner=make_runner(), baseline=baseline)
    assert ok["ok"] and ok["swap_delta"]["swapouts_delta"] == 0

    grown = MEMORY.replace("Swapouts: 2930512", "Swapouts: 2940512")
    bad = power.check_memory_pressure(runner=make_runner(memory=grown), baseline=baseline)
    assert not bad["ok"] and "grew by 10000" in bad["failures"][0]

    missing = power.check_memory_pressure(runner=make_runner(memory=""), baseline=baseline)
    assert missing["failures"] == ["swap-out counter is unreadable"]


def test_combined_check() -> None:
    assert power.check_power_and_memory(runner=make_runner())["ok"]
    out = power.check_power_and_memory(runner=make_runner(pmset=PMSET_BATT, level="2"))
    assert not out["ok"]
    assert out["failures"] == ["not on AC power (source: Battery Power)", "memory pressure is warn"]


def test_run_command_success_and_failures() -> None:
    ok = power.run_command([sys.executable, "-c", "import os; print(os.environ['LC_ALL'])"])
    assert (ok.returncode, ok.stdout.strip()) == (0, "C")
    assert power.run_command(["/nonexistent/binary"]).returncode == 127
    slow = power.run_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout_s=0.1)
    assert slow.returncode == 124


def test_run_command_replaces_undecodable_output() -> None:
    res = power.run_command([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'a\\xffb')"])
    assert res.returncode == 0 and res.stdout == "a\ufffdb"


def test_run_command_uses_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a, **_k):
        raise subprocess.TimeoutExpired("x", 1)

    monkeypatch.setattr(subprocess, "run", boom)
    assert power.run_command(["x"]).returncode == 124
