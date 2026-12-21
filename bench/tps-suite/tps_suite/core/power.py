"""AC power, memory pressure and swap checks with injectable command runners.

This module also owns the one command runner that the other core modules share.
A failed or unreadable command always gives a failed check.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

PRESSURE_LEVELS = {1: "normal", 2: "warn", 4: "critical"}
DEFAULT_MAX_SWAPOUT_PAGES = 1024  # 16 MiB with 16 KiB pages


@dataclass(frozen=True)
class CommandResult:
    """Exit status and captured text of one command."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[..., CommandResult]


def run_command(argv: Sequence[str], *, timeout_s: float = 30.0) -> CommandResult:
    """Run a command in the C locale; report launch failures as exit codes."""
    try:
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,
            env={**os.environ, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(124, "", str(exc))
    except OSError as exc:
        return CommandResult(127, "", str(exc))
    return CommandResult(proc.returncode, proc.stdout, proc.stderr)


def check_ac_power(*, runner: CommandRunner = run_command) -> dict[str, Any]:
    """Report the power source from ``pmset -g batt``."""
    res = runner(["pmset", "-g", "batt"])
    source_match = re.search(r"Now drawing from '([^']+)'", res.stdout)
    pct_match = re.search(r"(\d+)%", res.stdout)
    source = source_match.group(1) if res.returncode == 0 and source_match else "unknown"
    return {
        "ok": source == "AC Power",
        "source": source,
        "battery_pct": int(pct_match.group(1)) if pct_match else None,
    }


def _int_field(text: str, label: str) -> int | None:
    match = re.search(rf"^{re.escape(label)}:\s*(\d+)", text, re.MULTILINE)
    return int(match.group(1)) if match else None


def read_memory_state(*, runner: CommandRunner = run_command) -> dict[str, Any]:
    """Read the pressure level, free percentage and swap counters."""
    level_res = runner(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
    stats_res = runner(["memory_pressure"])
    swap_res = runner(["sysctl", "-n", "vm.swapusage"])
    level = "unknown"
    if level_res.returncode == 0 and level_res.stdout.strip().isdigit():
        level = PRESSURE_LEVELS.get(int(level_res.stdout.strip()), "unknown")
    stats = stats_res.stdout if stats_res.returncode == 0 else ""
    used = re.search(r"used = ([\d.]+)M", swap_res.stdout) if swap_res.returncode == 0 else None
    return {
        "level": level,
        "free_percent": _int_field(stats, "System-wide memory free percentage"),
        "swapins": _int_field(stats, "Swapins"),
        "swapouts": _int_field(stats, "Swapouts"),
        "swap_used_mb": float(used.group(1)) if used else None,
    }


def swap_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Difference of the swap counters; ``None`` where a value is missing."""

    def diff(key: str) -> Any:
        if before.get(key) is None or after.get(key) is None:
            return None
        return after[key] - before[key]

    return {f"{key}_delta": diff(key) for key in ("swapins", "swapouts", "swap_used_mb")}


def check_memory_pressure(
    *,
    runner: CommandRunner = run_command,
    baseline: Mapping[str, Any] | None = None,
    max_swapout_pages: int = DEFAULT_MAX_SWAPOUT_PAGES,
) -> dict[str, Any]:
    """Require normal pressure and, against a baseline, little new swap-out."""
    state = read_memory_state(runner=runner)
    failures: list[str] = []
    if state["level"] != "normal":
        failures.append(f"memory pressure is {state['level']}")
    delta = None
    if baseline is not None:
        delta = swap_delta(baseline, state)
        if delta["swapouts_delta"] is None:
            failures.append("swap-out counter is unreadable")
        elif delta["swapouts_delta"] > max_swapout_pages:
            failures.append(f"swap-outs grew by {delta['swapouts_delta']} pages (limit {max_swapout_pages})")
    return {"ok": not failures, **state, "swap_delta": delta, "failures": failures}


def check_power_and_memory(
    *,
    runner: CommandRunner = run_command,
    baseline: Mapping[str, Any] | None = None,
    max_swapout_pages: int = DEFAULT_MAX_SWAPOUT_PAGES,
) -> dict[str, Any]:
    """Combine the AC power and memory checks into one verdict."""
    power = check_ac_power(runner=runner)
    memory = check_memory_pressure(runner=runner, baseline=baseline, max_swapout_pages=max_swapout_pages)
    failures = list(memory["failures"])
    if not power["ok"]:
        failures.insert(0, f"not on AC power (source: {power['source']})")
    return {"ok": not failures, "power": power, "memory": memory, "failures": failures}
