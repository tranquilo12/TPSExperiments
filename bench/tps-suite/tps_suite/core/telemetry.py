"""Read ``hw_telemetry`` JSON lines and summarize a measured window.

Coverage is the fraction of the window that sample spans overlap. Each record
covers ``dt_s`` seconds before ``t_mono``. The binary and Python use the same
uptime clock, so the two time scales compare directly.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tps_suite.core.power import CommandRunner, run_command
from tps_suite.core.results import REPO_ROOT

TELEMETRY_BINARY = REPO_ROOT / "bench" / "serving-bench" / "hw_telemetry"
DEFAULT_INTERVAL_MS = 500
MIN_SAMPLE_COVERAGE = 0.95
# A span longer than this many intervals is a stall, and the excess is a gap.
MAX_SPAN_FACTOR = 1.5
THERMAL_ORDER = ("nominal", "fair", "serious", "critical", "unknown")
PRESSURE_ORDER = ("normal", "warn", "critical", "unknown")
# Sustained load on this Mac reports "fair" normally, so it does not invalidate.
INVALID_THERMAL_STATES = ("serious", "critical", "unknown")
_ENERGY_FIELDS = ("gpu", "cpu", "dram")


class TelemetryError(RuntimeError):
    """The telemetry binary gave no usable record."""


def uptime() -> float:
    """Seconds on the same clock as the ``t_mono`` field."""
    return time.clock_gettime(time.CLOCK_UPTIME_RAW)


def parse_record(line: str) -> dict[str, Any] | None:
    """Return one telemetry record, or ``None`` for a line that is not one."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) and "t_mono" in record else None


def read_oneshot_telemetry(
    *,
    binary: Path | str = TELEMETRY_BINARY,
    runner: CommandRunner = run_command,
    interval_ms: int = DEFAULT_INTERVAL_MS,
) -> dict[str, Any]:
    """Run the binary once and return its single record."""
    res = runner([str(binary), str(interval_ms), "--oneshot"])
    if res.returncode == 0:
        for line in reversed(res.stdout.splitlines()):
            record = parse_record(line)
            if record is not None:
                return record
    raise TelemetryError(f"no telemetry record (exit {res.returncode}): {res.stderr.strip()}")


def _union_length(intervals: Sequence[tuple[float, float]]) -> float:
    """Total length of the union of intervals."""
    total, end = 0.0, float("-inf")
    for low, high in sorted(intervals):
        if high > end:
            total += high - max(low, end)
            end = high
    return total


def _worst(states: Sequence[str], order: Sequence[str]) -> str:
    if not states:
        return "unknown"
    return max(states, key=lambda s: order.index(s) if s in order else len(order))


def summarize_samples(
    records: Sequence[Mapping[str, Any]],
    t_start: float,
    t_end: float,
    *,
    interval_s: float = DEFAULT_INTERVAL_MS / 1000.0,
    min_coverage: float = MIN_SAMPLE_COVERAGE,
) -> dict[str, Any]:
    """Recompute energy, power, frequency and state over ``[t_start, t_end]``."""
    duration = t_end - t_start
    if duration <= 0:
        raise ValueError("t_end must be after t_start")
    spans: list[tuple[float, float]] = []
    used: list[Mapping[str, Any]] = []
    energy = dict.fromkeys(_ENERGY_FIELDS, 0.0)
    energy_time = dict.fromkeys(_ENERGY_FIELDS, 0.0)
    for rec in records:
        dt = float(rec.get("dt_s", interval_s))
        span = min(dt, MAX_SPAN_FACTOR * interval_s)
        low, high = max(rec["t_mono"] - span, t_start), min(rec["t_mono"], t_end)
        if high <= low:
            continue
        spans.append((low, high))
        used.append(rec)
        for name in _ENERGY_FIELDS:
            joules = rec.get(f"{name}_joules")
            if joules is not None and dt > 0:
                energy[name] += joules * (high - low) / dt
                energy_time[name] += high - low

    coverage = min(1.0, _union_length(spans) / duration)
    thermal = [str(r.get("thermal_state", "unknown")) for r in used]
    pressure = [str(r.get("memory_pressure", "unknown")) for r in used]
    mhz = [r["gpu_freq_mhz"] for r in used if r.get("gpu_freq_mhz", 0) > 0]
    device = [r["gpu_device_pct"] for r in used if "gpu_device_pct" in r]
    swapouts = [r["swapouts"] for r in used if "swapouts" in r]

    reasons: list[str] = []
    if coverage < min_coverage:
        reasons.append(f"sample coverage {coverage:.3f} is below {min_coverage:.2f}")
    thermal_worst = _worst(thermal, THERMAL_ORDER)
    pressure_worst = _worst(pressure, PRESSURE_ORDER)
    if used and thermal_worst in INVALID_THERMAL_STATES:
        reasons.append(f"thermal state reached {thermal_worst}")
    if used and pressure_worst != "normal":
        reasons.append(f"memory pressure reached {pressure_worst}")

    summary: dict[str, Any] = {
        "valid": bool(used) and not reasons,
        "invalid_reasons": reasons,
        "duration_s": duration,
        "sample_count": len(used),
        "expected_samples": duration / interval_s,
        "sample_coverage": coverage,
        "gpu_freq_mhz_min": min(mhz) if mhz else None,
        "gpu_freq_mhz_max": max(mhz) if mhz else None,
        "gpu_freq_mhz_mean": sum(mhz) / len(mhz) if mhz else None,
        "gpu_device_pct_mean": sum(device) / len(device) if device else None,
        "gpu_device_pct_max": max(device) if device else None,
        "gpu_in_use_gb_max": max((r.get("gpu_in_use_gb", 0.0) for r in used), default=None),
        "swap_used_mb_max": max((r.get("swap_used_mb", 0.0) for r in used), default=None),
        "swapouts_delta": swapouts[-1] - swapouts[0] if swapouts else None,
        "thermal_states": sorted(set(thermal)),
        "thermal_worst": thermal_worst,
        "memory_pressure_worst": pressure_worst,
    }
    for name in _ENERGY_FIELDS:
        measured = energy_time[name] > 0
        summary[f"{name}_energy_j"] = energy[name] if measured else None
        summary[f"{name}_watts_mean"] = energy[name] / energy_time[name] if measured else None
    return summary


class TelemetrySampler:
    """Stream telemetry while the ``with`` body runs, then summarize that window.

    Entry waits for the first record so that startup time is not a gap. Exit
    waits for one record past the end so that the tail is not a gap.
    """

    def __init__(
        self,
        *,
        binary: Path | str = TELEMETRY_BINARY,
        interval_ms: int = DEFAULT_INTERVAL_MS,
        min_coverage: float = MIN_SAMPLE_COVERAGE,
        popen: Callable[..., Any] = subprocess.Popen,
        clock: Callable[[], float] = uptime,
        startup_timeout_s: float = 5.0,
    ) -> None:
        self.argv = [str(binary), str(interval_ms)]
        self.interval_s = interval_ms / 1000.0
        self.min_coverage = min_coverage
        self.startup_timeout_s = startup_timeout_s
        self.records: list[dict[str, Any]] = []
        self._popen = popen
        self._clock = clock
        self._proc: Any = None
        self._reader: threading.Thread | None = None
        self._arrived = threading.Condition()
        self._done = False
        self._t_start: float | None = None
        self._t_end: float | None = None

    def _read(self) -> None:
        try:
            for line in self._proc.stdout:
                record = parse_record(line)
                if record is not None:
                    with self._arrived:
                        self.records.append(record)
                        self._arrived.notify_all()
        finally:
            with self._arrived:
                self._done = True
                self._arrived.notify_all()

    def _wait(self, predicate: Callable[[], bool], timeout_s: float) -> None:
        with self._arrived:
            self._arrived.wait_for(lambda: predicate() or self._done, timeout_s)

    def __enter__(self) -> "TelemetrySampler":
        self.records, self._done, self._t_start, self._t_end = [], False, None, None
        try:
            self._proc = self._popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as exc:
            raise TelemetryError(f"cannot start telemetry: {exc}") from exc
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self._wait(lambda: bool(self.records), self.startup_timeout_s)
        if not self.records:
            self._stop()
            raise TelemetryError("telemetry stream gave no record at startup")
        self._t_start = self._clock()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._t_end = self._clock()
        try:
            if exc_type is None:
                end = self._t_end
                self._wait(lambda: self.records[-1]["t_mono"] >= end, 3 * self.interval_s)
        finally:
            self._stop()

    def _stop(self) -> None:
        self._proc.terminate()
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        if self._reader is not None:
            self._reader.join(timeout=2.0)

    def summary(self) -> dict[str, Any]:
        """Summarize the finished window."""
        if self._t_start is None or self._t_end is None:
            raise TelemetryError("summary() is available only after the with block")
        with self._arrived:
            records = list(self.records)
        return summarize_samples(
            records,
            self._t_start,
            self._t_end,
            interval_s=self.interval_s,
            min_coverage=self.min_coverage,
        )
