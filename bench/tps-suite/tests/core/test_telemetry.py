"""Tests for telemetry parsing, window summaries and the sampler."""

from __future__ import annotations

import json
import queue
import subprocess

import pytest

from tps_suite.core import telemetry
from tps_suite.core.power import CommandResult


def rec(t: float, *, dt: float | None = 0.5, **extra) -> dict:
    """One telemetry record that ends at ``t``."""
    base = {
        "t_mono": t,
        "gpu_device_pct": 90,
        "gpu_in_use_gb": 40.0,
        "gpu_freq_mhz": 1300.0,
        "gpu_joules": 20.0,
        "cpu_joules": 2.0,
        "dram_joules": 5.0,
        "thermal_state": "nominal",
        "memory_pressure": "normal",
        "swapouts": 100,
        "swap_used_mb": 10.0,
    }
    if dt is not None:
        base["dt_s"] = dt
    base.update(extra)
    return base


def stream(start: float, count: int, **extra) -> list[dict]:
    """Contiguous 2 Hz records that cover ``[start, start + count / 2]``."""
    return [rec(start + 0.5 * (i + 1), **extra) for i in range(count)]


def test_healthy_window_is_fully_covered() -> None:
    out = telemetry.summarize_samples(stream(100.0, 9), 100.2, 104.2)
    assert out["valid"] and out["invalid_reasons"] == []
    assert out["sample_coverage"] == pytest.approx(1.0)
    assert out["gpu_watts_mean"] == pytest.approx(40.0)
    assert out["gpu_energy_j"] == pytest.approx(160.0)
    assert out["cpu_watts_mean"] == pytest.approx(4.0)
    assert (out["gpu_freq_mhz_min"], out["gpu_freq_mhz_max"]) == (1300.0, 1300.0)
    assert out["thermal_worst"] == "nominal" and out["swapouts_delta"] == 0


def test_coverage_gate_boundary() -> None:
    records = stream(0.0, 19)  # covers [0, 9.5] of a 10 s window
    assert telemetry.summarize_samples(records, 0.0, 10.0)["sample_coverage"] == pytest.approx(0.95)
    assert telemetry.summarize_samples(records, 0.0, 10.0)["valid"]
    short = telemetry.summarize_samples(records[:-1], 0.0, 10.0)
    assert not short["valid"] and "below 0.95" in short["invalid_reasons"][0]


def test_stall_is_a_gap_even_with_a_long_dt() -> None:
    records = [rec(0.5), rec(1.0), rec(9.0, dt=8.0), rec(9.5), rec(10.0)]
    out = telemetry.summarize_samples(records, 0.0, 10.0)
    assert out["sample_coverage"] == pytest.approx(0.275)
    assert not out["valid"]


def test_overlapping_spans_are_not_counted_twice() -> None:
    records = [rec(0.5), rec(0.5), rec(1.0, dt=0.75)]
    assert telemetry.summarize_samples(records, 0.0, 2.0)["sample_coverage"] == pytest.approx(0.5)


def test_optional_ioreport_fields() -> None:
    records = [
        {"t_mono": 0.5, "thermal_state": "nominal", "memory_pressure": "normal"},
        {"t_mono": 1.0, "thermal_state": "fair", "memory_pressure": "normal", "gpu_freq_mhz": 0},
    ]
    out = telemetry.summarize_samples(records, 0.0, 1.0)
    assert out["valid"] and out["thermal_worst"] == "fair"
    assert out["gpu_energy_j"] is None and out["gpu_watts_mean"] is None
    assert out["gpu_freq_mhz_min"] is None and out["gpu_device_pct_max"] is None
    assert out["swapouts_delta"] is None


@pytest.mark.parametrize(
    ("extra", "text"),
    [
        ({"thermal_state": "serious"}, "thermal state reached serious"),
        ({"thermal_state": "odd"}, None),
        ({"memory_pressure": "warn"}, "memory pressure reached warn"),
    ],
)
def test_state_invalidates_window(extra: dict, text: str | None) -> None:
    out = telemetry.summarize_samples(stream(0.0, 4, **extra), 0.0, 2.0)
    if text is None:
        assert out["thermal_worst"] == "odd"
    else:
        assert not out["valid"] and text in out["invalid_reasons"]


def test_empty_and_bad_windows() -> None:
    out = telemetry.summarize_samples([], 0.0, 1.0)
    assert not out["valid"] and out["sample_count"] == 0 and out["thermal_worst"] == "unknown"
    assert out["gpu_in_use_gb_max"] is None
    with pytest.raises(ValueError, match="after"):
        telemetry.summarize_samples([], 1.0, 1.0)


def test_parse_record() -> None:
    assert telemetry.parse_record('{"t_mono": 1}') == {"t_mono": 1}
    assert telemetry.parse_record("not json") is None
    assert telemetry.parse_record("[1]") is None
    assert telemetry.parse_record('{"a": 1}') is None


def test_oneshot_success_and_failure() -> None:
    seen: list[list[str]] = []

    def runner(argv, **_k):
        seen.append(list(argv))
        return CommandResult(0, json.dumps(rec(1.0)) + "\nnoise\n")

    assert telemetry.read_oneshot_telemetry(binary="/x/hw", runner=runner)["t_mono"] == 1.0
    assert seen == [["/x/hw", "500", "--oneshot"]]
    for bad in (CommandResult(1, "", "boom"), CommandResult(0, "noise")):
        with pytest.raises(telemetry.TelemetryError):
            telemetry.read_oneshot_telemetry(runner=lambda *_a, _r=bad, **_k: _r)


class FakeStream:
    """Line iterator that the test feeds by hand."""

    def __init__(self) -> None:
        self.lines: queue.Queue[str | None] = queue.Queue()

    def __iter__(self):
        while (line := self.lines.get()) is not None:
            yield line


class FakeProc:
    def __init__(self, *, stubborn: bool = False) -> None:
        self.stdout = FakeStream()
        self.stubborn = stubborn
        self.killed = False
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True
        if not self.stubborn:
            self.stdout.lines.put(None)

    def kill(self) -> None:
        self.killed = True
        self.stdout.lines.put(None)

    def wait(self, timeout: float | None = None) -> int:
        if self.stubborn and not self.killed:
            raise subprocess.TimeoutExpired("hw", timeout or 0)
        return 0


def feed(proc: FakeProc, records: list[dict]) -> None:
    for record in records:
        proc.stdout.lines.put(json.dumps(record) + "\n")


def test_sampler_summarizes_its_window() -> None:
    proc = FakeProc()
    feed(proc, [rec(100.0)])
    times = iter([100.0, 102.0])
    sampler = telemetry.TelemetrySampler(popen=lambda *_a, **_k: proc, clock=lambda: next(times))
    with sampler:
        with pytest.raises(telemetry.TelemetryError, match="after the with block"):
            sampler.summary()
        feed(proc, stream(100.0, 5))
    out = sampler.summary()
    assert proc.terminated and out["valid"]
    assert out["sample_coverage"] == pytest.approx(1.0)


def test_sampler_keeps_body_exception_and_kills_stubborn_process() -> None:
    proc = FakeProc(stubborn=True)
    feed(proc, [rec(0.0)])
    times = iter([0.0, 1.0])
    with pytest.raises(KeyError):
        with telemetry.TelemetrySampler(popen=lambda *_a, **_k: proc, clock=lambda: next(times)):
            raise KeyError("body")
    assert proc.killed


def test_sampler_fails_when_stream_is_empty() -> None:
    proc = FakeProc()
    proc.stdout.lines.put(None)
    sampler = telemetry.TelemetrySampler(popen=lambda *_a, **_k: proc)
    with pytest.raises(telemetry.TelemetryError, match="no record at startup"):
        sampler.__enter__()
    assert proc.terminated


def test_sampler_reports_a_missing_binary() -> None:
    def missing(*_a, **_k):
        raise FileNotFoundError("hw_telemetry")

    with pytest.raises(telemetry.TelemetryError, match="cannot start telemetry"):
        telemetry.TelemetrySampler(popen=missing).__enter__()


def test_uptime_advances() -> None:
    first = telemetry.uptime()
    assert telemetry.uptime() >= first
