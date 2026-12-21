"""Tests for the A/B/B/A scheduler and its gates."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from tps_suite.core import runner
from tps_suite.core.power import CommandResult
from tps_suite.core.telemetry import TelemetryError


class ScriptedArm:
    """Arm that returns scripted tps values and records each trial."""

    def __init__(self, log: list, values: list | float) -> None:
        self.log = log
        self.values = values

    def __call__(self, trial: runner.Trial) -> dict:
        self.log.append(trial)
        if trial.warmup:
            return {"tps": 1.0}
        value = self.values.pop(0) if isinstance(self.values, list) else self.values
        return {"tps": value}


class FakeSampler:
    def __init__(self, valid: bool) -> None:
        self.valid = valid

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def summary(self) -> dict:
        return {"valid": self.valid, "invalid_reasons": [] if self.valid else ["sample coverage 0.5"]}


def fake_provenance(**kwargs) -> dict:
    return {"experiment": kwargs["experiment"]}


def test_greedy_schedule_order_warmups_and_outputs(tmp_path: Path) -> None:
    log: list = []
    out = tmp_path / "run"
    summary = runner.run_greedy_abba(
        ScriptedArm(log, 100.0),
        ScriptedArm(log, 120.0),
        shapes=["s1", "s2"],
        out_dir=out,
        experiment="exp",
        sampler_factory=lambda: FakeSampler(True),
        provenance_fn=fake_provenance,
    )
    per_shape = [(t.arm, t.slot, t.warmup) for t in log if t.shape == "s1"]
    assert per_shape == [
        ("A", "W1", True),
        ("B", "W1", True),
        ("A", "A1", False),
        ("B", "B1", False),
        ("B", "B2", False),
        ("A", "A2", False),
    ]
    assert summary["valid"] and summary["complete"] and summary["mode"] == "t0_abba"
    assert summary["paired_ratio"]["geo_mean_ratio"] == pytest.approx(1.2)
    assert summary["per_shape"]["s2"]["n"] == 1
    assert summary["per_shape"]["s2"]["ci95_low"] is None
    assert json.loads((out / "summary.json").read_text())["valid"] is True
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * (2 + 4 + 1)
    with pytest.raises(FileExistsError):
        runner.run_greedy_abba(
            ScriptedArm([], 1.0), ScriptedArm([], 1.0), shapes=["s1"], out_dir=out, experiment="exp"
        )


def test_multiseed_uses_all_seeds_once_warm() -> None:
    log: list = []
    summary = runner.run_multiseed(
        ScriptedArm(log, 100.0),
        ScriptedArm(log, 101.0),
        shapes=["s1"],
        out_dir=None,
        experiment="exp",
        provenance_fn=fake_provenance,
    )
    assert summary["mode"] == "multiseed_abba"
    assert [b["seed"] for b in summary["blocks"]] == [42, 137, 999, 2025, 7777]
    assert sum(t.warmup for t in log) == 2
    assert all(t.temperature == 1.0 for t in log)
    with pytest.raises(ValueError, match="temperature"):
        runner.run_multiseed(None, None, shapes=["s"], temperature=0.0, out_dir=None, experiment="e")


def test_drift_limit_retries_whole_block() -> None:
    arm_a = ScriptedArm([], [100.0, 103.0, 100.0, 102.0])
    arm_b = ScriptedArm([], 110.0)
    block = runner.run_block(arm_a, arm_b, shape="s", temperature=0.0, seed=None)
    assert [a["valid"] for a in block["attempts"]] == [False, True]
    assert "drift 3.00%" in block["attempts"][0]["reasons"][0]
    # Exactly 2.0% is inside the limit.
    assert block["drift_pct"] == pytest.approx(2.0)
    assert block["a_mean_tps"] == pytest.approx(101.0)


def test_invalid_telemetry_retries_then_fails() -> None:
    log: list = []
    states = iter([False, False])
    block = runner.run_block(
        ScriptedArm(log, 100.0),
        ScriptedArm(log, 100.0),
        shape="s",
        temperature=0.0,
        seed=None,
        sampler_factory=lambda: FakeSampler(next(states)),
        max_attempts=2,
    )
    assert not block["valid"] and "ratio" not in block
    assert len(log) == 8


def test_telemetry_error_and_arm_errors_invalidate_the_attempt() -> None:
    class DeadSampler(FakeSampler):
        def __enter__(self):
            raise TelemetryError("telemetry stream gave no record at startup")

    block = runner.run_block(
        ScriptedArm([], 1.0),
        ScriptedArm([], 1.0),
        shape="s",
        temperature=0.0,
        seed=None,
        sampler_factory=lambda: DeadSampler(True),
        max_attempts=1,
    )
    assert block["attempts"][0]["reasons"] == ["telemetry stream gave no record at startup"]

    for bad in (0.0, float("nan"), "fast", True):
        block = runner.run_block(
            ScriptedArm([], 100.0),
            ScriptedArm([], bad),
            shape="s",
            temperature=0.0,
            seed=None,
            max_attempts=1,
        )
        assert "invalid tps" in block["attempts"][0]["reasons"][0]
        assert block["drift_pct"] is None
    with pytest.raises(ValueError, match="max_attempts"):
        runner.run_block(None, None, shape="s", temperature=0.0, seed=None, max_attempts=0)


def test_all_blocks_invalid_gives_no_ratio_and_warmup_error_is_logged(tmp_path: Path) -> None:
    def broken(_trial):
        raise runner.ArmError("boom")

    summary = runner.run_greedy_abba(
        broken, broken, shapes=["s"], out_dir=tmp_path / "r", experiment="e", provenance_fn=fake_provenance
    )
    assert summary["complete"] and not summary["valid"] and summary["paired_ratio"] is None
    first = json.loads((tmp_path / "r" / "trials.jsonl").read_text().splitlines()[0])
    assert first["result"] == {"error": "boom"}
    with pytest.raises(ValueError, match="must not be empty"):
        runner.run_greedy_abba(broken, broken, shapes=[], out_dir=None, experiment="e")


def test_command_arm_formats_and_parses() -> None:
    seen: list = []

    def fake(argv, **kwargs):
        seen.append((argv, kwargs))
        return CommandResult(0, 'log line\n{"tps": 90.5, "tokens": 256}\nnot json\n{"other": 1}\n')

    arm = runner.CommandArm(
        "worker --shape {shape} --seed {seed} --w {warmup} {arm}{slot} {temperature}", runner=fake, timeout_s=5
    )
    out = arm(runner.Trial("A", "A1", "long code", 0.0, None))
    assert out == {"tps": 90.5, "tokens": 256}
    assert seen[0][0] == ["worker", "--shape", "long code", "--seed", "none", "--w", "0", "AA1", "0.0"]
    assert seen[0][1] == {"timeout_s": 5}


def test_command_arm_failures() -> None:
    trial = runner.Trial("B", "B1", "s", 1.0, 42)
    failed = runner.CommandArm("x", runner=lambda *_a, **_k: CommandResult(3, "", "bad thing"))
    with pytest.raises(runner.ArmError, match="exited 3: bad thing"):
        failed(trial)
    silent = runner.CommandArm("x", runner=lambda *_a, **_k: CommandResult(0, "hello\n"))
    with pytest.raises(runner.ArmError, match="no JSON line"):
        silent(trial)
    with pytest.raises(ValueError, match="empty"):
        runner.CommandArm("   ")
    for template in ("x {model}", "x {0}", "x {shape.nope}", "x {"):
        with pytest.raises(ValueError):
            runner.CommandArm(template)


def emit(tps: float) -> str:
    code = f"import json; print(json.dumps({{'tps': {tps}}}))"
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code.replace('{', '{{').replace('}', '}}'))}"


def test_main_runs_both_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    base = ["--arm-a", emit(100), "--arm-b", emit(130), "--experiment", "cli", "--shapes", "s1,"]
    assert runner.main([*base, "--out", str(tmp_path / "t0"), "--no-telemetry"]) == 0
    assert json.loads(capsys.readouterr().out)["paired_ratio"]["geo_mean_ratio"] == pytest.approx(1.3)

    monkeypatch.setattr(runner, "TelemetrySampler", lambda: FakeSampler(False))
    args = [*base, "--out", str(tmp_path / "t1"), "--temperature", "1.0", "--seeds", "1,2", "--max-attempts", "1"]
    assert runner.main(args) == 1
    saved = json.loads((tmp_path / "t1" / "summary.json").read_text())
    assert saved["seeds"] == [1, 2] and saved["valid"] is False

    with pytest.raises(SystemExit):
        runner.main([*base, "--out", str(tmp_path / "t0"), "--no-telemetry"])
    assert "already holds a run" in capsys.readouterr().err


def test_main_default_seeds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--arm-a", emit(1), "--arm-b", emit(1), "--experiment", "c", "--shapes", "s", "--no-telemetry"]
    assert runner.main([*args, "--out", str(tmp_path / "d"), "--temperature", "1", "--warmups", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["paired_ratio"]["n"] == 5


def test_run_block_attempt_warmup_runs_inside_sampler_before_a1() -> None:
    events: list[str] = []

    class TrackingSampler(FakeSampler):
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *_exc):
            events.append("exit")
            return None

    class TrackingArm:
        def __init__(self, vals: list[float]) -> None:
            self.vals = vals

        def __call__(self, trial: runner.Trial) -> dict:
            events.append(trial.slot)
            return {"tps": self.vals.pop(0)}

    block = runner.run_block(
        TrackingArm([100.0, 110.0, 100.0, 100.0]),
        TrackingArm([120.0, 120.0, 120.0, 120.0]),
        shape="s",
        temperature=0.0,
        seed=42,
        sampler_factory=lambda: TrackingSampler(True),
        attempt_warmup=lambda: events.append("warmup"),
        max_attempts=2,
    )
    assert block["valid"] is True
    assert len(block["attempts"]) == 2
    expected_attempt = ["enter", "warmup", "A1", "B1", "B2", "A2", "exit"]
    assert events == expected_attempt + expected_attempt
