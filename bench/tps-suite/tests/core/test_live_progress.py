"""Host-venv unit tests for tps_suite.core.live_progress."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tps_suite.core.live_progress import (
    MAX_RECENT_ROWS,
    LiveProgress,
    format_duration,
    render_live_progress_html,
)


def test_format_duration() -> None:
    assert format_duration(None) == "estimating…"
    assert format_duration(-1.0) == "estimating…"
    assert format_duration(float("nan")) == "estimating…"
    assert format_duration(0.0) == "0s"
    assert format_duration(42.4) == "42s"
    assert format_duration(75.0) == "1m 15s"
    assert format_duration(3700.0) == "1h 01m 40s"


def test_live_progress_class_ema_row_cap_and_atomic_files(tmp_path: Path) -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    run_dir = tmp_path / "run"
    live_dir = tmp_path / "live"
    lp = LiveProgress(
        experiment=19,
        stage="raw_probe",
        run_dir=run_dir,
        total_steps=25,
        live_dir=live_dir,
        emit_stdout=False,
        clock=fake_clock,
    )
    st0 = lp.start(phase="generating")
    assert st0["status"] == "running" and st0["eta_s"] is None
    assert (run_dir / "progress.json").is_file()
    assert (run_dir / "progress.html").is_file()
    assert (live_dir / "current.json").is_file()
    assert (live_dir / "current.html").is_file()

    # First step in class 'short' takes 10s
    now[0] = 110.0
    lp.update(
        completed=1,
        step_label="short-1",
        class_key="short",
        step_duration_s=10.0,
        remaining_classes=["short", "long"],
        max_drift_a=0.4,
        max_drift_b=0.5,
        gpu_freq_mhz=1320.0,
        row={"label": "short-1", "a_tps": 44.0, "b_tps": 96.0, "ratio": 2.18, "drift": "0.4/0.5%", "mhz": 1320.0},
    )
    assert math.isclose(lp.estimate_eta_s(["short", "long"]) or 0.0, 20.0)

    # First step in class 'long' takes 30s -> short=10, long=30, overall=0.35*30+0.65*10=17
    now[0] = 140.0
    lp.update(
        completed=2,
        step_label="long-1",
        class_key="long",
        step_duration_s=30.0,
        remaining_classes=["short", "long", "unknown"],
    )
    assert math.isclose(lp.estimate_eta_s(["short", "long", "unknown"]) or 0.0, 10.0 + 30.0 + 17.0)

    # Push > MAX_RECENT_ROWS rows to confirm capping and monotonic max drift
    for idx in range(3, 26):
        now[0] += 5.0
        lp.update(
            completed=idx,
            step_label=f"s-{idx}",
            max_drift_a=0.2,
            max_drift_b=0.9 if idx == 10 else 0.3,
            row={"label": f"s-{idx}", "a_tps": 45.0, "b_tps": 90.0, "ratio": 2.0, "drift": "0.2%", "mhz": 1300.0},
        )
    final_running = json.loads((live_dir / "current.json").read_text(encoding="utf-8"))
    assert len(final_running["rows"]) == MAX_RECENT_ROWS
    assert final_running["rows"][-1]["label"] == "s-25"
    assert final_running["max_drift_a"] == 0.4
    assert final_running["max_drift_b"] == 0.9

    done = lp.finish(status="complete", detail="all done")
    assert done["status"] == "complete" and done["eta_s"] == 0.0
    html_text = (live_dir / "current.html").read_text(encoding="utf-8")
    assert 'data-status="complete"' in html_text
    assert 'data-completed="25"' in html_text
    assert 'data-total="25"' in html_text
    assert 'data-eta-s="0"' in html_text

    # No lingering temporary files in either directory
    assert sorted(p.name for p in run_dir.iterdir()) == ["progress.html", "progress.json"]
    assert sorted(p.name for p in live_dir.iterdir()) == ["current.html", "current.json"]


def test_live_progress_finish_failed_and_html_contract(tmp_path: Path) -> None:
    lp = LiveProgress(
        experiment=19,
        stage="ablations",
        run_dir=tmp_path / "run",
        total_steps=18,
        live_dir=tmp_path / "live",
        emit_stdout=False,
    )
    lp.start()
    lp.update(completed=3, step_label="short_code-512")
    lp.finish(status="failed", detail="drift abort")
    page = (tmp_path / "live" / "current.html").read_text(encoding="utf-8")
    assert '<meta name="t3-live-progress" content="1"' in page
    assert 'data-status="failed"' in page
    assert "<script" not in page.lower()
    assert "<canvas" not in page.lower()
    assert "transition:" not in page.lower()
    assert "animation:" not in page.lower()
    assert "var(--accent)" in page and "var(--foreground)" in page

    with pytest.raises(ValueError, match="finish status"):
        lp.finish(status="bogus")

    empty = render_live_progress_html({"status": "running", "experiment": 19, "stage": "check", "completed": 0, "total": 0})
    assert 'data-status="running"' in empty and "estimating…" in empty
