"""Tests for the bandwidth roofline model."""

from __future__ import annotations

import json

import pytest

from tps_suite.core import roofline


def test_m1_budget_matches_plan() -> None:
    budget = roofline.active_bytes_m1()
    assert roofline.expert_bytes() == 2_555_904
    assert round(budget["routed_moe_6b"] / 1e6) == 818
    assert round(budget["lm_head_248k"] / 1e6) == 413
    total = sum(budget.values())
    assert round(total / 1e9, 3) == 3.301
    assert round(1000.0 / roofline.time_ms(total), 1) == 99.7
    assert round(roofline.time_ms(total), 2) == 10.03


def test_verify_union_model() -> None:
    assert roofline.verify_bytes(1) == sum(roofline.active_bytes_m1().values())
    assert round(roofline.verify_bytes(8) / 1e9, 2) == 9.03
    assert round(roofline.verify_bytes(8, u=36) / 1e9, 2) == 6.16
    assert roofline.verify_bytes(8, u=64) == roofline.verify_bytes(8)


def test_drafter_row_gathered_model() -> None:
    ms = lambda *a, **k: round(roofline.time_ms(roofline.drafter_bytes(*a, **k)), 2)
    assert ms("bf16") == 2.88
    assert ms("q8") == 2.12
    assert ms("q8", head_rows=roofline.FRSPEC_ROWS) == 1.20
    dense = roofline.drafter_bytes("q8", row_gathered=False)
    assert dense - roofline.drafter_bytes("q8") == roofline.CODEBOOK_BYTES == 254_279_680


@pytest.mark.parametrize(
    "call",
    [
        lambda: roofline.verify_bytes(0),
        lambda: roofline.verify_bytes(8, u=7),
        lambda: roofline.verify_bytes(2, u=17),
        lambda: roofline.drafter_bytes("fp32"),
        lambda: roofline.lm_head_bytes(0),
        lambda: roofline.time_ms(1.0, 0.0),
        lambda: roofline.break_even_acceptance(0.0, 1.0, 10.0),
        lambda: roofline.break_even_acceptance(1.0, -1.0, 10.0),
        lambda: roofline.roofline_capture(100.0, 0.0, 10.0, 2.0),
    ],
)
def test_invalid_inputs_raise(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_break_even_and_capture() -> None:
    assert roofline.break_even_acceptance(18.0, 2.0, 10.0) == pytest.approx(2.0)
    # E=4 over a 20 ms cycle gives a 200 tok/s roof.
    assert roofline.roofline_capture(150.0, 4.0, 18.0, 2.0) == pytest.approx(0.75)


def test_main_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert roofline.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verify"]["u"] == 36
    assert report["drafter"]["q8_full_head"]["ms"] == pytest.approx(2.1212, abs=1e-3)
    assert report["drafter"]["q8_frspec_65536"]["break_even_acceptance"] == pytest.approx(1.99, abs=0.01)

    assert roofline.main(["--m", "4"]) == 0
    text = capsys.readouterr().out
    assert "99.7 tok/s" in text and "u=32" in text


def test_main_rejects_bad_union(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        roofline.main(["--m", "2", "--u", "99"])
    assert "u must be in" in capsys.readouterr().err
