"""Tests for the paired statistics module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_suite.core import stats


def test_exact_mcnemar_known_values() -> None:
    assert stats.exact_mcnemar_test(0, 0)["p_value"] == 1.0
    assert stats.exact_mcnemar_test(0, 5)["p_value"] == pytest.approx(0.0625)
    assert stats.exact_mcnemar_test(5, 0)["p_value"] == pytest.approx(0.0625)
    # 2 * (C(10,0) + C(10,1) + C(10,2)) / 1024
    assert stats.exact_mcnemar_test(2, 8)["p_value"] == pytest.approx(112 / 1024)
    assert stats.exact_mcnemar_test(4, 4)["p_value"] == 1.0
    assert stats.exact_mcnemar_test(700, 700)["n_discordant"] == 1400


def test_exact_mcnemar_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        stats.exact_mcnemar_test(-1, 2)


def test_bootstrap_ci_is_deterministic_and_ordered() -> None:
    diffs = np.linspace(-1.0, 3.0, 41)
    one = stats.paired_bootstrap_ci(diffs, n_boot=2500, alpha=0.10)
    two = stats.paired_bootstrap_ci(diffs, n_boot=2500, alpha=0.10)
    assert one == two
    assert one["ci_low"] < one["mean"] < one["ci_high"]
    wide = stats.paired_bootstrap_ci(diffs, n_boot=2500, alpha=0.05)
    assert wide["ci_low"] <= one["ci_low"] and wide["ci_high"] >= one["ci_high"]
    constant = stats.paired_bootstrap_ci([2.0] * 5, n_boot=100)
    assert (constant["ci_low"], constant["ci_high"]) == (2.0, 2.0)


@pytest.mark.parametrize(
    ("values", "kwargs", "message"),
    [
        ([], {}, "non-empty"),
        ([[1.0]], {}, "non-empty"),
        ([float("nan")], {}, "finite"),
        ([1.0], {"n_boot": 0}, "n_boot"),
        ([1.0], {"alpha": 1.0}, "alpha"),
    ],
)
def test_bootstrap_input_validation(values: list, kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stats.paired_bootstrap_ci(values, **kwargs)


def test_paired_binary_stats_counts_and_delta() -> None:
    ref = [1, 1, 1, 0, 0, 1, 1, 1, 1, 1]
    cand = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    out = stats.paired_binary_stats(ref, cand, n_boot=2000)
    assert (out["discordant_b"], out["discordant_c"]) == (2, 1)
    assert out["delta_pp"] == pytest.approx(-10.0)
    assert out["p_mcnemar"] == 1.0
    assert out["ci95_low"] <= out["ci90_low"] <= out["ci90_high"] <= out["ci95_high"]
    assert out == stats.paired_binary_stats(np.array(ref, bool), np.array(cand, bool), n_boot=2000)


@pytest.mark.parametrize(
    ("ref", "cand", "message"),
    [([1, 0], [1], "differ in length"), ([2, 0], [1, 0], "0/1"), ([], [], "non-empty")],
)
def test_paired_binary_stats_validation(ref: list, cand: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stats.paired_binary_stats(ref, cand)


@pytest.mark.parametrize(
    ("low", "high", "p", "delta", "coding_ok", "expected"),
    [
        (-2.0, 1.0, 0.5, -0.5, True, "PASS"),
        (-2.0, 1.0, 0.5, -0.5, False, "INCONCLUSIVE"),
        (-6.0, -2.5, 0.2, -4.0, True, "FAIL"),
        (-5.0, -1.0, 0.01, -3.0, True, "FAIL"),
        (-5.0, -1.0, 0.20, -3.0, True, "INCONCLUSIVE"),
        (-2.5, 0.5, 0.01, -1.0, True, "INCONCLUSIVE"),
        # A significant loss wins over a passing interval.
        (-1.9, 0.0, 0.01, -2.1, True, "FAIL"),
    ],
)
def test_classify_tier4_verdict(low, high, p, delta, coding_ok, expected) -> None:
    payload = {"ci90_low": low, "ci90_high": high, "p_mcnemar": p, "delta_pp": delta}
    assert stats.classify_tier4_verdict(payload, coding_pass_rate_ok=coding_ok) == expected


def test_paired_ratio_stats() -> None:
    out = stats.paired_ratio_stats([10.0, 20.0, 40.0], [20.0, 20.0, 20.0], n_boot=2000)
    assert out["mean_ratio"] == pytest.approx((2.0 + 1.0 + 0.5) / 3)
    assert out["geo_mean_ratio"] == pytest.approx(1.0)
    assert out["min_ratio"] == pytest.approx(0.5)
    assert out["ci95_low"] <= out["geo_mean_ratio"] <= out["ci95_high"]
    flat = stats.paired_ratio_stats([50.0, 80.0], [55.0, 88.0], n_boot=100)
    assert flat["ci95_low"] == pytest.approx(1.1) and flat["ci95_high"] == pytest.approx(1.1)
    assert math.isclose(flat["geo_mean_ratio"], 1.1)


def test_single_pair_has_no_interval() -> None:
    out = stats.paired_ratio_stats([100.0], [101.0])
    assert out["n"] == 1 and out["geo_mean_ratio"] == pytest.approx(1.01)
    assert out["ci95_low"] is None and out["ci95_high"] is None


@pytest.mark.parametrize(
    ("ref", "cand", "message"),
    [
        ([1.0], [1.0, 2.0], "equal-length"),
        ([], [], "equal-length"),
        ([1.0, 0.0], [1.0, 1.0], "positive"),
        ([1.0], [float("inf")], "finite"),
    ],
)
def test_paired_ratio_stats_validation(ref: list, cand: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stats.paired_ratio_stats(ref, cand)
