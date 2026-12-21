"""Paired statistics for quality and throughput comparisons (stdlib and NumPy only).

Discordant pair convention for McNemar: ``b`` counts items where the reference
passed and the candidate failed; ``c`` counts the reverse.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_SEED = 20261207
DEFAULT_N_BOOT = 10_000
_BOOT_CHUNK = 1_000


def exact_mcnemar_test(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on the discordant counts."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got b={b}, c={c}")
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
        p_value = min(1.0, (2 * tail) / (1 << n))
    return {
        "b": b,
        "c": c,
        "n_discordant": n,
        "p_value": p_value,
        "method": "exact_binomial_two_sided",
    }


def _bootstrap_means(values: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Return ``n_boot`` resampled means, drawn in chunks to bound memory."""
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must all be finite")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, _BOOT_CHUNK):
        count = min(_BOOT_CHUNK, n_boot - start)
        idx = rng.integers(0, values.size, size=(count, values.size))
        means[start : start + count] = values[idx].mean(axis=1)
    return means


def _percentile_ci(means: np.ndarray, alpha: float) -> tuple[float, float]:
    """Percentile interval of level ``1 - alpha``."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Percentile bootstrap interval for the mean of paired differences."""
    values = np.asarray(diffs, dtype=np.float64)
    low, high = _percentile_ci(_bootstrap_means(values, n_boot, seed), alpha)
    return {
        "mean": float(values.mean()),
        "ci_low": low,
        "ci_high": high,
        "alpha": alpha,
        "n": int(values.size),
        "n_boot": n_boot,
        "seed": seed,
    }


def _as_binary(outcomes: Sequence[Any], name: str) -> np.ndarray:
    """Coerce 0/1 or bool outcomes to a boolean vector and reject other values."""
    arr = np.asarray(outcomes)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if arr.dtype != bool and not np.all(np.isin(arr, (0, 1))):
        raise ValueError(f"{name} must contain only booleans or 0/1 values")
    return arr.astype(bool)


def paired_binary_stats(
    ref_outcomes: Sequence[Any],
    cand_outcomes: Sequence[Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired pass-rate delta (percentage points), bootstrap CIs and McNemar p."""
    ref = _as_binary(ref_outcomes, "ref_outcomes")
    cand = _as_binary(cand_outcomes, "cand_outcomes")
    if ref.size != cand.size:
        raise ValueError(f"paired outcomes differ in length: {ref.size} vs {cand.size}")
    diffs_pp = (cand.astype(np.float64) - ref.astype(np.float64)) * 100.0
    means = _bootstrap_means(diffs_pp, n_boot, seed)
    ci90 = _percentile_ci(means, 0.10)
    ci95 = _percentile_ci(means, 0.05)
    b = int(np.sum(ref & ~cand))
    c = int(np.sum(~ref & cand))
    return {
        "n": int(ref.size),
        "ref_pass_rate": float(ref.mean()),
        "cand_pass_rate": float(cand.mean()),
        "delta_pp": float(diffs_pp.mean()),
        "ci90_low": ci90[0],
        "ci90_high": ci90[1],
        "ci95_low": ci95[0],
        "ci95_high": ci95[1],
        "p_mcnemar": exact_mcnemar_test(b, c)["p_value"],
        "discordant_b": b,
        "discordant_c": c,
        "n_boot": n_boot,
        "seed": seed,
    }


def classify_tier4_verdict(
    stats: Mapping[str, Any],
    *,
    coding_pass_rate_ok: bool,
    margin_pp: float = 2.0,
) -> str:
    """Return the non-inferiority verdict: ``PASS``, ``FAIL`` or ``INCONCLUSIVE``.

    The failure conditions are tested first so that a significant loss can never
    be reported as a pass.
    """
    floor = -abs(margin_pp)
    significant_loss = stats["p_mcnemar"] < 0.05 and stats["delta_pp"] < floor
    if stats["ci90_high"] < floor or significant_loss:
        return "FAIL"
    if stats["ci90_low"] >= floor and coding_pass_rate_ok:
        return "PASS"
    return "INCONCLUSIVE"


def paired_ratio_stats(
    ref_vals: Sequence[float],
    cand_vals: Sequence[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired candidate/reference ratios with a 95% CI on the geometric mean.

    One pair gives no spread, so the interval is ``None``. A "CI above 1" rule
    then fails loudly instead of passing on a single ratio.
    """
    ref = np.asarray(ref_vals, dtype=np.float64)
    cand = np.asarray(cand_vals, dtype=np.float64)
    if ref.ndim != 1 or ref.size == 0 or ref.shape != cand.shape:
        raise ValueError("ref_vals and cand_vals must be equal-length non-empty vectors")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        raise ValueError("ref_vals and cand_vals must be finite")
    if np.any(ref <= 0) or np.any(cand <= 0):
        raise ValueError("ref_vals and cand_vals must be strictly positive")
    ratios = cand / ref
    logs = np.log(ratios)
    low = high = None
    if ratios.size > 1:
        bounds = _percentile_ci(_bootstrap_means(logs, n_boot, seed), 0.05)
        low, high = (float(np.exp(b)) for b in bounds)
    return {
        "n": int(ratios.size),
        "mean_ratio": float(ratios.mean()),
        "geo_mean_ratio": float(np.exp(logs.mean())),
        "min_ratio": float(ratios.min()),
        "ci95_low": low,
        "ci95_high": high,
        "n_boot": n_boot,
        "seed": seed,
    }
