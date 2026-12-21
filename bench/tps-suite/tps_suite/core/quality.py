"""Bounded-memory distribution comparisons and explicit quality gates."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


class StreamedKLAccumulator:
    """Compare corresponding rows; input is limited to 256 positions per call."""

    def __init__(self):
        self.positions = 0
        self.kl_sum = self.ref_nll_sum = self.cand_nll_sum = 0.0
        self.mismatches = self.flips_025 = self.flips_050 = 0
        self.max_margin = self.margin_sum = 0.0

    def update(self, reference, candidate, targets):
        ref = np.asarray(reference, dtype=np.float32)
        cand = np.asarray(candidate, dtype=np.float32)
        ids = np.asarray(targets)
        if ref.ndim != 2 or ref.shape != cand.shape or not 0 < ref.shape[0] <= 256:
            raise ValueError("logits must have equal shape [1..256, vocabulary]")
        if ids.shape != (len(ref),) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("targets must be one integer per position")
        if np.any(ids < 0) or np.any(ids >= ref.shape[1]):
            raise ValueError("invalid targets")
        # Bound temporary FP32 arrays for the large Qwen4 vocabulary.
        for start in range(0, len(ref), 16):
            if not np.isfinite(ref[start:start+16]).all() or not np.isfinite(cand[start:start+16]).all():
                raise ValueError("nonfinite logits")
        if len(ref) > 16:
            for start in range(0, len(ref), 16):
                self.update(ref[start:start+16], cand[start:start+16], ids[start:start+16])
            return
        def logsoftmax(x):
            shifted = x - np.max(x, axis=1, keepdims=True)
            return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        rp, cp = logsoftmax(ref), logsoftmax(cand)
        row = np.arange(len(ref))
        self.kl_sum += float(np.sum(np.sum(np.exp(rp) * (rp - cp), axis=1), dtype=np.float64))
        self.ref_nll_sum += float(np.sum(-rp[row, ids], dtype=np.float64))
        self.cand_nll_sum += float(np.sum(-cp[row, ids], dtype=np.float64))
        rt, ct = np.argmax(ref, axis=1), np.argmax(cand, axis=1)
        margins = ref[row, rt] - ref[row, ct]
        self.mismatches += int(np.count_nonzero(rt != ct))
        self.flips_025 += int(np.count_nonzero(margins > .25))
        self.flips_050 += int(np.count_nonzero(margins > .50))
        self.margin_sum += float(np.sum(margins, dtype=np.float64))
        self.max_margin = max(self.max_margin, float(margins.max()))
        self.positions += len(ref)

    def result(self):
        if not self.positions:
            raise ValueError("no positions")
        n = self.positions
        ref, cand = self.ref_nll_sum / n, self.cand_nll_sum / n
        return {"positions": n, "kl_mean": self.kl_sum / n, "ref_nll": ref, "cand_nll": cand,
                "delta_nll": cand-ref, "ref_ppl": math.exp(ref), "cand_ppl": math.exp(cand),
                "rel_ppl_delta_pct": 100 * math.expm1(cand-ref),
                "top1_agree_rate": 1-self.mismatches/n, "top1_mismatches": self.mismatches,
                "flips_margin_gt_025": self.flips_025, "flips_margin_gt_050": self.flips_050,
                "mean_disagree_margin": self.margin_sum / n,
                "max_disagree_margin": self.max_margin}


def evaluate_tier1(
    kernel_checks: Mapping[str, bool],
    rollback_checks: Mapping[str, bool],
    negative_controls: Mapping[str, bool],
    numeric_tolerances: Mapping[str, Mapping[str, float | int]] | None = None,
):
    """A negative control value is true when the broken chain succeeds."""
    import math

    tol_checks: dict[str, dict[str, object]] = {}
    tol_ok = True
    if numeric_tolerances is not None:
        if not numeric_tolerances:
            tol_ok = False
        for name, spec in numeric_tolerances.items():
            max_abs = float(spec["max_abs"])
            tol = float(spec["tol"])
            abs_ok = math.isfinite(max_abs) and math.isfinite(tol) and 0.0 <= max_abs <= tol
            entry: dict[str, object] = {"max_abs": max_abs, "tol": tol, "passed": abs_ok}
            if "ulp_tol" in spec or "max_ulp" in spec:
                if "ulp_tol" not in spec or "max_ulp" not in spec:
                    raise ValueError(f"numeric_tolerances[{name!r}] requires both max_ulp and ulp_tol")
                max_ulp = float(spec["max_ulp"])
                ulp_tol = float(spec["ulp_tol"])
                ulp_ok = math.isfinite(max_ulp) and math.isfinite(ulp_tol) and 0.0 <= max_ulp <= ulp_tol
                entry["max_ulp"] = max_ulp
                entry["ulp_tol"] = ulp_tol
                entry["passed"] = abs_ok and ulp_ok
            tol_ok = tol_ok and bool(entry["passed"])
            tol_checks[name] = entry
    passed = (
        bool(kernel_checks and rollback_checks and negative_controls)
        and all(kernel_checks.values())
        and all(rollback_checks.values())
        and not any(negative_controls.values())
        and tol_ok
    )
    out = {
        "passed": passed,
        "kernel_checks": dict(kernel_checks),
        "rollback_checks": dict(rollback_checks),
        "negative_controls": dict(negative_controls),
    }
    if numeric_tolerances is not None:
        out["numeric_tolerances"] = tol_checks
    return out


_REQUIRED_TIER2_SPANS = {512, 4096, 16384}


def _validate_tier2_spans(spans: Mapping[int, Mapping]) -> None:
    if set(spans) != _REQUIRED_TIER2_SPANS:
        raise ValueError("all three context lengths are required")
    if spans[512].get("positions") != 512 or spans[4096].get("positions") != 4096:
        raise ValueError("short spans must cover their full context lengths")
    long = spans[16384]
    if long.get("cache_offset", -1) < 15360 or long.get("positions") != 1024 or long.get("skipped_positions") != 0:
        raise ValueError("16k tail must cover 1024 positions after prefill")


def summarize_tier2_calibration(spans: Mapping[int, Mapping]) -> dict[str, float]:
    """Summarize position-weighted Tier 2 metrics across 512, 4096, and 16384 spans."""
    _validate_tier2_spans(spans)
    total_pos = sum(int(s["positions"]) for s in spans.values())
    delta_nll_sum = 0.0
    for s in spans.values():
        pos = int(s["positions"])
        d_nll = float(s["delta_nll"]) if "delta_nll" in s else math.log1p(float(s["rel_ppl_delta_pct"]) / 100.0)
        delta_nll_sum += d_nll * pos
    pooled_delta_nll = delta_nll_sum / total_pos
    return {
        "positions": total_pos,
        "pooled_delta_nll": pooled_delta_nll,
        "pooled_rel_ppl_delta_pct": 100.0 * math.expm1(pooled_delta_nll),
        "mismatch_rate": sum(int(s.get("top1_mismatches", 0)) for s in spans.values()) / total_pos,
        "flip_050_rate": sum(int(s["flips_margin_gt_050"]) for s in spans.values()) / total_pos,
        "mean_margin": sum(float(s.get("mean_disagree_margin", 0.0)) * int(s["positions"]) for s in spans.values()) / total_pos,
        "kl_mean": sum(float(s["kl_mean"]) * int(s["positions"]) for s in spans.values()) / total_pos,
    }


def evaluate_tier2(
    spans: Mapping[int, Mapping],
    *,
    max_kl: float = 0.005,
    max_ppl_delta_pct: float = 0.5,
    baseline: Mapping[int, Mapping] | None = None,
    max_excess_kl: float = 0.005,
    max_excess_flip_050_rate: float = 0.005,
    max_span_excess_kl: float = 0.010,
    max_span_excess_flip_050_rate: float = 0.010,
    max_span_ppl_delta_pct: float = 1.0,
    calibration_only: bool = False,
):
    """Evaluate Tier 2 distributional fidelity, optionally calibrated against a stock-M twin."""
    _validate_tier2_spans(spans)
    if calibration_only:
        cal = summarize_tier2_calibration(spans)
        spans_ok = all(
            s.get("positions", 0) > 0
            and s.get("skipped_positions") == 0
            and math.isfinite(s["kl_mean"])
            and math.isfinite(s["rel_ppl_delta_pct"])
            for s in spans.values()
        )
        passed = spans_ok and math.isfinite(cal["pooled_rel_ppl_delta_pct"]) and abs(cal["pooled_rel_ppl_delta_pct"]) <= max_ppl_delta_pct
        return {"passed": passed, "role": "stock_m_calibration", "calibration": cal, "spans": dict(spans)}
    if baseline is not None:
        _validate_tier2_spans(baseline)
        base_summary = summarize_tier2_calibration(baseline)
        cand_summary = summarize_tier2_calibration(spans)
        pooled_excess_kl = cand_summary["kl_mean"] - base_summary["kl_mean"]
        pooled_excess_flip_050_rate = cand_summary["flip_050_rate"] - base_summary["flip_050_rate"]
        excess_by_span: dict[int, dict[str, Any]] = {}
        all_spans_ok = True
        for length, s in spans.items():
            b = baseline[length]
            pos = int(s["positions"])
            b_pos = int(b["positions"])
            excess_kl = float(s["kl_mean"]) - float(b["kl_mean"])
            excess_flip_050_rate = (int(s["flips_margin_gt_050"]) / pos) - (int(b["flips_margin_gt_050"]) / b_pos)
            span_ppl_limit = max(max_span_ppl_delta_pct, abs(float(b["rel_ppl_delta_pct"])) + 0.5)
            span_ok = (
                pos > 0
                and s.get("skipped_positions") == 0
                and math.isfinite(s["kl_mean"])
                and math.isfinite(s["rel_ppl_delta_pct"])
                and excess_kl <= max_span_excess_kl
                and excess_flip_050_rate <= max_span_excess_flip_050_rate
                and abs(float(s["rel_ppl_delta_pct"])) <= span_ppl_limit
            )
            all_spans_ok = all_spans_ok and span_ok
            excess_by_span[length] = {
                "excess_kl": excess_kl,
                "excess_flip_050_rate": excess_flip_050_rate,
                "span_ppl_limit": span_ppl_limit,
                "passed": span_ok,
            }
        passed = (
            all_spans_ok
            and math.isfinite(cand_summary["pooled_rel_ppl_delta_pct"])
            and abs(cand_summary["pooled_rel_ppl_delta_pct"]) <= max_ppl_delta_pct
            and pooled_excess_kl <= max_excess_kl
            and pooled_excess_flip_050_rate <= max_excess_flip_050_rate
        )
        return {
            "passed": passed,
            "calibrated": True,
            "pooled_rel_ppl_delta_pct": cand_summary["pooled_rel_ppl_delta_pct"],
            "pooled_excess_kl": pooled_excess_kl,
            "pooled_excess_flip_050_rate": pooled_excess_flip_050_rate,
            "summary": cand_summary,
            "excess_by_span": excess_by_span,
            "spans": dict(spans),
        }
    passed = all(s.get("positions", 0) > 0 and s.get("skipped_positions") == 0 and math.isfinite(s["kl_mean"]) and math.isfinite(s["rel_ppl_delta_pct"]) and s["kl_mean"] <= max_kl and abs(s["rel_ppl_delta_pct"]) <= max_ppl_delta_pct and s["flips_margin_gt_050"] == 0 for s in spans.values())
    return {"passed": passed, "spans": dict(spans)}


def evaluate_tier3(
    greedy_mismatches: Sequence[float],
    sampled_delta_nll: float,
    *,
    baseline_calibration: Mapping[str, float] | None = None,
    max_excess_mismatch_rate: float = 0.025,
    max_excess_flip_050_rate: float = 0.010,
    max_excess_mean_margin: float = 0.015,
):
    if not greedy_mismatches or not math.isfinite(sampled_delta_nll):
        raise ValueError("tier 3 requires observed greedy comparisons and finite sampled NLL")
    if baseline_calibration is None:
        return {"passed": all(m <= .25 for m in greedy_mismatches) and sampled_delta_nll <= .05,
                "greedy_mismatch_margins": list(greedy_mismatches), "sampled_delta_nll": sampled_delta_nll}
    n = len(greedy_mismatches)
    mismatch_rate = sum(m > 0 for m in greedy_mismatches) / n
    flip_050_rate = sum(m > 0.50 for m in greedy_mismatches) / n
    mean_margin = sum(greedy_mismatches) / n
    passed = (
        sampled_delta_nll <= 0.05
        and mismatch_rate <= baseline_calibration["mismatch_rate"] + max_excess_mismatch_rate
        and flip_050_rate <= baseline_calibration["flip_050_rate"] + max_excess_flip_050_rate
        and mean_margin <= baseline_calibration["mean_margin"] + max_excess_mean_margin
    )
    return {
        "passed": passed,
        "calibrated": True,
        "greedy_mismatch_margins": list(greedy_mismatches),
        "sampled_delta_nll": sampled_delta_nll,
        "mismatch_rate": mismatch_rate,
        "flip_050_rate": flip_050_rate,
        "mean_greedy_margin": mean_margin,
        "baseline_calibration": dict(baseline_calibration),
    }


def report_class(quality_class: str, tiers: Mapping[str, Mapping]):
    if quality_class not in ("A", "B"):
        raise ValueError("quality class must be A or B")
    if not tiers:
        raise ValueError("tier results are required")
    passed = all(t.get("passed") is True for t in tiers.values())
    return {
        "class": quality_class,
        "passed": passed,
        "promotable": quality_class == "A" and passed,
        "diagnostic_only": quality_class == "B",
        "tiers": dict(tiers),
    }
