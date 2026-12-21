"""Statistical comparison, paired significance testing, and response-diff analytics."""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

import numpy as np
from scipy.stats import binomtest


def _word_tokens(text: str, *, limit: int = 800) -> list[str]:
    return re.findall(r"\S+", text)[:limit]


def _rouge_l_f1(ref_tokens: list[str], cand_tokens: list[str]) -> float:
    """Compute token-level LCS ROUGE-L F1 with O(min(m, n)) rolling DP."""
    m, n = len(ref_tokens), len(cand_tokens)
    if m == 0 and n == 0:
        return 1.0
    if m == 0 or n == 0:
        return 0.0
    if ref_tokens == cand_tokens:
        return 1.0
    prev = [0] * (n + 1)
    for a in ref_tokens:
        curr = [0] * (n + 1)
        for j, b in enumerate(cand_tokens, 1):
            if a == b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    return (2.0 * prec * rec) / (prec + rec)


def repetition_4gram_rate(text: str) -> float:
    """Return fraction of 4-word shingles that repeat earlier shingles (loop detector)."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < 8:
        return 0.0
    shingles = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    unique = len(set(shingles))
    return max(0.0, 1.0 - (unique / len(shingles)))


def compute_response_diff(ref_rec: dict[str, Any], cand_rec: dict[str, Any]) -> dict[str, Any]:
    """Measure exact surface, token-trajectory, and extracted-answer drift between two records."""
    ref_ans = str(ref_rec.get("answer_text") or "")
    cand_ans = str(cand_rec.get("answer_text") or "")
    ref_ids = ref_rec.get("token_ids") or []
    cand_ids = cand_rec.get("token_ids") or []

    exact_text = ref_ans.strip() == cand_ans.strip()
    exact_tokens = bool(ref_ids and cand_ids and ref_ids == cand_ids)

    if ref_ids and cand_ids:
        min_len = min(len(ref_ids), len(cand_ids))
        first_diff = next((i for i in range(min_len) if ref_ids[i] != cand_ids[i]), min_len)
        prefix_ratio = first_diff / max(len(ref_ids), 1)
    else:
        first_diff = 0
        prefix_ratio = 1.0 if exact_text else 0.0

    # Bound SequenceMatcher on very long texts so analysis stays fast
    char_sim = 1.0 if exact_text else difflib.SequenceMatcher(None, ref_ans[:6000], cand_ans[:6000]).ratio()
    rw = _word_tokens(ref_ans, limit=600)
    cw = _word_tokens(cand_ans, limit=600)
    rouge_l = _rouge_l_f1(rw, cw)

    rset, cset = set(rw), set(cw)
    jaccard = 1.0 if (not rset and not cset) else (len(rset & cset) / max(len(rset | cset), 1))

    ref_ext = str((ref_rec.get("grade") or {}).get("extracted") or "")
    cand_ext = str((cand_rec.get("grade") or {}).get("extracted") or "")
    ext_match = (ref_ext == cand_ext) if (ref_ext or cand_ext) else exact_text

    ref_tok_n = int(ref_rec.get("output_tokens") or len(ref_ids) or len(rw) or 1)
    cand_tok_n = int(cand_rec.get("output_tokens") or len(cand_ids) or len(cw))
    rep_ref = repetition_4gram_rate(ref_ans)
    rep_cand = repetition_4gram_rate(cand_ans)

    return {
        "exact_text_match": exact_text,
        "exact_token_match": exact_tokens,
        "exact_prefix_tokens": int(first_diff),
        "exact_prefix_ratio": round(float(prefix_ratio), 4),
        "char_similarity": round(float(char_sim), 4),
        "rouge_l_f1": round(float(rouge_l), 4),
        "token_jaccard": round(float(jaccard), 4),
        "extracted_answer_match": ext_match,
        "length_ratio": round(float(cand_tok_n / max(ref_tok_n, 1)), 4),
        "length_delta_tokens": int(cand_tok_n - ref_tok_n),
        "repetition_rate_cand": round(float(rep_cand), 4),
        "repetition_delta": round(float(rep_cand - rep_ref), 4),
    }


def paired_binary_comparison(
    ref_pass: list[bool] | np.ndarray,
    cand_pass: list[bool] | np.ndarray,
    *,
    non_inferiority_margin: float = -0.02,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact McNemar test + paired bootstrap non-inferiority on paired binary outcomes."""
    r = np.asarray(ref_pass, dtype=np.int8)
    c = np.asarray(cand_pass, dtype=np.int8)
    n = int(r.size)
    if n == 0 or c.size != n:
        raise ValueError(f"Mismatched or empty paired arrays: ref={r.size}, cand={c.size}")

    n11 = int(np.sum((r == 1) & (c == 1)))
    n10 = int(np.sum((r == 1) & (c == 0)))  # regressions: ref passed, cand failed
    n01 = int(np.sum((r == 0) & (c == 1)))  # improvements: ref failed, cand passed
    n00 = int(np.sum((r == 0) & (c == 0)))

    ref_rate = float(np.mean(r))
    cand_rate = float(np.mean(c))
    delta = cand_rate - ref_rate

    discordant = n10 + n01
    if discordant == 0:
        p_two = 1.0
        p_deg = 1.0
    else:
        p_two = float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
        p_deg = float(binomtest(n10, discordant, 0.5, alternative="greater").pvalue)

    if n10 == 0 and n01 == 0:
        ci95_low, ci95_high = 0.0, 0.0
        ci90_low, ci90_high = 0.0, 0.0
    else:
        diffs = (c - r).astype(np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_deltas = diffs[idx].mean(axis=1)
        ci95_low, ci95_high = [float(x) for x in np.percentile(boot_deltas, [2.5, 97.5])]
        ci90_low, ci90_high = [float(x) for x in np.percentile(boot_deltas, [5.0, 95.0])]

    if n10 == 0 and n01 == 0:
        verdict = "EXACT_EQUIVALENT"
    elif delta < 0.0 and p_deg < 0.05 and (ci95_high < 0.0 or delta <= non_inferiority_margin):
        verdict = "FAIL_DEGRADATION"
    elif ci90_low >= non_inferiority_margin and not (ci95_high < 0.0 and p_two < 0.05):
        verdict = "PASS_NON_INFERIOR"
    elif delta < non_inferiority_margin and ci95_high < 0.0:
        verdict = "FAIL_DEGRADATION"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "n": n,
        "ref_pass_count": int(np.sum(r)),
        "cand_pass_count": int(np.sum(c)),
        "ref_rate": round(ref_rate, 6),
        "cand_rate": round(cand_rate, 6),
        "delta": round(delta, 6),
        "n11_both_pass": n11,
        "n10_regressed": n10,
        "n01_improved": n01,
        "n00_both_fail": n00,
        "mcnemar_p_two_sided": round(p_two, 6),
        "mcnemar_p_degradation": round(p_deg, 6),
        "ci95_low": round(ci95_low, 6),
        "ci95_high": round(ci95_high, 6),
        "ci90_low": round(ci90_low, 6),
        "ci90_high": round(ci90_high, 6),
        "non_inferiority_margin": non_inferiority_margin,
        "verdict": verdict,
    }


def paired_continuous_comparison(
    ref_vals: list[float] | np.ndarray,
    cand_vals: list[float] | np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired mean difference, SE, z-stat, and 95% bootstrap CI for continuous metrics."""
    r = np.asarray(ref_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    n = int(r.size)
    if n == 0 or c.size != n:
        raise ValueError(f"Mismatched or empty paired arrays: ref={r.size}, cand={c.size}")

    diffs = c - r
    ref_mean = float(np.mean(r))
    cand_mean = float(np.mean(c))
    delta_mean = float(np.mean(diffs))
    if n > 1:
        se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    else:
        se = 0.0
    z_stat = (delta_mean / se) if se > 1e-12 else (0.0 if abs(delta_mean) <= 1e-12 else math.copysign(999.0, delta_mean))

    if np.allclose(diffs, diffs[0]):
        ci95_low = ci95_high = delta_mean
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_deltas = diffs[idx].mean(axis=1)
        ci95_low, ci95_high = [float(x) for x in np.percentile(boot_deltas, [2.5, 97.5])]

    return {
        "n": n,
        "ref_mean": round(ref_mean, 6),
        "cand_mean": round(cand_mean, 6),
        "delta_mean": round(delta_mean, 6),
        "se": round(se, 6),
        "z_stat": round(z_stat, 4),
        "ci95_low": round(ci95_low, 6),
        "ci95_high": round(ci95_high, 6),
    }


def _np_log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True))


def compare_logit_arrays(
    ref_np: np.ndarray,
    cand_np: np.ndarray,
    next_ids: list[int] | np.ndarray,
    *,
    near_tie_delta: float = 0.25,
) -> dict[str, Any]:
    """Compute exact CPU float32 full-vocab KL(P_ref || P_cand), PPL delta, and margin shifts."""
    ref_f = np.asarray(ref_np, dtype=np.float32)
    cand_f = np.asarray(cand_np, dtype=np.float32)
    L = int(ref_f.shape[0])
    if L == 0 or cand_f.shape != ref_f.shape:
        raise ValueError(f"Invalid logit shapes: ref={ref_f.shape}, cand={cand_f.shape}")

    ref_lp = _np_log_softmax(ref_f)
    cand_lp = _np_log_softmax(cand_f)
    ref_p = np.exp(ref_lp)
    kl = np.maximum(np.sum(ref_p * (ref_lp - cand_lp), axis=-1), 0.0)

    nxt = np.asarray(next_ids[:L], dtype=np.int64)
    idx = np.arange(L)
    ref_nll = -ref_lp[idx, nxt]
    cand_nll = -cand_lp[idx, nxt]

    diff = cand_f - ref_f
    rmse = float(np.mean(np.sqrt(np.mean(diff * diff, axis=-1))))

    ref_t1 = np.argmax(ref_f, axis=-1)
    cand_t1 = np.argmax(cand_f, axis=-1)
    mismatch_mask = ref_t1 != cand_t1
    margins = np.where(mismatch_mask, ref_f[idx, ref_t1] - ref_f[idx, cand_t1], 0.0)
    m_list = [float(margins[i]) for i in range(L) if mismatch_mask[i]]

    # Top-5 overlap using argpartition (O(V) per row)
    k5 = min(5, ref_f.shape[-1])
    ref_t5 = np.argpartition(-ref_f, k5 - 1, axis=-1)[:, :k5]
    cand_t5 = np.argpartition(-cand_f, k5 - 1, axis=-1)[:, :k5]
    top5_ov = sum(len(set(a.tolist()) & set(b.tolist())) / k5 for a, b in zip(ref_t5, cand_t5)) / max(L, 1)

    ref_nll_mean = float(np.mean(ref_nll))
    cand_nll_mean = float(np.mean(cand_nll))
    delta_nll = cand_nll_mean - ref_nll_mean
    rel_ppl_pct = (math.exp(min(max(delta_nll, -20.0), 20.0)) - 1.0) * 100.0

    return {
        "positions": L,
        "kl_mean": float(np.mean(kl)),
        "kl_p95": float(np.percentile(kl, 95)),
        "kl_p99": float(np.percentile(kl, 99)),
        "kl_max": float(np.max(kl)),
        "ref_nll": ref_nll_mean,
        "cand_nll": cand_nll_mean,
        "delta_nll": delta_nll,
        "rel_ppl_delta_pct": rel_ppl_pct,
        "logit_rmse": rmse,
        "top1_agree_rate": 1.0 - (len(m_list) / max(L, 1)),
        "top1_mismatches": len(m_list),
        "near_tie_mismatches": sum(1 for m in m_list if m <= near_tie_delta),
        "large_margin_mismatches": sum(1 for m in m_list if m > 2.0 * near_tie_delta),
        "max_disagree_margin": max(m_list, default=0.0),
        "top5_overlap": float(top5_ov),
        "kl_sum": float(np.sum(kl)),
        "ref_nll_sum": float(np.sum(ref_nll)),
        "cand_nll_sum": float(np.sum(cand_nll)),
        "top5_sum": float(top5_ov * L),
        "rmse_sum": float(rmse * L),
    }
