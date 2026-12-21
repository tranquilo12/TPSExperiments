"""Comparative statistical analyzer and Edward-Tufte HTML/Markdown/JSON reporter."""

from __future__ import annotations

import html
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .arms import ARMS
from .metrics import (
    compute_response_diff,
    paired_binary_comparison,
    paired_continuous_comparison,
)


def _load_arm_records(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    arms_root = run_dir / "arms"
    out: dict[str, list[dict[str, Any]]] = {}
    if not arms_root.is_dir():
        return out
    for adir in sorted(arms_root.iterdir()):
        if not adir.is_dir():
            continue
        rfile = adir / "responses.jsonl"
        if not rfile.is_file():
            continue
        recs: list[dict[str, Any]] = []
        with rfile.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
        if recs:
            out[adir.name] = recs
    return out


def _load_kl_by_arm(run_dir: Path) -> dict[str, Any]:
    arms_root = run_dir / "arms"
    out: dict[str, Any] = {}
    if not arms_root.is_dir():
        return out
    for adir in sorted(arms_root.iterdir()):
        kfile = adir / "kl_metrics.json"
        if kfile.is_file():
            out[adir.name] = json.loads(kfile.read_text(encoding="utf-8"))
    return out


def _load_oracle_lookup(run_dir: Path) -> dict[tuple[str, str, float, int], dict[str, Any]]:
    ofile = run_dir / "oracle_scores.json"
    if not ofile.is_file():
        return {}
    raw = json.loads(ofile.read_text(encoding="utf-8"))
    scores = raw.get("scores", {})
    lookup: dict[tuple[str, str, float, int], dict[str, Any]] = {}
    for ent in raw.get("entries", []):
        key = (
            str(ent["arm_id"]),
            str(ent["item_id"]),
            float(ent["temperature"]),
            int(ent["seed"]),
        )
        sc = scores.get(ent["score_key"])
        if sc:
            lookup[key] = {**sc, "oracle_exact_ids": bool(ent.get("oracle_exact_ids", True))}
    return lookup


def _index_records(recs: list[dict[str, Any]]) -> dict[tuple[str, float, int], dict[str, Any]]:
    return {
        (str(r["item_id"]), float(r["temperature"]), int(r["seed"])): r
        for r in recs
    }


def _arm_sort_key(arm_id: str) -> tuple[int, str]:
    spec = ARMS.get(arm_id)
    return (spec.stage_order if spec else 999, arm_id)


def analyze_run(run_dir: Path, *, ref_arm: str = "stock_mlx_bf16") -> dict[str, Any]:
    """Compute paired quality, response-diff, KL, Stock Oracle, and throughput comparisons."""
    records_by_arm = _load_arm_records(run_dir)
    if not records_by_arm:
        raise ValueError(f"No arm response JSONL files found under {run_dir / 'arms'}")

    if ref_arm not in records_by_arm:
        ref_arm = sorted(records_by_arm.keys(), key=_arm_sort_key)[0]

    kl_by_arm = _load_kl_by_arm(run_dir)
    oracle_lookup = _load_oracle_lookup(run_dir)

    ordered_arms = sorted(records_by_arm.keys(), key=_arm_sort_key)
    ref_indexed = _index_records(records_by_arm[ref_arm])

    # Determine starting GGUF baseline for end-to-end speedup comparison if present
    start_gguf_id = next(
        (aid for aid in ordered_arms if aid.startswith("gguf_b12629")), None
    )

    arm_summaries: dict[str, Any] = {}
    all_datasets: set[str] = set()
    for recs in records_by_arm.values():
        for r in recs:
            all_datasets.add(str(r["dataset"]))
    dataset_list = sorted(all_datasets)

    ref_t0_tps = None
    start_gguf_t0_tps = None

    # Pre-pass for throughput baselines
    for aid in ordered_arms:
        t0_recs = [r for r in records_by_arm[aid] if float(r["temperature"]) <= 0.0]
        if t0_recs:
            m = statistics.mean(float(r.get("decode_tps", 0.0)) for r in t0_recs)
            if aid == ref_arm:
                ref_t0_tps = m
            if aid == start_gguf_id:
                start_gguf_t0_tps = m

    for aid in ordered_arms:
        spec = ARMS.get(aid)
        cand_recs = records_by_arm[aid]
        cand_indexed = _index_records(cand_recs)

        t0_keys = sorted(
            k for k in cand_indexed.keys() if k in ref_indexed and k[1] <= 0.0
        )
        t1_keys = sorted(
            k for k in cand_indexed.keys() if k in ref_indexed and k[1] > 0.0
        )
        eval_keys = t0_keys if t0_keys else sorted(k for k in cand_indexed.keys() if k in ref_indexed)

        ref_pass = [bool(ref_indexed[k]["grade"]["passed"]) for k in eval_keys]
        cand_pass = [bool(cand_indexed[k]["grade"]["passed"]) for k in eval_keys]
        overall_bin = (
            paired_binary_comparison(ref_pass, cand_pass)
            if aid != ref_arm
            else {
                "n": len(eval_keys),
                "ref_pass_count": sum(ref_pass),
                "cand_pass_count": sum(cand_pass),
                "ref_rate": round(sum(ref_pass) / max(len(eval_keys), 1), 6),
                "cand_rate": round(sum(cand_pass) / max(len(eval_keys), 1), 6),
                "delta": 0.0,
                "n11_both_pass": sum(ref_pass),
                "n10_regressed": 0,
                "n01_improved": 0,
                "n00_both_fail": len(eval_keys) - sum(ref_pass),
                "mcnemar_p_two_sided": 1.0,
                "mcnemar_p_degradation": 1.0,
                "ci95_low": 0.0,
                "ci95_high": 0.0,
                "ci90_low": 0.0,
                "ci90_high": 0.0,
                "non_inferiority_margin": -0.02,
                "verdict": "REFERENCE",
            }
        )

        # Per-dataset stats & continuous score deltas
        by_dataset: dict[str, Any] = {}
        for ds in dataset_list:
            ds_keys = [k for k in eval_keys if cand_indexed[k]["dataset"] == ds]
            if not ds_keys:
                continue
            r_p = [bool(ref_indexed[k]["grade"]["passed"]) for k in ds_keys]
            c_p = [bool(cand_indexed[k]["grade"]["passed"]) for k in ds_keys]
            r_s = [float(ref_indexed[k]["grade"]["score"]) for k in ds_keys]
            c_s = [float(cand_indexed[k]["grade"]["score"]) for k in ds_keys]
            bin_cmp = (
                paired_binary_comparison(r_p, c_p)
                if aid != ref_arm
                else {
                    "n": len(ds_keys),
                    "ref_rate": round(sum(r_p) / len(ds_keys), 6),
                    "cand_rate": round(sum(c_p) / len(ds_keys), 6),
                    "delta": 0.0,
                    "n10_regressed": 0,
                    "n01_improved": 0,
                    "mcnemar_p_two_sided": 1.0,
                    "ci95_low": 0.0,
                    "ci95_high": 0.0,
                    "verdict": "REFERENCE",
                }
            )
            cont_cmp = paired_continuous_comparison(r_s, c_s)
            by_dataset[ds] = {
                **bin_cmp,
                "ref_score_mean": cont_cmp["ref_mean"],
                "cand_score_mean": cont_cmp["cand_mean"],
                "score_delta_mean": cont_cmp["delta_mean"],
            }

        # Response differences & regression list
        diffs: list[dict[str, Any]] = []
        regressions: list[dict[str, Any]] = []
        improvements: list[dict[str, Any]] = []
        for k in eval_keys:
            rr = ref_indexed[k]
            cr = cand_indexed[k]
            d = compute_response_diff(rr, cr)
            diffs.append(d)
            rp = bool(rr["grade"]["passed"])
            cp = bool(cr["grade"]["passed"])
            if rp and not cp:
                regressions.append(
                    {
                        "item_id": rr["item_id"],
                        "dataset": rr["dataset"],
                        "ref_extracted": rr["grade"].get("extracted"),
                        "cand_extracted": cr["grade"].get("extracted"),
                        "cand_detail": cr["grade"].get("detail"),
                        "char_similarity": d["char_similarity"],
                        "rouge_l_f1": d["rouge_l_f1"],
                        "exact_prefix_tokens": d["exact_prefix_tokens"],
                    }
                )
            elif not rp and cp:
                improvements.append(
                    {
                        "item_id": rr["item_id"],
                        "dataset": rr["dataset"],
                        "ref_detail": rr["grade"].get("detail"),
                        "cand_extracted": cr["grade"].get("extracted"),
                    }
                )

        n_diff = max(len(diffs), 1)
        diff_summary = {
            "n": len(diffs),
            "exact_text_match_rate": round(sum(1 for d in diffs if d["exact_text_match"]) / n_diff, 4),
            "exact_token_match_rate": round(sum(1 for d in diffs if d["exact_token_match"]) / n_diff, 4),
            "extracted_answer_match_rate": round(
                sum(1 for d in diffs if d["extracted_answer_match"]) / n_diff, 4
            ),
            "mean_prefix_match_ratio": round(sum(d["exact_prefix_ratio"] for d in diffs) / n_diff, 4),
            "mean_char_similarity": round(sum(d["char_similarity"] for d in diffs) / n_diff, 4),
            "mean_rouge_l_f1": round(sum(d["rouge_l_f1"] for d in diffs) / n_diff, 4),
            "mean_token_jaccard": round(sum(d["token_jaccard"] for d in diffs) / n_diff, 4),
            "mean_length_ratio": round(sum(d["length_ratio"] for d in diffs) / n_diff, 4),
            "mean_repetition_rate": round(sum(d["repetition_rate_cand"] for d in diffs) / n_diff, 4),
        }

        # Throughput summary (T=0 and T=1)
        t0_all = [r for r in cand_recs if float(r["temperature"]) <= 0.0]
        t1_all = [r for r in cand_recs if float(r["temperature"]) > 0.0]
        t0_tps = statistics.mean(float(r.get("decode_tps", 0.0)) for r in t0_all) if t0_all else 0.0
        t0_acc = statistics.mean(float(r.get("mean_accept_len", 1.0)) for r in t0_all) if t0_all else 1.0
        t1_tps = statistics.mean(float(r.get("decode_tps", 0.0)) for r in t1_all) if t1_all else None
        t1_acc = statistics.mean(float(r.get("mean_accept_len", 1.0)) for r in t1_all) if t1_all else None
        throughput = {
            "t0_mean_decode_tps": round(t0_tps, 2),
            "t0_mean_accept_len": round(t0_acc, 3),
            "t1_mean_decode_tps": round(t1_tps, 2) if t1_tps is not None else None,
            "t1_mean_accept_len": round(t1_acc, 3) if t1_acc is not None else None,
            "speedup_vs_stock": round(t0_tps / ref_t0_tps, 2) if (ref_t0_tps and t0_tps) else None,
            "speedup_vs_start_gguf": round(t0_tps / start_gguf_t0_tps, 2) if (start_gguf_t0_tps and t0_tps) else None,
        }

        # Stock Oracle summary by temperature
        oracle_summary: dict[str, Any] = {}
        for t_label, key_list in (("t0", t0_keys), ("t1", t1_keys)):
            paired_ref_nll: list[float] = []
            paired_cand_nll: list[float] = []
            tot_tok = 0
            tot_disagree = 0
            tot_near = 0
            tot_large = 0
            max_gap = 0.0
            for k in key_list:
                o_ref = oracle_lookup.get((ref_arm, k[0], k[1], k[2]))
                o_cand = oracle_lookup.get((aid, k[0], k[1], k[2]))
                if o_cand:
                    tot_tok += int(o_cand["tokens"])
                    tot_disagree += int(o_cand["disagreements"])
                    tot_near += int(o_cand["near_tie_count"])
                    tot_large += int(o_cand["large_margin_count"])
                    max_gap = max(max_gap, float(o_cand["max_gap"]))
                if o_ref and o_cand:
                    paired_ref_nll.append(float(o_ref["mean_nll"]))
                    paired_cand_nll.append(float(o_cand["mean_nll"]))
            if paired_cand_nll:
                cont = paired_continuous_comparison(paired_ref_nll, paired_cand_nll)
                oracle_summary[t_label] = {
                    **cont,
                    "total_tokens": tot_tok,
                    "disagreements": tot_disagree,
                    "near_tie_count": tot_near,
                    "large_margin_count": tot_large,
                    "max_gap": round(max_gap, 5),
                }

        # T=1.0 accuracy if available
        t1_summary = None
        if t1_keys:
            r_p1 = [bool(ref_indexed[k]["grade"]["passed"]) for k in t1_keys]
            c_p1 = [bool(cand_indexed[k]["grade"]["passed"]) for k in t1_keys]
            t1_summary = (
                paired_binary_comparison(r_p1, c_p1)
                if aid != ref_arm
                else {"n": len(t1_keys), "cand_rate": round(sum(c_p1) / len(t1_keys), 6), "delta": 0.0, "verdict": "REFERENCE"}
            )

        arm_summaries[aid] = {
            "arm_id": aid,
            "stage_order": spec.stage_order if spec else 999,
            "phase": spec.phase if spec else "Other",
            "label": spec.label if spec else aid,
            "backend": spec.backend if spec else "unknown",
            "expected_lossless": spec.expected_lossless if spec else False,
            "overall_t0": overall_bin,
            "overall_t1": t1_summary,
            "by_dataset": by_dataset,
            "response_diff": diff_summary,
            "throughput": throughput,
            "kl": kl_by_arm.get(aid),
            "oracle": oracle_summary,
            "regressions": regressions,
            "improvements": improvements,
        }

    return {
        "run_dir": str(run_dir),
        "ref_arm": ref_arm,
        "datasets": dataset_list,
        "arms_order": ordered_arms,
        "arms": arm_summaries,
    }


def _fmt_pct(val: float | None, *, signed: bool = False, pp: bool = False) -> str:
    if val is None:
        return "—"
    v = val * 100.0
    unit = " pp" if pp else "%"
    if signed:
        return f"{v:+.1f}{unit}"
    return f"{v:.1f}{unit}"


def render_markdown(summary: dict[str, Any]) -> str:
    """Format comparative QA summary as publication-ready Markdown."""
    ref_arm = summary["ref_arm"]
    lines = [
        "# Inkling-2-Mini Prompt/Response QA & Quality Regression Report",
        "",
        f"- **Reference Anchor:** `{ref_arm}`",
        f"- **Run Directory:** `{summary['run_dir']}`",
        "",
        "## End-to-End Optimization Ladder Summary (`T=0.0`)",
        "",
        "| Stage | Arm | Decode tok/s | vs Stock | Pass@1 | Paired Δ (95% CI) | McNemar p | Exact Text | ROUGE-L | KL (`M=8`) | Verdict |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for aid in summary["arms_order"]:
        a = summary["arms"][aid]
        ov = a["overall_t0"]
        tp = a["throughput"]
        df = a["response_diff"]
        kl_m8 = ((a.get("kl") or {}).get("by_width") or {}).get("M=8")
        kl_str = f"{kl_m8['kl_mean']:.5f}" if kl_m8 else "—"
        sp_str = f"{tp['speedup_vs_stock']:.2f}×" if tp["speedup_vs_stock"] else "—"
        ci_str = (
            f"{ov['delta']*100:+.1f} [{ov['ci95_low']*100:+.1f}, {ov['ci95_high']*100:+.1f}]"
            if aid != ref_arm
            else "0.0 (ref)"
        )
        p_str = f"{ov['mcnemar_p_two_sided']:.4f}" if aid != ref_arm else "—"
        lines.append(
            f"| {a['stage_order']:02d} | `{aid}` | {tp['t0_mean_decode_tps']:.1f} | {sp_str} | "
            f"{ov['cand_rate']*100:.1f}% ({ov['cand_pass_count']}/{ov['n']}) | {ci_str} | {p_str} | "
            f"{df['exact_text_match_rate']*100:.1f}% | {df['mean_rouge_l_f1']:.3f} | {kl_str} | "
            f"**{ov['verdict']}** |"
        )

    lines.extend(["", "## Per-Dataset Accuracy (`Pass@1`)", ""])
    ds_cols = summary["datasets"]
    lines.append("| Arm | " + " | ".join(ds_cols) + " |")
    lines.append("| :--- | " + " | ".join(["---:"] * len(ds_cols)) + " |")
    for aid in summary["arms_order"]:
        a = summary["arms"][aid]
        cells = []
        for ds in ds_cols:
            d = a["by_dataset"].get(ds)
            cells.append(f"{d['cand_rate']*100:.1f}%" if d else "—")
        lines.append(f"| `{aid}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Regressions vs Reference (`N10`: Ref Passed, Candidate Failed)", ""])
    any_reg = False
    for aid in summary["arms_order"]:
        regs = summary["arms"][aid]["regressions"]
        if not regs:
            continue
        any_reg = True
        lines.append(f"### `{aid}` ({len(regs)} regression(s))")
        for r in regs[:15]:
            lines.append(
                f"- `{r['item_id']}` ({r['dataset']}): ref={r['ref_extracted']!r}, "
                f"cand={r['cand_extracted']!r}, char_sim={r['char_similarity']:.3f} — {r['cand_detail']}"
            )
    if not any_reg:
        lines.append("Zero regressions observed across all candidate arms.")
    lines.append("")
    return "\n".join(lines)


def _choose_focal_arm(summary: dict[str, Any]) -> str:
    if "turbo_v3" in summary["arms"]:
        return "turbo_v3"
    lossless = [
        aid for aid in summary["arms_order"]
        if summary["arms"][aid]["expected_lossless"] and aid != summary["ref_arm"]
    ]
    return lossless[-1] if lossless else summary["arms_order"][-1]


def _svg_pareto_frontier(summary: dict[str, Any], focal_arm: str) -> str:
    """SVG 1: Speed vs Overall Quality Pareto Frontier with 95% bootstrap error bars."""
    w, h = 760, 290
    ml, mr, mt, mb = 64, 140, 28, 44
    pw, ph = w - ml - mr, h - mt - mb

    arms = [summary["arms"][aid] for aid in summary["arms_order"]]
    tps_vals = [a["throughput"]["t0_mean_decode_tps"] for a in arms]
    max_tps = max(max(tps_vals, default=100.0) * 1.12, 60.0)
    rates = [a["overall_t0"]["cand_rate"] * 100.0 for a in arms]
    ref_rate = summary["arms"][summary["ref_arm"]]["overall_t0"]["cand_rate"] * 100.0
    ni_floor = max(0.0, ref_rate - 2.0)

    y_min = max(0.0, min(min(rates) - 8.0, ni_floor - 5.0))
    y_max = min(100.0, max(max(rates) + 6.0, ref_rate + 5.0))
    if y_max - y_min < 12.0:
        y_min = max(0.0, y_max - 15.0)

    def sx(tps: float) -> float:
        return ml + (tps / max_tps) * pw

    def sy(pct: float) -> float:
        return mt + (1.0 - (pct - y_min) / max(y_max - y_min, 1e-6)) * ph

    elems: list[str] = []
    # Hairline axes and reference rules
    elems.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" class="axis" />')
    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" class="axis" />')

    # Y ticks (3 ticks cleanly)
    for frac in (0.0, 0.5, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        elems.append(f'<line x1="{ml - 4}" y1="{yp:.1f}" x2="{ml + pw}" y2="{yp:.1f}" class="grid" />')
        elems.append(f'<text x="{ml - 8}" y="{yp + 3.5:.1f}" text-anchor="end" class="marg">{yv:.0f}%</text>')

    # X ticks
    step = 20 if max_tps <= 140 else 40
    xt = 0
    while xt <= max_tps:
        xp = sx(float(xt))
        elems.append(f'<line x1="{xp:.1f}" y1="{mt + ph}" x2="{xp:.1f}" y2="{mt + ph + 4}" class="axis" />')
        elems.append(f'<text x="{xp:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="marg">{xt}</text>')
        xt += step
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" class="marg">Mean Decode Throughput (tok/s, T=0.0)</text>'
    )

    # Reference & -2pp Non-Inferiority Floor hairlines
    yr = sy(ref_rate)
    yf = sy(ni_floor)
    elems.append(f'<line x1="{ml}" y1="{yr:.1f}" x2="{ml + pw}" y2="{yr:.1f}" class="refline" />')
    elems.append(f'<text x="{ml + pw + 6}" y="{yr + 3:.1f}" class="marg">Ref {ref_rate:.1f}%</text>')
    elems.append(f'<line x1="{ml}" y1="{yf:.1f}" x2="{ml + pw}" y2="{yf:.1f}" class="nifline" />')
    elems.append(f'<text x="{ml + pw + 6}" y="{yf + 3:.1f}" class="marg">−2.0 pp floor</text>')

    # Spine trajectory connecting expected_lossless progression
    spine_pts = [
        f"{sx(a['throughput']['t0_mean_decode_tps']):.1f},{sy(a['overall_t0']['cand_rate']*100):.1f}"
        for a in arms
        if a["expected_lossless"] or a["arm_id"].startswith("gguf_")
    ]
    if len(spine_pts) >= 2:
        elems.append(f'<polyline points="{" ".join(spine_pts)}" fill="none" class="spine" />')

    # Points + whiskers + direct inline labels (staggered vertically to avoid overlaps)
    for idx, a in enumerate(arms):
        aid = a["arm_id"]
        xp = sx(a["throughput"]["t0_mean_decode_tps"])
        pct = a["overall_t0"]["cand_rate"] * 100.0
        yp = sy(pct)
        is_focal = aid == focal_arm
        is_fail = a["overall_t0"]["verdict"] == "FAIL_DEGRADATION"

        # 95% CI whisker centered around candidate rate using half-width of paired CI
        ci_half = 0.5 * (a["overall_t0"]["ci95_high"] - a["overall_t0"]["ci95_low"]) * 100.0
        if ci_half > 0.05:
            y_lo = sy(max(y_min, pct - ci_half))
            y_hi = sy(min(y_max, pct + ci_half))
            elems.append(f'<line x1="{xp:.1f}" y1="{y_lo:.1f}" x2="{xp:.1f}" y2="{y_hi:.1f}" class="whisker" />')

        cls = "dot-focal" if is_focal else ("dot-fail" if is_fail else "dot")
        rad = 4.5 if is_focal else 3.2
        elems.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{rad}" class="{cls}" />')

        # Label key milestones directly inline without clutter
        dy = -8 if (idx % 2 == 0) else 13
        if is_focal or is_fail or aid in (summary["ref_arm"], "gguf_b12629_ud_q4km_ngram", "fused_bf16_dflash2", "turbo_cand_c_qvgo8"):
            short = aid.replace("gguf_", "").replace("turbo_cand_", "cand_").replace("_ud_q4km", "")
            lbl_cls = "lbl-focal" if is_focal else "marg"
            elems.append(f'<text x="{xp:.1f}" y="{yp + dy:.1f}" text-anchor="middle" class="{lbl_cls}">{html.escape(short)}</text>')

    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Throughput vs Quality Pareto Frontier" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block">\n'
        + "\n".join(elems)
        + "\n</svg>"
    )


def _svg_forest_plot(summary: dict[str, Any], focal_arm: str) -> str:
    """SVG 2: Forest plot of paired delta accuracy vs reference with 95% CIs."""
    ref_arm = summary["ref_arm"]
    rows = [summary["arms"][aid] for aid in summary["arms_order"] if aid != ref_arm]
    if not rows:
        return ""
    row_h = 22
    w = 760
    ml, mr, mt, mb = 210, 175, 24, 34
    ph = len(rows) * row_h
    h = mt + ph + mb
    pw = w - ml - mr

    lo_x = min(-12.0, min(r["overall_t0"]["ci95_low"] * 100.0 for r in rows) - 1.5)
    hi_x = max(5.0, max(r["overall_t0"]["ci95_high"] * 100.0 for r in rows) + 1.5)

    def sx(pp: float) -> float:
        return ml + ((pp - lo_x) / max(hi_x - lo_x, 1e-6)) * pw

    elems: list[str] = []
    x0 = sx(0.0)
    xni = sx(-2.0)
    elems.append(f'<line x1="{x0:.1f}" y1="{mt}" x2="{x0:.1f}" y2="{mt + ph}" class="refline" />')
    elems.append(f'<line x1="{xni:.1f}" y1="{mt}" x2="{xni:.1f}" y2="{mt + ph}" class="nifline" />')
    elems.append(f'<text x="{x0:.1f}" y="{mt - 7}" text-anchor="middle" class="marg">0 pp</text>')
    elems.append(f'<text x="{xni:.1f}" y="{mt - 7}" text-anchor="end" class="marg">−2 pp</text>')

    for idx, r in enumerate(rows):
        yc = mt + idx * row_h + row_h / 2
        ov = r["overall_t0"]
        aid = r["arm_id"]
        is_focal = aid == focal_arm
        is_fail = ov["verdict"] == "FAIL_DEGRADATION"

        elems.append(f'<line x1="{ml}" y1="{yc + row_h/2:.1f}" x2="{ml + pw}" y2="{yc + row_h/2:.1f}" class="grid" />')
        lbl_cls = "lbl-focal" if is_focal else "marg"
        elems.append(f'<text x="{ml - 8}" y="{yc + 3.5:.1f}" text-anchor="end" class="{lbl_cls}">{html.escape(aid)}</text>')

        x_lo = sx(ov["ci95_low"] * 100.0)
        x_hi = sx(ov["ci95_high"] * 100.0)
        x_pt = sx(ov["delta"] * 100.0)
        elems.append(f'<line x1="{x_lo:.1f}" y1="{yc:.1f}" x2="{x_hi:.1f}" y2="{yc:.1f}" class="whisker" />')
        d_cls = "dot-focal" if is_focal else ("dot-fail" if is_fail else "dot")
        elems.append(f'<circle cx="{x_pt:.1f}" cy="{yc:.1f}" r="{4.0 if is_focal else 3.0}" class="{d_cls}" />')

        stat_txt = f"{ov['delta']*100:+.1f} [{ov['ci95_low']*100:+.1f}, {ov['ci95_high']*100:+.1f}] · {ov['verdict']}"
        elems.append(f'<text x="{ml + pw + 8}" y="{yc + 3.5:.1f}" class="marg">{html.escape(stat_txt)}</text>')

    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 8}" text-anchor="middle" class="marg">Paired Accuracy Δ vs {html.escape(ref_arm)} (percentage points, 95% CI)</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Paired Accuracy Difference Forest Plot" '
        f'style="width:100%;max-width:{w}px;height:auto;display:block">\n'
        + "\n".join(elems)
        + "\n</svg>"
    )


def render_html(summary: dict[str, Any]) -> str:
    """Render an Edward-Tufte HTML report adhering strictly to monochrome + single-accent rules."""
    ref_arm = summary["ref_arm"]
    focal_arm = _choose_focal_arm(summary)
    svg_pareto = _svg_pareto_frontier(summary, focal_arm)
    svg_forest = _svg_forest_plot(summary, focal_arm)
    ds_cols = summary["datasets"]

    main_rows = []
    for aid in summary["arms_order"]:
        a = summary["arms"][aid]
        ov = a["overall_t0"]
        tp = a["throughput"]
        df = a["response_diff"]
        kl_m8 = ((a.get("kl") or {}).get("by_width") or {}).get("M=8")
        kl_str = f"{kl_m8['kl_mean']:.5f}" if kl_m8 else "—"
        or_t0 = (a.get("oracle") or {}).get("t0")
        nll_str = f"{or_t0['delta_mean']:+.4f}" if or_t0 else "—"
        sp_str = f"{tp['speedup_vs_stock']:.2f}×" if tp["speedup_vs_stock"] else "—"
        ci_str = (
            f"{ov['delta']*100:+.1f} [{ov['ci95_low']*100:+.1f}, {ov['ci95_high']*100:+.1f}]"
            if aid != ref_arm
            else "0.0 (ref)"
        )
        p_str = f"{ov['mcnemar_p_two_sided']:.4f}" if aid != ref_arm else "—"
        tr_cls = ' class="focal-row"' if aid == focal_arm else ""
        main_rows.append(
            f"<tr{tr_cls}>"
            f"<td>{a['stage_order']:02d}</td>"
            f"<td><code>{html.escape(aid)}</code></td>"
            f"<td class=\"num\">{tp['t0_mean_decode_tps']:.1f}</td>"
            f"<td class=\"num\">{sp_str}</td>"
            f"<td class=\"num\">{ov['cand_rate']*100:.1f}%</td>"
            f"<td class=\"num\">{ci_str}</td>"
            f"<td class=\"num\">{p_str}</td>"
            f"<td class=\"num\">{df['exact_text_match_rate']*100:.1f}%</td>"
            f"<td class=\"num\">{df['mean_rouge_l_f1']:.3f}</td>"
            f"<td class=\"num\">{kl_str}</td>"
            f"<td class=\"num\">{nll_str}</td>"
            f"<td>{html.escape(ov['verdict'])}</td>"
            "</tr>"
        )

    ds_headers = "".join(f'<th class="num">{html.escape(ds.replace("_", " "))}</th>' for ds in ds_cols)
    ds_rows = []
    for aid in summary["arms_order"]:
        a = summary["arms"][aid]
        cells = []
        for ds in ds_cols:
            d = a["by_dataset"].get(ds)
            if not d:
                cells.append('<td class="num">—</td>')
            else:
                delta_str = "" if aid == ref_arm else f" ({d['delta']*100:+.1f})"
                cells.append(f'<td class="num">{d["cand_rate"]*100:.1f}%{delta_str}</td>')
        tr_cls = ' class="focal-row"' if aid == focal_arm else ""
        ds_rows.append(f"<tr{tr_cls}><td><code>{html.escape(aid)}</code></td>{''.join(cells)}</tr>")

    reg_blocks = []
    for aid in summary["arms_order"]:
        regs = summary["arms"][aid]["regressions"]
        if not regs:
            continue
        items_li = "".join(
            f"<li><code>{html.escape(r['item_id'])}</code> ({html.escape(r['dataset'])}): "
            f"ref=<code>{html.escape(str(r['ref_extracted']))}</code>, "
            f"cand=<code>{html.escape(str(r['cand_extracted']))}</code>, "
            f"sim={r['char_similarity']:.3f} — {html.escape(str(r['cand_detail']))}</li>"
            for r in regs[:20]
        )
        reg_blocks.append(f"<h3><code>{html.escape(aid)}</code> ({len(regs)} regression(s))</h3><ul>{items_li}</ul>")
    reg_html = "".join(reg_blocks) if reg_blocks else "<p class=\"muted\">Zero regressions observed across all candidate arms.</p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Inkling-2-Mini QA &amp; Quality Regression Report</title>
<style>
  :root {{
    --paper: #faf9f6;
    --ink: #161616;
    --muted: #5a5856;
    --rule: #d8d4cc;
    --accent: #9b0f1b;
    --fail: #5a5856;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --paper: #141413;
      --ink: #ece9e2;
      --muted: #9b978f;
      --rule: #32302c;
      --accent: #df5b65;
      --fail: #9b978f;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 40px 28px 64px;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
    line-height: 1.55;
  }}
  main {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ font-size: 22px; font-weight: 600; margin: 0 0 6px; letter-spacing: -0.01em; }}
  h2 {{ font-size: 16px; font-weight: 600; margin: 34px 0 10px; padding-top: 14px; border-top: 1px solid var(--rule); }}
  h3 {{ font-size: 14px; font-weight: 600; margin: 18px 0 6px; }}
  p, li {{ margin: 0 0 8px; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 22px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: baseline; }}
  th {{ font-size: 12px; font-weight: 600; color: var(--muted); border-bottom: 1px solid var(--ink); }}
  td.num, th.num {{ text-align: right; }}
  tr.focal-row td {{ color: var(--accent); font-weight: 600; }}
  figure {{ margin: 16px 0 26px; }}
  figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .axis {{ stroke: var(--ink); stroke-width: 1; }}
  .grid {{ stroke: var(--rule); stroke-width: 1; }}
  .refline {{ stroke: var(--muted); stroke-width: 1; }}
  .nifline {{ stroke: var(--accent); stroke-width: 1; stroke-dasharray: 3,3; opacity: 0.7; }}
  .spine {{ stroke: var(--muted); stroke-width: 1.1; }}
  .whisker {{ stroke: var(--muted); stroke-width: 1; }}
  .dot {{ fill: var(--ink); }}
  .dot-fail {{ fill: var(--paper); stroke: var(--ink); stroke-width: 1.5; }}
  .dot-focal {{ fill: var(--accent); }}
  .marg {{ fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }}
  .lbl-focal {{ fill: var(--accent); font-size: 11px; font-weight: 600; }}
</style>
</head>
<body>
<main>
  <h1>Inkling-2-Mini Prompt/Response QA &amp; Quality Regression Report</h1>
  <p class="muted">Reference anchor: <code>{html.escape(ref_arm)}</code> · Focal production arm: <code>{html.escape(focal_arm)}</code> · Non-inferiority margin: −2.0 pp</p>

  <h2>1. End-to-End Optimization Ladder (<code>T=0.0</code>)</h2>
  <table>
    <thead>
      <tr>
        <th>Stage</th>
        <th>Arm</th>
        <th class="num">tok/s</th>
        <th class="num">Speedup</th>
        <th class="num">Pass@1</th>
        <th class="num">Paired Δ (95% CI)</th>
        <th class="num">McNemar p</th>
        <th class="num">Exact Text</th>
        <th class="num">ROUGE-L</th>
        <th class="num">KL (M=8)</th>
        <th class="num">Oracle ΔNLL</th>
        <th>Verdict</th>
      </tr>
    </thead>
    <tbody>
      {"".join(main_rows)}
    </tbody>
  </table>

  <figure>
    {svg_pareto}
    <figcaption>Figure 1. Mean decode throughput vs. overall Pass@1 with 95% bootstrap uncertainty. Filled focal point marks <code>{html.escape(focal_arm)}</code>; hollow rings denote statistically degraded configurations.</figcaption>
  </figure>

  <figure>
    {svg_forest}
    <figcaption>Figure 2. Paired Pass@1 difference against <code>{html.escape(ref_arm)}</code> with exact 95% paired bootstrap intervals and the −2.0 pp non-inferiority boundary.</figcaption>
  </figure>

  <h2>2. Per-Dataset Accuracy Breakdown</h2>
  <table>
    <thead>
      <tr>
        <th>Arm</th>
        {ds_headers}
      </tr>
    </thead>
    <tbody>
      {"".join(ds_rows)}
    </tbody>
  </table>

  <h2>3. Item-Level Regressions vs. Reference (N<sub>10</sub>)</h2>
  {reg_html}
</main>
</body>
</html>
"""


def analyze_and_render(run_dir: Path, *, ref_arm: str = "stock_mlx_bf16") -> tuple[Path, Path, Path]:
    """Analyze a completed run directory and write `report.json`, `report.md`, and `report.html`."""
    summary = analyze_run(run_dir, ref_arm=ref_arm)
    json_path = run_dir / "report.json"
    md_path = run_dir / "report.md"
    html_path = run_dir / "report.html"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    html_path.write_text(render_html(summary), encoding="utf-8")
    return json_path, md_path, html_path
