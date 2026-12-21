"""Experiment 19: Qwen4 stacked champion ablations, 512..32K scaling, and 4-tier QA."""

from __future__ import annotations

import argparse
from collections import defaultdict
import html
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Sequence
from xml.etree import ElementTree

import numpy as np

from tps_suite.adapters.base import SubprocessWorker
from tps_suite.adapters.qwen4_mlx import Qwen4MLXWorker
from tps_suite.core import (
    checkpoint_audit,
    comparison,
    gpu_guard,
    live_progress,
    progress,
    quality,
    results,
    runner,
    stats,
    telemetry,
)

ROOT = results.REPO_ROOT
HERE = Path(__file__).resolve().parents[1]
SUITE = ROOT / "bench/tps-suite"
EXP17_SCRIPTS = ROOT / "experiments/17-qwen4-dflash2-chain/scripts"
EXP17_SUMMARY = ROOT / "experiments/17-qwen4-dflash2-chain/runs/exp17_summary.json"
QA_ROOT = ROOT / "bench/qa-harness"
QA_SMOKE_MANIFEST = QA_ROOT / "manifests/smoke.jsonl"
QPY = Path.home() / ".local/share/qwen4-mlx/venv/bin/python"
GPU_TESTS = SUITE / "tests/qwen4_gpu"
ORACLE_CACHE_DIR = HERE / "runs/oracle-cache"

sys.path.insert(0, str(EXP17_SCRIPTS))
import run_exp17 as chain  # noqa: E402

ABLATION_MODES = (
    ("greedy", 0.0, 1.0, 0, 42),
    ("primary", 1.0, 0.95, 20, 42),
    ("primary", 1.0, 0.95, 20, 137),
)
PROBE1_WORKLOADS = ("short_code-512", "long_code-4096", "chat_prose-512")
PROBE2_WORKLOADS = ("long_code-4096", "long_code-16384", "chat_prose-512")
SCALING_CONTEXTS = (512, 4096, 8192, 16384, 32768)
HYGIENE_CONTEXTS = (16384, 32768)
SCALING_MODES = (
    ("greedy", 0.0, 1.0, 0, 42),
    ("primary", 1.0, 0.95, 20, 42),
)


# --------------------------------------------------------------------------- pure stats & grading


def exact_mcnemar(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict[str, object]:
    """Pure-stdlib exact paired McNemar binomial test (zero scipy dependency)."""
    if len(a_pass) != len(b_pass) or not a_pass:
        raise ValueError("exact_mcnemar requires non-empty equal-length sequences")
    both_pass = a_only = b_only = both_fail = 0
    for a, b in zip(a_pass, b_pass, strict=True):
        if a and b:
            both_pass += 1
        elif a and not b:
            a_only += 1
        elif not a and b:
            b_only += 1
        else:
            both_fail += 1
    n = a_only + b_only
    if n == 0:
        p_two = 1.0
        p_deg = 1.0
    else:
        denom = float(1 << n)
        p_deg = sum(math.comb(n, k) for k in range(a_only, n + 1)) / denom
        tail = min(a_only, b_only)
        p_two = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, tail + 1)) / denom)
    return {
        "n_total": len(a_pass),
        "both_pass": both_pass,
        "a_only": a_only,
        "b_only": b_only,
        "both_fail": both_fail,
        "discordant": n,
        "p_two_sided": float(p_two),
        "p_degrade_one_sided": float(p_deg),
    }


def paired_bootstrap_pass_delta(
    a_pass: Sequence[bool],
    b_pass: Sequence[bool],
    *,
    n_boot: int = 10000,
    seed: int = 20261207,
) -> dict[str, object]:
    """Deterministic paired bootstrap 95% CI on mean(b) - mean(a)."""
    if len(a_pass) != len(b_pass) or not a_pass:
        raise ValueError("paired_bootstrap_pass_delta requires non-empty equal-length sequences")
    a_arr = np.asarray([1.0 if x else 0.0 for x in a_pass], dtype=np.float64)
    b_arr = np.asarray([1.0 if x else 0.0 for x in b_pass], dtype=np.float64)
    diff = b_arr - a_arr
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_boot, dtype=np.float64)
    step = 1000
    for start in range(0, n_boot, step):
        end = min(start + step, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)
    lo, hi = (float(x) for x in np.quantile(boot_means, [0.025, 0.975]))
    delta = float(diff.mean())
    return {
        "n": n,
        "a_pass_count": int(a_arr.sum()),
        "b_pass_count": int(b_arr.sum()),
        "a_rate": float(a_arr.mean()),
        "b_rate": float(b_arr.mean()),
        "delta": delta,
        "delta_pp": 100.0 * delta,
        "ci95_low": lo,
        "ci95_high": hi,
        "ci95_low_pp": 100.0 * lo,
        "ci95_high_pp": 100.0 * hi,
        "n_boot": n_boot,
        "seed": seed,
        "non_inferior_m2pp": bool(lo >= -0.02),
    }


def _load_qa_graders():
    qa_str = str(QA_ROOT)
    if qa_str not in sys.path:
        sys.path.insert(0, qa_str)
    from inkling_qa import graders  # noqa: PLC0415

    return graders


def strip_qwen4_thinking(text: str, *, prompt_opened_think: bool = True) -> tuple[str, str]:
    """Strip Qwen4 `<think>...</think>` blocks, handling prompts that already open `<think>`."""
    graders = _load_qa_graders()
    raw = text or ""
    if prompt_opened_think and not raw.lstrip().startswith("<think>"):
        return graders.strip_thinking("<think>" + raw)
    return graders.strip_thinking(raw)


def champion_spec(drafter: str = "bf16", dcut: bool = False, m: int = 6) -> dict[str, object]:
    suffix = "-dcut" if dcut else ""
    return {
        "label": f"turbo-{drafter}-frspec-m{m}{suffix}",
        "stock": False,
        "drafter": drafter,
        "frspec": True,
        "m": m,
        "tap": "A",
        "turbo": True,
        "dcut": bool(dcut),
    }


def stock_spec() -> dict[str, object]:
    return {
        "label": "stock-m1",
        "stock": True,
        "drafter": None,
        "frspec": False,
        "m": 1,
        "tap": "A",
        "turbo": False,
        "dcut": False,
    }


def _latest_valid_run(stage: str, marker: str) -> Path | None:
    runs_dir = HERE / "runs"
    if not runs_dir.is_dir():
        return None
    candidates = sorted(runs_dir.glob(f"*-{stage}"), reverse=True)
    for d in candidates:
        gpath = d / "guard.json"
        mpath = d / marker
        if gpath.is_file() and mpath.is_file():
            g = results.read_json(gpath)
            if g.get("ok") is True and g.get("exit_code") == 0:
                return d
    return None


def _resolve_champion_cfg(args) -> dict[str, object]:
    drafter = getattr(args, "drafter", None)
    dcut = getattr(args, "dcut", None)
    if drafter is not None and dcut is not None:
        return {"drafter": drafter, "dcut": bool(dcut), "source": "cli"}
    abl_dir = _latest_valid_run("ablations", "champion_config.json")
    if abl_dir is not None:
        cfg = results.read_json(abl_dir / "champion_config.json")
        return {
            "drafter": drafter if drafter is not None else cfg["drafter"],
            "dcut": bool(dcut) if dcut is not None else bool(cfg["dcut"]),
            "source": str(abl_dir / "champion_config.json"),
        }
    return {
        "drafter": drafter if drafter is not None else "bf16",
        "dcut": bool(dcut) if dcut is not None else False,
        "source": "default",
    }


# --------------------------------------------------------------------------- preflight & entry tests


def preflight():
    doc, corpus = chain.inputs()
    if Path(doc["model"]) != checkpoint_audit.DEFAULT_MODEL_DIR:
        raise ValueError("Unexpected target checkpoint")
    prompts = comparison.prompts(doc["workloads"])
    if not QPY.is_file() or not telemetry.TELEMETRY_BINARY.is_file():
        raise RuntimeError("Missing worker Python or telemetry helper")
    if not checkpoint_audit.run_audit()["ok"]:
        raise RuntimeError("Checkpoint audit failed")
    errors = gpu_guard.repo_violations(gpu_guard.GuardDeps(), gpu_guard.EXPECTED_MLX_DSPARK_HEAD)
    if errors:
        raise RuntimeError(str(errors))
    return doc, prompts, corpus


def entry_tests(out: Path) -> dict[str, object]:
    xml = out / "parity.xml"
    command = [
        str(QPY),
        "-m",
        "pytest",
        "-q",
        str(GPU_TESTS),
        "--junitxml",
        str(xml),
        "-k",
        "not test_turbo_microbenchmark_report",
    ]
    with (out / "parity.log").open("w") as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    cases = ElementTree.parse(xml).findall(".//testcase") if xml.exists() else []
    bad = [
        c.attrib["name"]
        for c in cases
        if any(c.find(s) is not None for s in ("skipped", "failure", "error"))
    ]
    names = [c.attrib["name"] for c in cases]
    required = {
        "test_generate_spec_and_prefix_reuse_bit_exact",
        "test_frspec_shortlist_parity",
        "test_6bit_dequant_and_moe_union_parity",
        "test_hc_and_qmm8_parity",
        "test_gdn_qsa_and_drafter_parity",
        "test_turbo_40layer_parity_rollback_and_neg_controls",
    }
    missing = sorted(required - set(names))
    passed = rc == 0 and not bad and not missing
    payload = dict(
        passed=passed,
        command=command,
        returncode=rc,
        tests=names,
        failed_or_skipped=bad,
        missing=missing,
    )
    results.write_json_atomic(out / "parity.json", payload)
    if not passed:
        raise RuntimeError(f"Entry gate failed. See {out / 'parity.log'}")
    return payload


# --------------------------------------------------------------------------- measurement helper


def measure_block(
    worker,
    arm_a_spec,
    arm_b_spec,
    row,
    mode,
    temp,
    top_p,
    top_k,
    seed,
    warmed_arms,
    *,
    max_tokens=None,
    record=None,
    max_attempts=8,
    retry_cooldown_s: float = 20.0,
):
    drift = gpu_guard.repo_violations(gpu_guard.GuardDeps(), gpu_guard.EXPECTED_MLX_DSPARK_HEAD)
    if drift:
        raise RuntimeError("; ".join(drift))
    wk = chain.workload_key(row)
    tok_limit = comparison.budget(wk, max_tokens)
    base_options = dict(
        tokens=row["token_ids"],
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        max_tokens=tok_limit,
        reuse_prefix=True,
    )

    def _call_arm(spec, max_tok):
        return worker.generate(
            **dict(base_options, max_tokens=max_tok),
            stock=spec["stock"],
            turbo=spec["turbo"],
            drafter=spec["drafter"],
            frspec=spec["frspec"],
            tap=spec["tap"],
            m=spec["m"],
            dcut=bool(spec.get("dcut", False)),
            prefill_hygiene=bool(spec.get("prefill_hygiene", True)),
        )

    for spec in (arm_a_spec, arm_b_spec):
        wkey = (wk, spec["label"])
        if wkey not in warmed_arms:
            _call_arm(spec, min(16, tok_limit))
            warmed_arms.add(wkey)

    def _prepare_slot(spec):
        time.sleep(1.5)
        _call_arm(spec, min(16, tok_limit))

    def run_arm_a(_trial):
        _prepare_slot(arm_a_spec)
        run = _call_arm(arm_a_spec, tok_limit)
        return dict(run, tps=run["decode_tps"])

    def run_arm_b(_trial):
        _prepare_slot(arm_b_spec)
        run = _call_arm(arm_b_spec, tok_limit)
        return dict(run, tps=run["decode_tps"])

    runs = {}

    def on_rec(r):
        if "slot" in r:
            runs[r["slot"]] = r["result"]
        elif "block_attempt" in r:
            ba = r["block_attempt"]
            hw = ba.get("telemetry") or {}
            if record is not None:
                record(
                    "block_attempt",
                    pair=[arm_a_spec["label"], arm_b_spec["label"]],
                    workload=wk,
                    mode=mode,
                    seed=seed,
                    attempt=ba.get("attempt"),
                    valid=ba.get("valid"),
                    drift_pct=ba.get("drift_pct"),
                    b_drift_pct=ba.get("b_drift_pct"),
                    tps=ba.get("tps"),
                    reasons=ba.get("reasons"),
                    gpu_freq_mhz_min=hw.get("gpu_freq_mhz_min"),
                    gpu_freq_mhz_mean=hw.get("gpu_freq_mhz_mean"),
                )
            if (
                not ba.get("valid")
                and int(ba.get("attempt") or 0) < max_attempts
                and retry_cooldown_s > 0
            ):
                time.sleep(retry_cooldown_s)

    block = runner.run_block(
        run_arm_a,
        run_arm_b,
        shape=wk,
        temperature=temp,
        seed=seed,
        max_attempts=max_attempts,
        sampler_factory=telemetry.TelemetrySampler,
        on_record=on_rec,
    )
    if not block["valid"]:
        raise RuntimeError(f"Invalid block: {block['attempts'][-1]['reasons']}")
    hardware = block["attempts"][-1]["telemetry"]
    return dict(
        stage_pair=[arm_a_spec["label"], arm_b_spec["label"]],
        sampling=[mode, temp, top_p, top_k, seed],
        token_limit=tok_limit,
        attempts=len(block["attempts"]),
        b_drift_pct=block["b_drift_pct"],
        arm_a=arm_a_spec,
        arm_b=arm_b_spec,
        precision=arm_b_spec["drafter"],
        frspec=arm_b_spec["frspec"],
        m=arm_b_spec["m"],
        tap=arm_b_spec["tap"],
        workload=wk,
        mode=mode,
        seed=seed,
        runs=runs,
        telemetry=hardware,
        drift_pct=block["drift_pct"],
    )


def _summarize_probe(rows):
    a_vals = []
    b_vals = []
    by_wl = defaultdict(list)
    for row in rows:
        ax, bx = comparison.speeds(row)
        a_vals.append(ax)
        b_vals.append(bx)
        by_wl[row["workload"]].append((ax, bx))
    overall = stats.paired_ratio_stats(a_vals, b_vals)
    per_wl = {}
    for wk, pairs in sorted(by_wl.items()):
        xs, ys = zip(*pairs, strict=True)
        st = stats.paired_ratio_stats(xs, ys)
        per_wl[wk] = {
            **st,
            "a_mean_decode_tps": statistics.mean(xs),
            "b_mean_decode_tps": statistics.mean(ys),
        }
    return {
        "all": overall,
        "per_workload": per_wl,
        "a_pooled_decode_tps": statistics.mean(a_vals),
        "b_pooled_decode_tps": statistics.mean(b_vals),
    }


def _timed_call(fn):
    with telemetry.TelemetrySampler() as sampler:
        out = fn()
    return out, sampler.summary()


def _summarize_rounds(res: dict[str, object]) -> dict[str, float]:
    rds = res.get("rounds") or []
    emitted = [float(r["emitted_tokens"]) for r in rds if "emitted_tokens" in r]
    ver = [float(r["verify_ms"]) for r in rds if "verify_ms" in r]
    dft = [float(r["draft_ms"]) for r in rds if "draft_ms" in r]
    return {
        "rounds": len(rds),
        "mean_emitted_per_round": statistics.mean(emitted) if emitted else 0.0,
        "median_verify_ms": statistics.median(ver) if ver else 0.0,
        "median_draft_ms": statistics.median(dft) if dft else 0.0,
    }


# --------------------------------------------------------------------------- Tufte HTML builders


_TUFTE_HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, sans-serif); color: var(--foreground); font-size: 13px; line-height: 1.45; }}
  .wrap {{ padding: 4px 0 6px; }}
  h1 {{ font-size: 16px; font-weight: 600; margin: 0 0 2px; letter-spacing: -0.01em; }}
  .sub {{ font-size: 11px; color: var(--muted-foreground); margin: 0 0 12px; }}
  h2 {{ font-size: 13px; font-weight: 600; margin: 14px 0 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
  th {{ font-size: 11px; font-weight: 500; color: var(--muted-foreground); text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child {{ text-align: left; padding-left: 0; }}
  td {{ text-align: right; padding: 5px 6px; border-bottom: 1px solid var(--border); }}
  td:last-child, th:last-child {{ padding-right: 0; }}
  .accent {{ color: var(--accent); font-weight: 600; }}
  .muted {{ color: var(--muted-foreground); }}
  .foot {{ font-size: 11px; color: var(--muted-foreground); margin-top: 8px; padding-top: 6px; border-top: 1px solid var(--border); }}
  .scroll {{ overflow-x: auto; }}
  svg {{ display: block; width: 100%; height: auto; }}
</style>
</head>
<body>
<div class="wrap">
"""

_TUFTE_TAIL = "</div></body></html>\n"


def render_ablations_html(doc: dict[str, object]) -> str:
    parts = [
        _TUFTE_HEAD.format(title="Exp 19 ablations"),
        f"<h1>Stacked champion ablations · {html.escape(doc['champion']['label'])}</h1>",
        f"<p class=\"sub\">Counterbalanced A/B/B/A · drift limit 2.0% · 9 blocks per probe · {html.escape(doc['run_name'])}</p>",
    ]
    for title, key in (
        ("Probe 1 · 8-bit vs BF16 drafter (FR-Spec + Turbo)", "drafter_probe"),
        ("Probe 2 · DynamicCut vs fixed width 6", "dcut_probe"),
    ):
        probe = doc[key]
        st = probe["summary"]["all"]
        parts.append(
            f"<h2>{html.escape(title)} · <span class=\"accent\">{html.escape(probe['verdict'])}</span></h2>"
        )
        parts.append('<div class="scroll"><table><thead><tr>')
        parts.append(
            f"<th>Workload</th><th>{html.escape(probe['arm_a']['label'])}</th>"
            f"<th>{html.escape(probe['arm_b']['label'])}</th><th>Geo ratio</th><th>95% CI</th>"
            "</tr></thead><tbody>"
        )
        for wk, w in probe["summary"]["per_workload"].items():
            parts.append(
                f"<tr><td>{html.escape(wk)}</td>"
                f"<td>{w['a_mean_decode_tps']:.1f}</td>"
                f"<td>{w['b_mean_decode_tps']:.1f}</td>"
                f"<td class=\"accent\">{w['geo_mean_ratio']:.3f}×</td>"
                f"<td class=\"muted\">{w['ci95_low']:.3f}–{w['ci95_high']:.3f}</td></tr>"
            )
        parts.append(
            f"<tr><td><strong>Overall (n={st['n']})</strong></td>"
            f"<td><strong>{probe['summary']['a_pooled_decode_tps']:.1f}</strong></td>"
            f"<td><strong>{probe['summary']['b_pooled_decode_tps']:.1f}</strong></td>"
            f"<td class=\"accent\">{st['geo_mean_ratio']:.3f}×</td>"
            f"<td class=\"muted\">{st['ci95_low']:.3f}–{st['ci95_high']:.3f}</td></tr>"
        )
        parts.append("</tbody></table></div>")
    parts.append(
        "<p class=\"foot\">Promotion rule: keep candidate iff overall geometric mean ≥ 1.030× and 95% lower bound &gt; 1.000×. Units: decode tok/s.</p>"
    )
    parts.append(_TUFTE_TAIL)
    return "".join(parts)


def _svg_scaling_chart(rows_by_ctx: dict[int, dict[str, object]]) -> str:
    ctxs = sorted(rows_by_ctx)
    width, height = 700, 190
    pad_l, pad_r, pad_t, pad_b = 48, 72, 18, 28
    x_inset = 18
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    xs = [
        pad_l + x_inset + (i * (plot_w - 2 * x_inset) / max(1, len(ctxs) - 1))
        for i in range(len(ctxs))
    ]
    all_y = [
        rows_by_ctx[c][k]
        for c in ctxs
        for k in ("stock_decode_tps", "champ_decode_tps")
    ]
    y_max = max(100.0, math.ceil(max(all_y) / 20.0) * 20.0)

    def y_px(val: float) -> float:
        return pad_t + plot_h * (1.0 - val / y_max)

    lines = [
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Decode throughput scaling 512 to 32K">'
    ]
    for tick in range(0, int(y_max) + 1, max(20, int(y_max // 4))):
        yp = y_px(tick)
        lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="var(--border)" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="11">{tick}</text>'
        )
    for x, c in zip(xs, ctxs, strict=True):
        label = "512" if c == 512 else f"{c // 1024}K"
        lines.append(
            f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" fill="var(--muted-foreground)" font-size="11">{label}</text>'
        )
    for key, stroke, dash, lbl, dy in (
        ("stock_decode_tps", "var(--muted-foreground)", ' stroke-dasharray="3,3"', "stock-m1", 4),
        ("champ_decode_tps", "var(--accent)", "", "champion", 4),
    ):
        pts = " ".join(f"{x:.1f},{y_px(rows_by_ctx[c][key]):.1f}" for x, c in zip(xs, ctxs, strict=True))
        lines.append(
            f'<polyline fill="none" stroke="{stroke}" stroke-width="2"{dash} points="{pts}"/>'
        )
        for x, c in zip(xs, ctxs, strict=True):
            v = rows_by_ctx[c][key]
            yp = y_px(v)
            lines.append(f'<circle cx="{x:.1f}" cy="{yp:.1f}" r="3" fill="{stroke}"/>')
            lines.append(
                f'<text x="{x:.1f}" y="{yp - 7:.1f}" text-anchor="middle" fill="{stroke}" font-size="11">{v:.0f}</text>'
            )
        last_y = y_px(rows_by_ctx[ctxs[-1]][key]) + dy
        lines.append(
            f'<text x="{xs[-1] + 8:.1f}" y="{last_y:.1f}" text-anchor="start" fill="{stroke}" font-size="11">{lbl}</text>'
        )
    lines.append("</svg>")
    return "".join(lines)


def render_scaling_html(doc: dict[str, object]) -> str:
    summary_ctx = {}
    for c in SCALING_CONTEXTS:
        g_rows = [r for r in doc["scaling"] if r["context"] == c and r["mode"] == "primary"]
        if not g_rows:
            g_rows = [r for r in doc["scaling"] if r["context"] == c]
        summary_ctx[c] = {
            "stock_decode_tps": statistics.mean(r["stock"]["decode_tps"] for r in g_rows),
            "champ_decode_tps": statistics.mean(r["champion"]["decode_tps"] for r in g_rows),
            "stock_ttft_s": statistics.mean(r["stock"]["ttft_ms"] for r in g_rows) / 1000.0,
            "champ_ttft_s": statistics.mean(r["champion"]["ttft_ms"] for r in g_rows) / 1000.0,
            "champ_peak_gb": max(r["champion"]["gpu_in_use_gb_max"] for r in g_rows),
            "champ_e": statistics.mean(r["champion"]["mean_emitted_per_round"] for r in g_rows),
        }
    parts = [
        _TUFTE_HEAD.format(title="Exp 19 context scaling"),
        f"<h1>Context scaling · 512 to 32K ({html.escape(doc['champion']['label'])})</h1>",
        f"<p class=\"sub\">Mean primary (T = 1, seed 42) decode tok/s with prefill hygiene enabled · {html.escape(doc['run_name'])}</p>",
        _svg_scaling_chart(summary_ctx),
        "<h2>Prefill hygiene A/B (QSA step 4096 + tail-2047 tap trim)</h2>",
        '<div class="scroll"><table><thead><tr><th>Context</th><th>Legacy TTFT (s)</th><th>Hygiene TTFT (s)</th><th>Speedup</th><th>Legacy GB</th><th>Hygiene GB</th></tr></thead><tbody>',
    ]
    for h in doc["hygiene_ab"]:
        parts.append(
            f"<tr><td>{h['context'] // 1024}K</td>"
            f"<td>{h['legacy_ttft_ms'] / 1000.0:.2f}</td>"
            f"<td>{h['hygiene_ttft_ms'] / 1000.0:.2f}</td>"
            f"<td class=\"accent\">{h['ttft_speedup']:.3f}×</td>"
            f"<td class=\"muted\">{h['legacy_peak_gb']:.1f}</td>"
            f"<td class=\"muted\">{h['hygiene_peak_gb']:.1f}</td></tr>"
        )
    parts.append("</tbody></table></div>")
    parts.append("<h2>Decode &amp; TTFT scaling table (primary T = 1)</h2>")
    parts.append(
        '<div class="scroll"><table><thead><tr><th>Context</th><th>Stock TTFT (s)</th><th>Champ TTFT (s)</th><th>Stock tok/s</th><th>Champ tok/s</th><th>Ratio</th><th>Tok/rnd</th><th>Peak GB</th></tr></thead><tbody>'
    )
    for c in SCALING_CONTEXTS:
        s = summary_ctx[c]
        label = "512" if c == 512 else f"{c // 1024}K"
        parts.append(
            f"<tr><td>{label}</td>"
            f"<td>{s['stock_ttft_s']:.2f}</td>"
            f"<td>{s['champ_ttft_s']:.2f}</td>"
            f"<td>{s['stock_decode_tps']:.1f}</td>"
            f"<td>{s['champ_decode_tps']:.1f}</td>"
            f"<td class=\"accent\">{s['champ_decode_tps'] / s['stock_decode_tps']:.3f}×</td>"
            f"<td>{s['champ_e']:.2f}</td>"
            f"<td class=\"muted\">{s['champ_peak_gb']:.1f}</td></tr>"
        )
    parts.append("</tbody></table></div>")
    parts.append(_TUFTE_TAIL)
    return "".join(parts)


def render_quality_html(doc: dict[str, object]) -> str:
    t1 = doc["tier1"]["passed"]
    t2 = doc["tier2"]["passed"]
    t3 = doc["tier3"]["passed"]
    t4 = doc["tier4"]
    ov = t4["overall"]
    raw_ci_lo = ((doc["tier3"].get("paired_excess_nll") or {}).get("raw") or {}).get("ci_low")
    if raw_ci_lo is not None:
        t3_metric = "Primary NLL CI hi / raw(n=5) CI lo / max margin"
        t3_value = (
            f"{doc['tier3']['paired_excess_nll']['primary']['ci_high']:+.4f} / "
            f"{raw_ci_lo:+.4f} / {doc['tier3']['max_greedy_margin']:.3f}"
        )
    else:
        t3_metric = "Sampled NLL CI high / max margin"
        t3_value = (
            f"{doc['tier3']['paired_excess_nll']['primary']['ci_high']:+.4f} / "
            f"{doc['tier3']['max_greedy_margin']:.3f}"
        )
    parts = [
        _TUFTE_HEAD.format(title="Exp 19 4-tier quality"),
        f"<h1>4-tier quality contract · {html.escape(doc['champion']['label'])}</h1>",
        f"<p class=\"sub\">Overall: {'PASS' if doc['all_tiers_passed'] else 'FAIL'} · {html.escape(doc['run_name'])}</p>",
        '<div class="scroll"><table><thead><tr><th>Tier</th><th>Metric</th><th>Value</th><th>Verdict</th></tr></thead><tbody>',
        f"<tr><td>Tier 1</td><td>GPU parity suite</td><td>{len(doc['tier1']['tests'])} tests</td><td class=\"accent\">{'PASS' if t1 else 'FAIL'}</td></tr>",
        f"<tr><td>Tier 2</td><td>Pooled PPL Δ / excess KL</td><td>{doc['tier2']['pooled_rel_ppl_delta_pct']:+.3f}% / {doc['tier2']['pooled_excess_kl']:+.5f}</td><td class=\"accent\">{'PASS' if t2 else 'FAIL'}</td></tr>",
        f"<tr><td>Tier 3</td><td>{html.escape(t3_metric)}</td><td>{html.escape(t3_value)}</td><td class=\"accent\">{'PASS' if t3 else 'FAIL'}</td></tr>",
        f"<tr><td>Tier 4</td><td>QA smoke (n={ov['bootstrap']['n']})</td><td>{ov['bootstrap']['a_pass_count']}→{ov['bootstrap']['b_pass_count']} ({ov['bootstrap']['delta_pp']:+.1f} pp, p={ov['mcnemar']['p_two_sided']:.3f})</td><td class=\"accent\">{'PASS' if t4['passed'] else 'FAIL'}</td></tr>",
        "</tbody></table></div>",
        "<h2>Tier 4 breakdown by category (visible answers only)</h2>",
        '<div class="scroll"><table><thead><tr><th>Category</th><th>n</th><th>Stock</th><th>Champ</th><th>Δ pp</th><th>McNemar p</th></tr></thead><tbody>',
    ]
    for cat, item in sorted(t4["by_category"].items()):
        bs = item["bootstrap"]
        mc = item["mcnemar"]
        parts.append(
            f"<tr><td>{html.escape(cat)}</td><td>{bs['n']}</td>"
            f"<td>{bs['a_pass_count']}</td><td>{bs['b_pass_count']}</td>"
            f"<td>{bs['delta_pp']:+.1f}</td><td class=\"muted\">{mc['p_two_sided']:.3f}</td></tr>"
        )
    parts.append("</tbody></table></div>")
    vm = t4["visible_math"]
    raw_note = (
        " Tier 3 core (primary n=25 + greedy margins) passed; FAIL is solely from secondary raw (n=5) ci_low &gt; 0.05."
        if doc["tier3"].get("raw_null_consistent") is False
        else ""
    )
    parts.append(
        f"<p class=\"foot\">Visible math (reasoning_effort=low, 2048 cap): stock closed={vm['stock']['closed_think']}, "
        f"champ closed={vm['champion']['closed_think']}, answers match={vm['answers_match']}.{raw_note}</p>"
    )
    parts.append(_TUFTE_TAIL)
    return "".join(parts)


def render_raw_probe_html(doc: dict[str, object]) -> str:
    ov = doc["overall"]
    verdict = (
        "PASS · non-inferior"
        if doc["raw_non_inferior"]
        else ("PASS · null-consistent" if doc["raw_null_consistent"] else "FAIL")
    )
    parts = [
        _TUFTE_HEAD.format(title="Exp 19 raw probe (n=25)"),
        f"<h1>Raw full-vocab NLL probe (n={ov['n']}) · {html.escape(doc['champion']['label'])}</h1>",
        f'<p class="sub">T = 1.0, top_p = 1.0, top_k = 0 · 5 workloads × 5 seeds · {html.escape(verdict)} · {html.escape(doc["run_name"])}</p>',
        '<div class="scroll"><table><thead><tr>'
        "<th>Workload</th><th>n</th><th>Stock NLL</th><th>Champ NLL</th>"
        "<th>Excess NLL</th><th>95% CI</th><th>A → B tok/s</th>"
        "</tr></thead><tbody>",
    ]
    for wk, item in sorted(doc["per_workload"].items()):
        ex = item["excess_nll"]
        parts.append(
            f"<tr><td>{html.escape(wk)}</td><td>{ex['n']}</td>"
            f"<td>{item['a_mean_nll']:.4f}</td><td>{item['b_mean_nll']:.4f}</td>"
            f'<td class="accent">{ex["mean"]:+.4f}</td>'
            f'<td class="muted">{ex["ci_low"]:+.4f} to {ex["ci_high"]:+.4f}</td>'
            f'<td class="muted">{item["a_mean_tps"]:.1f}→{item["b_mean_tps"]:.1f}</td></tr>'
        )
    parts.append(
        f"<tr><td><strong>Overall (n={ov['n']})</strong></td><td><strong>{ov['n']}</strong></td>"
        f"<td><strong>{doc['a_mean_nll']:.4f}</strong></td><td><strong>{doc['b_mean_nll']:.4f}</strong></td>"
        f'<td class="accent">{ov["mean"]:+.4f}</td>'
        f'<td class="muted">{ov["ci_low"]:+.4f} to {ov["ci_high"]:+.4f}</td>'
        f'<td class="muted">{doc["a_mean_tps"]:.1f}→{doc["b_mean_tps"]:.1f}</td></tr>'
    )
    parts.append("</tbody></table></div>")
    parts.append(
        '<p class="foot">Null-consistency gate: overall 95% CI lower bound ≤ +0.0500. '
        "Non-inferiority gate: overall 95% CI upper bound ≤ +0.0500. Oracle: clean-room qwen4_oracle.</p>"
    )
    parts.append(_TUFTE_TAIL)
    return "".join(parts)


# --------------------------------------------------------------------------- guarded stage bodies


def _run_ablations_child(args):
    out = args.out
    doc, prompts, _ = preflight()
    record = chain.progress_log(out / "run.json", 19)
    total_blocks = (len(PROBE1_WORKLOADS) + len(PROBE2_WORKLOADS)) * len(ABLATION_MODES)
    lp = live_progress.LiveProgress(
        experiment=19, stage="ablations", run_dir=out, total_steps=total_blocks
    )
    lp.start(phase="loading")
    warmed = set()
    retries = 0
    done = 0
    rem_classes = [wk for wk in PROBE1_WORKLOADS for _ in ABLATION_MODES] + [
        wk for wk in PROBE2_WORKLOADS for _ in ABLATION_MODES
    ]
    try:
        with Qwen4MLXWorker() as worker:
            worker.load(model=doc["model"], tap="A")

            p1_a = champion_spec("bf16", dcut=False)
            p1_b = champion_spec("8bit", dcut=False)
            p1_rows = []
            for wk in PROBE1_WORKLOADS:
                for setting in ABLATION_MODES:
                    t0 = time.monotonic()
                    row = measure_block(
                        worker, p1_a, p1_b, prompts[wk], *setting, warmed, record=record
                    )
                    p1_rows.append(row)
                    results.write_json_atomic(out / f"probe1-{len(p1_rows):02}.json", row)
                    done += 1
                    retries += int(row["attempts"]) - 1
                    ax, bx = comparison.speeds(row)
                    hw = row["telemetry"]
                    lp.update(
                        completed=done,
                        phase="probe1",
                        step_label=f"probe1 {wk} {row['mode']} s{row['seed']}",
                        class_key=wk,
                        step_duration_s=time.monotonic() - t0,
                        remaining_classes=rem_classes[done:],
                        retry_count=retries,
                        max_drift_a=row["drift_pct"],
                        max_drift_b=row["b_drift_pct"],
                        gpu_freq_mhz=hw.get("gpu_freq_mhz_mean"),
                        gpu_watts=hw.get("gpu_watts_mean"),
                        thermal=hw.get("thermal_worst"),
                        row={
                            "label": f"p1 {wk} s{row['seed']}",
                            "a_tps": ax,
                            "b_tps": bx,
                            "ratio": bx / ax,
                            "drift": f"{row['drift_pct']:.2f}/{row['b_drift_pct']:.2f}%",
                            "mhz": hw.get("gpu_freq_mhz_mean"),
                        },
                    )
                    time.sleep(8.0)
            p1_sum = _summarize_probe(p1_rows)
            keep_8bit = (
                p1_sum["all"]["geo_mean_ratio"] >= 1.03
                and p1_sum["all"]["ci95_low"] > 1.00
            )
            winner_drafter = "8bit" if keep_8bit else "bf16"

            p2_a = champion_spec(winner_drafter, dcut=False)
            p2_b = champion_spec(winner_drafter, dcut=True)
            p2_rows = []
            for wk in PROBE2_WORKLOADS:
                for setting in ABLATION_MODES:
                    t0 = time.monotonic()
                    row = measure_block(
                        worker, p2_a, p2_b, prompts[wk], *setting, warmed, record=record
                    )
                    p2_rows.append(row)
                    results.write_json_atomic(out / f"probe2-{len(p2_rows):02}.json", row)
                    done += 1
                    retries += int(row["attempts"]) - 1
                    ax, bx = comparison.speeds(row)
                    hw = row["telemetry"]
                    lp.update(
                        completed=done,
                        phase="probe2",
                        step_label=f"probe2 {wk} {row['mode']} s{row['seed']}",
                        class_key=wk,
                        step_duration_s=time.monotonic() - t0,
                        remaining_classes=rem_classes[done:],
                        retry_count=retries,
                        max_drift_a=row["drift_pct"],
                        max_drift_b=row["b_drift_pct"],
                        gpu_freq_mhz=hw.get("gpu_freq_mhz_mean"),
                        gpu_watts=hw.get("gpu_watts_mean"),
                        thermal=hw.get("thermal_worst"),
                        row={
                            "label": f"p2 {wk} s{row['seed']}",
                            "a_tps": ax,
                            "b_tps": bx,
                            "ratio": bx / ax,
                            "drift": f"{row['drift_pct']:.2f}/{row['b_drift_pct']:.2f}%",
                            "mhz": hw.get("gpu_freq_mhz_mean"),
                        },
                    )
                    if len(p2_rows) < len(PROBE2_WORKLOADS) * len(ABLATION_MODES):
                        time.sleep(8.0)
            p2_sum = _summarize_probe(p2_rows)
            keep_dcut = (
                p2_sum["all"]["geo_mean_ratio"] >= 1.03
                and p2_sum["all"]["ci95_low"] > 1.00
            )
            winner_dcut = bool(keep_dcut)

        champ = champion_spec(winner_drafter, dcut=winner_dcut)
        payload = {
            "run_name": out.name,
            "drafter_probe": {
                "arm_a": p1_a,
                "arm_b": p1_b,
                "summary": p1_sum,
                "verdict": "KEEP 8bit" if keep_8bit else "REJECT 8bit",
                "blocks": len(p1_rows),
            },
            "dcut_probe": {
                "arm_a": p2_a,
                "arm_b": p2_b,
                "summary": p2_sum,
                "verdict": "KEEP dcut" if keep_dcut else "REJECT dcut",
                "blocks": len(p2_rows),
            },
            "champion": champ,
        }
        results.write_json_atomic(out / "ablations.json", payload)
        results.write_json_atomic(
            out / "champion_config.json",
            {"drafter": winner_drafter, "dcut": winner_dcut, "label": champ["label"]},
        )
        (out / "ablations.html").write_text(render_ablations_html(payload), encoding="utf-8")
        record("ablations_complete", champion=champ["label"])
        lp.finish(status="complete", detail=f"champion {champ['label']}")
    except BaseException as exc:
        lp.finish(status="failed", detail=f"{type(exc).__name__}: {exc}")
        raise


def _slice_prefill_prompt(
    tokens: Sequence[int], target_len: int, suffix_len: int = 77
) -> list[int]:
    if target_len <= suffix_len or len(tokens) < target_len:
        raise ValueError(
            f"Cannot slice prompt of len {len(tokens)} to {target_len} preserving suffix {suffix_len}"
        )
    if len(tokens) == target_len:
        return list(tokens)
    return list(tokens[: target_len - suffix_len]) + list(tokens[-suffix_len:])


def _run_scaling_child(args):
    out = args.out
    doc, _, _ = preflight()
    cfg = _resolve_champion_cfg(args)
    champ = champion_spec(cfg["drafter"], dcut=cfg["dcut"])
    stk = stock_spec()
    record = chain.progress_log(out / "run.json", 19)

    prefill_map = {
        int(row["target_context"]): row["token_ids"]
        for row in doc["workloads"]
        if row["name"] == "prefill"
    }
    ctx_prompts = {
        512: _slice_prefill_prompt(prefill_map[2048], 512),
        4096: prefill_map[4096],
        8192: _slice_prefill_prompt(prefill_map[16384], 8192),
        16384: prefill_map[16384],
        32768: prefill_map[32768],
    }

    hygiene_ab = []
    scaling_rows = []
    total_steps = len(HYGIENE_CONTEXTS) + len(SCALING_CONTEXTS) * len(SCALING_MODES)
    lp = live_progress.LiveProgress(
        experiment=19, stage="scaling", run_dir=out, total_steps=total_steps
    )
    lp.start(phase="loading")
    done = 0
    try:
        with Qwen4MLXWorker() as worker:
            worker.load(model=doc["model"], tap="A")
            # Short warmup to compile Metal kernels before timing hygiene A/B.
            worker.generate(
                tokens=ctx_prompts[512],
                stock=False,
                turbo=True,
                drafter=champ["drafter"],
                frspec=True,
                tap="A",
                m=6,
                dcut=champ["dcut"],
                max_tokens=16,
                temperature=0.0,
                reuse_prefix=False,
                prefill_hygiene=True,
            )
            worker.generate(
                tokens=ctx_prompts[512],
                stock=True,
                turbo=False,
                drafter=None,
                frspec=False,
                tap="A",
                m=1,
                max_tokens=16,
                temperature=0.0,
                reuse_prefix=False,
                prefill_hygiene=True,
            )

            for ctx in HYGIENE_CONTEXTS:
                t0 = time.monotonic()
                toks = ctx_prompts[ctx]
                slots = {}
                for slot, hyg in (("A1", False), ("B1", True), ("B2", True), ("A2", False)):
                    res, hw = _timed_call(
                        lambda h=hyg, t=toks: worker.generate(
                            tokens=t,
                            stock=False,
                            turbo=True,
                            drafter=champ["drafter"],
                            frspec=True,
                            tap="A",
                            m=6,
                            dcut=champ["dcut"],
                            max_tokens=16,
                            temperature=0.0,
                            top_p=1.0,
                            top_k=0,
                            seed=42,
                            reuse_prefix=False,
                            prefill_hygiene=h,
                        )
                    )
                    slots[slot] = {
                        "ttft_ms": res["ttft_ms"],
                        "prefill_tps": res["prefill_tps"],
                        "gpu_in_use_gb_max": hw.get("gpu_in_use_gb_max") or 0.0,
                        "thermal_worst": hw.get("thermal_worst"),
                        "telemetry_valid": hw.get("valid"),
                    }
                    time.sleep(15.0)
                leg_ttft = statistics.mean([slots["A1"]["ttft_ms"], slots["A2"]["ttft_ms"]])
                hyg_ttft = statistics.mean([slots["B1"]["ttft_ms"], slots["B2"]["ttft_ms"]])
                entry = {
                    "context": ctx,
                    "slots": slots,
                    "legacy_ttft_ms": leg_ttft,
                    "hygiene_ttft_ms": hyg_ttft,
                    "ttft_speedup": leg_ttft / hyg_ttft if hyg_ttft else 0.0,
                    "legacy_peak_gb": max(slots["A1"]["gpu_in_use_gb_max"], slots["A2"]["gpu_in_use_gb_max"]),
                    "hygiene_peak_gb": max(slots["B1"]["gpu_in_use_gb_max"], slots["B2"]["gpu_in_use_gb_max"]),
                }
                hygiene_ab.append(entry)
                record("hygiene_ab", context=ctx, speedup=entry["ttft_speedup"])
                done += 1
                lp.update(
                    completed=done,
                    phase="hygiene_ab",
                    step_label=f"hygiene {ctx // 1024}K",
                    class_key=f"hyg-{ctx}",
                    step_duration_s=time.monotonic() - t0,
                    row={
                        "label": f"hyg {ctx // 1024}K",
                        "ratio": entry["ttft_speedup"],
                        "drift": f"{hyg_ttft / 1000.0:.1f}s",
                    },
                )

            for ctx in SCALING_CONTEXTS:
                toks = ctx_prompts[ctx]
                for mode, temp, top_p, top_k, seed in SCALING_MODES:
                    t0 = time.monotonic()
                    pair = {}
                    last_hw = {}
                    for arm_key, spec in (("stock", stk), ("champion", champ)):
                        res, hw = _timed_call(
                            lambda s=spec, t=toks, tm=temp, tp=top_p, tk=top_k, sd=seed: worker.generate(
                                tokens=t,
                                stock=s["stock"],
                                turbo=s["turbo"],
                                drafter=s["drafter"],
                                frspec=s["frspec"],
                                tap="A",
                                m=s["m"],
                                dcut=s["dcut"],
                                max_tokens=128,
                                temperature=tm,
                                top_p=tp,
                                top_k=tk,
                                seed=sd,
                                reuse_prefix=False,
                                prefill_hygiene=True,
                            )
                        )
                        last_hw = hw
                        rstats = _summarize_rounds(res)
                        pair[arm_key] = {
                            "ttft_ms": res["ttft_ms"],
                            "prefill_tps": res["prefill_tps"],
                            "decode_tps": res["decode_tps"],
                            "e2e_tps": res["e2e_tps"],
                            **rstats,
                            "gpu_in_use_gb_max": hw.get("gpu_in_use_gb_max") or 0.0,
                            "gpu_freq_mhz_mean": hw.get("gpu_freq_mhz_mean") or 0.0,
                            "thermal_worst": hw.get("thermal_worst"),
                            "telemetry_valid": hw.get("valid"),
                        }
                    row_out = {"context": ctx, "mode": mode, "seed": seed, **pair}
                    scaling_rows.append(row_out)
                    record("scaling_row", context=ctx, mode=mode, champ_tps=pair["champion"]["decode_tps"])
                    done += 1
                    lbl_ctx = "512" if ctx == 512 else f"{ctx // 1024}K"
                    a_tps = pair["stock"]["decode_tps"]
                    b_tps = pair["champion"]["decode_tps"]
                    lp.update(
                        completed=done,
                        phase="scaling",
                        step_label=f"{lbl_ctx} {mode}",
                        class_key=f"ctx-{ctx}",
                        step_duration_s=time.monotonic() - t0,
                        gpu_freq_mhz=last_hw.get("gpu_freq_mhz_mean"),
                        gpu_watts=last_hw.get("gpu_watts_mean"),
                        thermal=last_hw.get("thermal_worst"),
                        row={
                            "label": f"{lbl_ctx} {mode}",
                            "a_tps": a_tps,
                            "b_tps": b_tps,
                            "ratio": b_tps / a_tps if a_tps else None,
                            "drift": f"{pair['champion']['gpu_in_use_gb_max']:.1f} GB",
                            "mhz": last_hw.get("gpu_freq_mhz_mean"),
                        },
                    )
                if ctx != SCALING_CONTEXTS[-1]:
                    time.sleep(5.0)

        payload = {
            "run_name": out.name,
            "champion_source": cfg["source"],
            "champion": champ,
            "hygiene_ab": hygiene_ab,
            "scaling": scaling_rows,
        }
        results.write_json_atomic(out / "scaling.json", payload)
        (out / "scaling.html").write_text(render_scaling_html(payload), encoding="utf-8")
        record("scaling_complete")
        lp.finish(status="complete", detail="512..32K scaling done")
    except BaseException as exc:
        lp.finish(status="failed", detail=f"{type(exc).__name__}: {exc}")
        raise


def _run_champion_child(args):
    out = args.out
    doc, prompts, _ = preflight()
    cfg = _resolve_champion_cfg(args)
    a = stock_spec()
    b = champion_spec(cfg["drafter"], dcut=cfg["dcut"])
    record = chain.progress_log(out / "run.json", 19)
    lp = live_progress.LiveProgress(
        experiment=19, stage="champion", run_dir=out, total_steps=len(comparison.SCHEDULE)
    )
    lp.start(phase="parity")
    retries = 0
    rem_classes = [wk for wk in prompts for _ in comparison.MODES]
    try:
        entry_tests(out)
        record("parity_passed")
        warmed = set()
        rows = []
        controls = []
        with Qwen4MLXWorker() as worker:
            worker.load(model=doc["model"], tap="A")
            for wk, prompt in prompts.items():
                ctrl = measure_block(
                    worker,
                    a,
                    dict(a, label="repeat-" + a["label"]),
                    prompt,
                    *comparison.MODES[1],
                    warmed,
                    record=record,
                )
                results.write_json_atomic(out / f"control-{wk}.json", ctrl)
                x, y = comparison.speeds(ctrl)
                controls.append(abs(y / x - 1))
                record("control", workload=wk, reference=x, repeat=y)
                for setting in comparison.MODES:
                    t0 = time.monotonic()
                    row = measure_block(worker, a, b, prompt, *setting, warmed, record=record)
                    rows.append(row)
                    filename = f"block-{len(rows):03}.json"
                    path = results.write_json_atomic(out / filename, row)
                    record(
                        "block",
                        key=comparison.key(row),
                        path=filename,
                        sha256=results.sha256_file(path),
                    )
                    data = progress.publish(
                        out / "paired", rows, source=f"{out.name} · block-001 to {len(rows):03}"
                    )
                    retries += int(row["attempts"]) - 1
                    ax, bx = comparison.speeds(row)
                    hw = row["telemetry"]
                    lp.update(
                        completed=len(rows),
                        phase="measuring",
                        step_label=f"{wk} {row['mode']} s{row['seed']}",
                        class_key=wk,
                        step_duration_s=time.monotonic() - t0,
                        remaining_classes=rem_classes[len(rows) :],
                        retry_count=retries,
                        max_drift_a=row["drift_pct"],
                        max_drift_b=row["b_drift_pct"],
                        gpu_freq_mhz=hw.get("gpu_freq_mhz_mean"),
                        gpu_watts=hw.get("gpu_watts_mean"),
                        thermal=hw.get("thermal_worst"),
                        row={
                            "label": f"{wk} {row['mode']} s{row['seed']}",
                            "a_tps": ax,
                            "b_tps": bx,
                            "ratio": bx / ax,
                            "drift": f"{row['drift_pct']:.2f}/{row['b_drift_pct']:.2f}%",
                            "mhz": hw.get("gpu_freq_mhz_mean"),
                        },
                    )
                    print(
                        f"{len(rows)}/{len(comparison.SCHEDULE)} · {out / 'paired.latest.html'}",
                        flush=True,
                    )
        comparison.validate(rows, expected=(a, b))
        stats_out = data["statistics"]
        noise = max(controls)
        results.write_json_atomic(
            out / "comparison.json",
            dict(
                arm_a=a,
                arm_b=b,
                champion_source=cfg["source"],
                statistics=stats_out,
                max_control_noise=noise,
                speed_screen=False,
                guard_ok=False,
                meets_timing_threshold=stats_out["promotes_plus3pct"]
                and stats_out["primary"]["geo_mean_ratio"] > 1 + noise,
                quality="pending-exp19-quality",
                promotable=False,
            ),
        )
        record("champion_measured")
        lp.finish(status="complete", detail=f"primary {stats_out['primary']['geo_mean_ratio']:.3f}×")
    except BaseException as exc:
        lp.finish(status="failed", detail=f"{type(exc).__name__}: {exc}")
        raise


def _run_quality_child(args):
    out = args.out
    doc, prompts, corpus = preflight()
    sequences = corpus["sequences"]
    champ_dir = Path(args.champion_dir) if args.champion_dir else _latest_valid_run("champion", "comparison.json")
    if champ_dir is None or not (champ_dir / "comparison.json").is_file():
        raise RuntimeError("No valid Exp 19 champion run directory found; run champion first")
    champ_comp = results.read_json(champ_dir / "comparison.json")
    champ = champ_comp["arm_b"]
    record = chain.progress_log(out / "run.json", 19)

    smoke_items = [
        json.loads(line)
        for line in QA_SMOKE_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lp = live_progress.LiveProgress(
        experiment=19, stage="quality", run_dir=out, total_steps=4 + len(smoke_items)
    )
    lp.start(phase="tier1")
    done_q = 0
    try:
        # Tier 1: full 42-test GPU parity suite
        t1 = entry_tests(out)
        record("tier1_done", passed=t1["passed"])
        done_q += 1
        lp.update(completed=done_q, phase="tier1", step_label=f"tier1 {len(t1['tests'])} tests")

        # Load Exp 17 stock-6 calibration anchor
        e17 = results.read_json(EXP17_SUMMARY)
        stock6 = e17["tier2"]["stock-6"]
        stock6_spans = {int(k): v for k, v in stock6["spans"].items()}
        stock6_cal = stock6["calibration"]

        # Step A: ensure cached stock oracle Tier 2 logits (close oracle before loading candidate!)
        ORACLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not chain._oracle_tier2_complete(ORACLE_CACHE_DIR, sequences):
            with SubprocessWorker("qwen4_oracle") as ref:
                ref.load(model=doc["model"])
                for seq in sequences:
                    for _pos, _logits in chain.distribution_chunks(
                        ref, seq, ORACLE_CACHE_DIR, m=1, reference=True
                    ):
                        pass
        record("oracle_tier2_ready")

        # Step B: candidate Tier 2 + Tier 4 generation (single model resident in memory)
        graders = _load_qa_graders()
        tier4_records = []
        with Qwen4MLXWorker() as worker:
            worker.load(
                model=doc["model"],
                drafter=champ["drafter"],
                frspec=True,
                tap="A",
                turbo=True,
            )
            t2 = chain.tier2(worker, sequences, ORACLE_CACHE_DIR, width=6, baseline=stock6_spans)
            record("tier2_done", passed=t2["passed"])
            done_q += 1
            lp.update(completed=done_q, phase="tier2", step_label=f"tier2 passed={t2['passed']}")

            # Tier 4a: visible math reasoning check (reasoning_effort="low", 2048 cap)
            math_prompt_text = (
                "Solve step by step and end with the final answer inside \\boxed{...}: "
                "How many positive integers less than 1000 are divisible by 7 or 11 but not both?"
            )
            math_ids = worker.encode_chat(
                messages=[{"role": "user", "content": math_prompt_text}],
                enable_thinking=True,
                reasoning_effort="low",
            )["token_ids"]
            vm_out = {}
            for key, spec in (("stock", stock_spec()), ("champion", champ)):
                gen = worker.generate(
                    tokens=math_ids,
                    stock=spec["stock"],
                    turbo=spec["turbo"],
                    drafter=spec["drafter"],
                    frspec=spec["frspec"],
                    tap="A",
                    m=spec["m"],
                    dcut=bool(spec.get("dcut", False)),
                    max_tokens=2048,
                    temperature=0.0,
                    top_p=1.0,
                    top_k=0,
                    seed=42,
                    reuse_prefix=False,
                    prefill_hygiene=True,
                )
                raw_txt = worker.decode_tokens(token_ids=gen["token_ids"])["text"]
                vis_txt, think_txt = strip_qwen4_thinking(raw_txt, prompt_opened_think=True)
                vm_out[key] = {
                    "emitted_tokens": gen["emitted_tokens"],
                    "decode_tps": gen["decode_tps"],
                    "closed_think": "</think>" in raw_txt,
                    "visible_len": len(vis_txt),
                    "thinking_len": len(think_txt),
                    "extracted": graders.extract_math_answer(vis_txt),
                    "visible_preview": vis_txt[:240],
                }
            visible_math = {
                **vm_out,
                "answers_match": bool(
                    vm_out["stock"]["extracted"]
                    and vm_out["stock"]["extracted"] == vm_out["champion"]["extracted"]
                ),
            }
            done_q += 1
            lp.update(completed=done_q, phase="tier4-math", step_label="visible math")

            # Tier 4b: 36-item smoke.jsonl paired grading on visible answers only
            for item in smoke_items:
                t0 = time.monotonic()
                msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
                ids = worker.encode_chat(messages=msgs, enable_thinking=False)["token_ids"]
                cap = 256 if item["category"] == "long_context" else 512
                row_rec = {
                    "item_id": item["item_id"],
                    "category": item["category"],
                    "dataset": item["dataset"],
                    "prompt_tokens": len(ids),
                }
                for key, spec in (("stock", stock_spec()), ("champion", champ)):
                    gen = worker.generate(
                        tokens=ids,
                        stock=spec["stock"],
                        turbo=spec["turbo"],
                        drafter=spec["drafter"],
                        frspec=spec["frspec"],
                        tap="A",
                        m=spec["m"],
                        dcut=bool(spec.get("dcut", False)),
                        max_tokens=cap,
                        temperature=0.0,
                        top_p=1.0,
                        top_k=0,
                        seed=42,
                        reuse_prefix=False,
                        prefill_hygiene=True,
                    )
                    raw_txt = worker.decode_tokens(token_ids=gen["token_ids"])["text"]
                    vis_txt, _ = strip_qwen4_thinking(raw_txt, prompt_opened_think=False)
                    grade = graders.grade_item(item, vis_txt).to_dict()
                    row_rec[key] = {
                        "emitted_tokens": gen["emitted_tokens"],
                        "decode_tps": gen["decode_tps"],
                        "visible_text": vis_txt[:500],
                        "grade": grade,
                    }
                tier4_records.append(row_rec)
                results.append_jsonl_atomic(out / "tier4_items.jsonl", row_rec)
                done_q += 1
                a_tps = row_rec["stock"]["decode_tps"]
                b_tps = row_rec["champion"]["decode_tps"]
                lp.update(
                    completed=done_q,
                    phase="tier4-qa",
                    step_label=f"{item['category']} {item['item_id']}",
                    class_key=f"qa-{item['category']}",
                    step_duration_s=time.monotonic() - t0,
                    row={
                        "label": item["item_id"],
                        "a_tps": a_tps,
                        "b_tps": b_tps,
                        "ratio": b_tps / a_tps if a_tps else None,
                        "drift": f"{int(row_rec['stock']['grade']['passed'])}→{int(row_rec['champion']['grade']['passed'])}",
                    },
                )
        record("tier4_done", items=len(tier4_records))

        # Step C: Tier 3 oracle trace scoring on champion's 35 saved blocks (after closing candidate)
        champ_rows = [
            results.read_json(p) for p in sorted(champ_dir.glob("block-*.json"))
        ]
        trace_dir = out / "trace-scratch"
        trace_dir.mkdir(parents=True, exist_ok=True)
        with SubprocessWorker("qwen4_oracle") as ref:
            ref.load(model=doc["model"])
            chain.quality_of_traces(ref, champ_rows, prompts, trace_dir)
        margins = []
        greedy_excess = []
        excess_by_mode = defaultdict(list)
        for r in champ_rows:
            mode = r["mode"]
            a1, b1, b2, a2 = (r["runs"][k] for k in ("A1", "B1", "B2", "A2"))
            if mode == "greedy":
                margins.extend(b1["oracle_margins"])
                margins.extend(b2["oracle_margins"])
                greedy_excess.append(
                    statistics.mean([b1["oracle_nll"], b2["oracle_nll"]])
                    - statistics.mean([a1["oracle_nll"], a2["oracle_nll"]])
                )
            elif mode in ("primary", "raw"):
                excess_by_mode[mode].append(
                    statistics.mean([b1["oracle_nll"], b2["oracle_nll"]])
                    - statistics.mean([a1["oracle_nll"], a2["oracle_nll"]])
                )
        intervals = {k: stats.paired_bootstrap_ci(excess_by_mode[k]) for k in ("primary", "raw")}
        t3 = quality.evaluate_tier3(
            margins,
            intervals["primary"]["ci_high"],
            baseline_calibration=stock6_cal,
        )
        t3["raw_null_consistent"] = bool(intervals["raw"]["ci_low"] <= 0.05)
        t3["passed"] = bool(t3["passed"] and t3["raw_null_consistent"])
        t3["greedy_excess_nll_vs_stock"] = statistics.mean(greedy_excess)
        t3["paired_excess_nll"] = intervals
        t3.pop("greedy_mismatch_margins", None)
        t3["max_greedy_margin"] = max(margins)
        record("tier3_done", passed=t3["passed"])
        done_q += 1
        lp.update(completed=done_q, phase="tier3", step_label=f"tier3 passed={t3['passed']}")

        # Tier 4 aggregate statistics
        a_all = [bool(r["stock"]["grade"]["passed"]) for r in tier4_records]
        b_all = [bool(r["champion"]["grade"]["passed"]) for r in tier4_records]
        overall_mc = exact_mcnemar(a_all, b_all)
        overall_bs = paired_bootstrap_pass_delta(a_all, b_all)
        by_cat = {}
        for cat in sorted({r["category"] for r in tier4_records}):
            sub = [r for r in tier4_records if r["category"] == cat]
            ac = [bool(r["stock"]["grade"]["passed"]) for r in sub]
            bc = [bool(r["champion"]["grade"]["passed"]) for r in sub]
            by_cat[cat] = {
                "mcnemar": exact_mcnemar(ac, bc),
                "bootstrap": paired_bootstrap_pass_delta(ac, bc),
            }
        t4_passed = bool(
            (overall_bs["non_inferior_m2pp"] or overall_mc["p_degrade_one_sided"] > 0.05)
            and visible_math["champion"]["closed_think"]
        )
        t4 = {
            "passed": t4_passed,
            "overall": {"mcnemar": overall_mc, "bootstrap": overall_bs},
            "by_category": by_cat,
            "visible_math": visible_math,
            "items_count": len(tier4_records),
        }
        all_passed = bool(t1["passed"] and t2["passed"] and t3["passed"] and t4["passed"])
        payload = {
            "run_name": out.name,
            "champion_dir": str(champ_dir),
            "champion": champ,
            "tier1": t1,
            "tier2": t2,
            "tier3": t3,
            "tier4": t4,
            "all_tiers_passed": all_passed,
        }
        results.write_json_atomic(out / "quality.json", payload)
        (out / "quality.html").write_text(render_quality_html(payload), encoding="utf-8")
        record("quality_complete", all_tiers_passed=all_passed)
        lp.finish(status="complete", detail=f"all_tiers_passed={all_passed}")
    except BaseException as exc:
        lp.finish(status="failed", detail=f"{type(exc).__name__}: {exc}")
        raise


def _run_raw_probe_child(args):
    out = args.out
    doc, prompts, _ = preflight()
    cfg = _resolve_champion_cfg(args)
    stk = stock_spec()
    champ = champion_spec(cfg["drafter"], dcut=cfg["dcut"])
    record = chain.progress_log(out / "run.json", 19)
    schedule = [(wk, int(seed)) for wk in comparison.WORKLOADS for seed in runner.SEEDS_T1]
    rem_classes = [f"gen:{wk}" for wk, _ in schedule] + [f"oracle:{wk}" for wk, _ in schedule]
    lp = live_progress.LiveProgress(
        experiment=19,
        stage="raw_probe",
        run_dir=out,
        total_steps=len(schedule) * 2,
        title=f"Exp 19 · raw probe (n={len(schedule)})",
    )
    lp.start(phase="generating", detail=f"{champ['label']} vs stock-m1")
    pairs = []
    done = 0
    try:
        with Qwen4MLXWorker() as worker:
            worker.load(model=doc["model"], tap="A")
            for idx, (wk, seed) in enumerate(schedule, start=1):
                t0 = time.monotonic()
                tok_limit = comparison.budget(wk, None)
                toks = prompts[wk]["token_ids"]
                a_res = worker.generate(
                    tokens=toks,
                    stock=True,
                    turbo=False,
                    drafter=None,
                    frspec=False,
                    tap="A",
                    m=1,
                    dcut=False,
                    max_tokens=tok_limit,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    seed=seed,
                    reuse_prefix=True,
                    prefill_hygiene=True,
                )
                b_res = worker.generate(
                    tokens=toks,
                    stock=False,
                    turbo=True,
                    drafter=champ["drafter"],
                    frspec=True,
                    tap="A",
                    m=6,
                    dcut=champ["dcut"],
                    max_tokens=tok_limit,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    seed=seed,
                    reuse_prefix=True,
                    prefill_hygiene=True,
                )
                pair = {
                    "index": idx,
                    "workload": wk,
                    "seed": seed,
                    "token_limit": tok_limit,
                    "a": {
                        "token_ids": a_res["token_ids"],
                        "emitted_tokens": a_res["emitted_tokens"],
                        "decode_tps": a_res["decode_tps"],
                    },
                    "b": {
                        "token_ids": b_res["token_ids"],
                        "emitted_tokens": b_res["emitted_tokens"],
                        "decode_tps": b_res["decode_tps"],
                    },
                }
                pairs.append(pair)
                results.write_json_atomic(out / f"raw-{idx:02}.json", pair)
                done += 1
                a_tps = float(a_res["decode_tps"])
                b_tps = float(b_res["decode_tps"])
                record("raw_gen", workload=wk, seed=seed, a_tps=a_tps, b_tps=b_tps)
                lp.update(
                    completed=done,
                    phase="generating",
                    step_label=f"gen {wk} s{seed}",
                    class_key=f"gen:{wk}",
                    step_duration_s=time.monotonic() - t0,
                    remaining_classes=rem_classes[done:],
                    row={
                        "label": f"gen {wk} s{seed}",
                        "a_tps": a_tps,
                        "b_tps": b_tps,
                        "ratio": b_tps / a_tps if a_tps else None,
                        "drift": f"{a_res['emitted_tokens']}t/{b_res['emitted_tokens']}t",
                    },
                )

        # Close Qwen4MLXWorker completely before loading clean-room qwen4_oracle.
        trace_dir = out / "trace-scratch"
        trace_dir.mkdir(parents=True, exist_ok=True)
        pairs_by_wl = defaultdict(list)
        for pair in pairs:
            pairs_by_wl[pair["workload"]].append(pair)
        with SubprocessWorker("qwen4_oracle") as ref:
            ref.load(model=doc["model"])
            for wk in comparison.WORKLOADS:
                prefix = prompts[wk]["token_ids"]
                for pair in pairs_by_wl[wk]:
                    t0 = time.monotonic()
                    a_nll, _ = chain.score_trace(ref, prefix, pair["a"]["token_ids"], trace_dir / "trace.npy")
                    b_nll, _ = chain.score_trace(ref, prefix, pair["b"]["token_ids"], trace_dir / "trace.npy")
                    pair["a_oracle_nll"] = float(a_nll)
                    pair["b_oracle_nll"] = float(b_nll)
                    pair["excess_nll"] = float(b_nll - a_nll)
                    results.write_json_atomic(out / f"raw-{pair['index']:02}.json", pair)
                    done += 1
                    record("raw_oracle", workload=wk, seed=pair["seed"], excess_nll=pair["excess_nll"])
                    lp.update(
                        completed=done,
                        phase="oracle",
                        step_label=f"oracle {wk} s{pair['seed']}",
                        class_key=f"oracle:{wk}",
                        step_duration_s=time.monotonic() - t0,
                        remaining_classes=rem_classes[done:],
                        row={
                            "label": f"nll {wk} s{pair['seed']}",
                            "a_tps": pair["a"]["decode_tps"],
                            "b_tps": pair["b"]["decode_tps"],
                            "ratio": pair["b"]["decode_tps"] / pair["a"]["decode_tps"],
                            "drift": f"{pair['excess_nll']:+.3f}",
                        },
                    )

        diffs = [p["excess_nll"] for p in pairs]
        overall = stats.paired_bootstrap_ci(diffs)
        per_wl = {}
        for wk in comparison.WORKLOADS:
            sub = pairs_by_wl[wk]
            per_wl[wk] = {
                "a_mean_nll": statistics.mean(p["a_oracle_nll"] for p in sub),
                "b_mean_nll": statistics.mean(p["b_oracle_nll"] for p in sub),
                "excess_nll": stats.paired_bootstrap_ci([p["excess_nll"] for p in sub]),
                "a_mean_tps": statistics.mean(p["a"]["decode_tps"] for p in sub),
                "b_mean_tps": statistics.mean(p["b"]["decode_tps"] for p in sub),
            }
        raw_null_consistent = bool(overall["ci_low"] <= 0.05)
        raw_non_inferior = bool(overall["ci_high"] <= 0.05)
        payload = {
            "run_name": out.name,
            "champion_source": cfg["source"],
            "arm_a": stk,
            "champion": champ,
            "n_pairs": len(pairs),
            "seeds": list(runner.SEEDS_T1),
            "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
            "a_mean_nll": statistics.mean(p["a_oracle_nll"] for p in pairs),
            "b_mean_nll": statistics.mean(p["b_oracle_nll"] for p in pairs),
            "a_mean_tps": statistics.mean(p["a"]["decode_tps"] for p in pairs),
            "b_mean_tps": statistics.mean(p["b"]["decode_tps"] for p in pairs),
            "overall": overall,
            "per_workload": per_wl,
            "raw_null_consistent": raw_null_consistent,
            "raw_non_inferior": raw_non_inferior,
        }
        results.write_json_atomic(out / "raw_probe.json", payload)
        (out / "raw_probe.html").write_text(render_raw_probe_html(payload), encoding="utf-8")
        record(
            "raw_probe_complete",
            raw_null_consistent=raw_null_consistent,
            raw_non_inferior=raw_non_inferior,
            ci_low=overall["ci_low"],
            ci_high=overall["ci_high"],
        )
        lp.finish(
            status="complete",
            detail=f"null_consistent={raw_null_consistent} ci=[{overall['ci_low']:+.4f},{overall['ci_high']:+.4f}]",
        )
    except BaseException as exc:
        lp.finish(status="failed", detail=f"{type(exc).__name__}: {exc}")
        raise


# --------------------------------------------------------------------------- launch & summary


def _launch_guarded(stage: str, out: Path, args, block_s: float):
    results.write_json_atomic(
        out / "provenance.json",
        results.collect_provenance(
            experiment="exp19",
            prompt_manifest_sha256=results.sha256_file(chain.MANIFESTS / "primary_workloads.json"),
            extra={"stage": stage},
        ),
    )
    cmd = [sys.executable, str(Path(__file__).resolve()), stage, "--child-output", str(out)]
    if getattr(args, "drafter", None):
        cmd += ["--drafter", args.drafter]
    if getattr(args, "dcut", None) is not None:
        cmd += ["--dcut", "true" if args.dcut else "false"]
    if getattr(args, "champion_dir", None):
        cmd += ["--champion-dir", str(args.champion_dir)]
    cfg = gpu_guard.GuardConfig(block_max_duration_s=block_s)
    report = gpu_guard.run_guarded(cmd, cfg, gpu_guard.GuardDeps())
    results.write_json_atomic(out / "guard.json", report)
    valid = report["ok"] and report["exit_code"] == 0
    if stage == "champion" and (out / "comparison.json").exists():
        c = results.read_json(out / "comparison.json")
        c.update(guard_ok=valid, speed_screen=valid and c["meets_timing_threshold"])
        results.write_json_atomic(out / "comparison.json", c)
    if not valid:
        raise RuntimeError(f"Guard or child failed. See {out / 'guard.json'}")


def _write_summary() -> int:
    abl = _latest_valid_run("ablations", "ablations.json")
    scl = _latest_valid_run("scaling", "scaling.json")
    chp = _latest_valid_run("champion", "comparison.json")
    qty = _latest_valid_run("quality", "quality.json")
    rwp = _latest_valid_run("raw_probe", "raw_probe.json")
    raw_doc = results.read_json(rwp / "raw_probe.json") if rwp else None
    summary = {
        "experiment": 19,
        "generated_utc": results.utc_now_iso(),
        "ablations_dir": str(abl) if abl else None,
        "scaling_dir": str(scl) if scl else None,
        "champion_dir": str(chp) if chp else None,
        "quality_dir": str(qty) if qty else None,
        "raw_probe_dir": str(rwp) if rwp else None,
        "raw_probe": (
            {
                "n_pairs": raw_doc["n_pairs"],
                "overall": raw_doc["overall"],
                "raw_null_consistent": raw_doc["raw_null_consistent"],
                "raw_non_inferior": raw_doc["raw_non_inferior"],
            }
            if raw_doc
            else None
        ),
        "champion": results.read_json(chp / "comparison.json")["arm_b"] if chp else None,
        "champion_stats": results.read_json(chp / "comparison.json")["statistics"] if chp else None,
        "all_tiers_passed": results.read_json(qty / "quality.json")["all_tiers_passed"] if qty else False,
    }
    dest = results.write_json_atomic(HERE / "runs/exp19_summary.json", summary)
    print(dest)
    return 0


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {val!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("check", "ablations", "scaling", "champion", "quality", "raw_probe", "summary"),
        nargs="?",
        default="check",
    )
    parser.add_argument("--drafter", choices=("bf16", "8bit"), default=None)
    parser.add_argument("--dcut", type=_parse_bool, default=None)
    parser.add_argument("--champion-dir", type=Path, default=None)
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child_output is not None:
        args.out = args.child_output
        fn = {
            "ablations": _run_ablations_child,
            "scaling": _run_scaling_child,
            "champion": _run_champion_child,
            "quality": _run_quality_child,
            "raw_probe": _run_raw_probe_child,
        }[args.stage]
        chain.guarded_run(fn, args)
        return 0
    if args.stage == "check":
        preflight()
        report = gpu_guard.check_only(gpu_guard.GuardConfig(), gpu_guard.GuardDeps())
        print(json.dumps(report, indent=2, sort_keys=True))
        return report["exit_code"]
    if args.stage == "summary":
        return _write_summary()
    preflight()
    stamp = results.utc_now_iso().replace("-", "").replace(":", "")
    out = HERE / "runs" / f"{stamp}-{args.stage}"
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    block_s = {
        "ablations": 2100,
        "scaling": 2100,
        "champion": 3000,
        "quality": 3600,
        "raw_probe": 1800,
    }[args.stage]
    _launch_guarded(args.stage, out, args, block_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
