"""Verify and extract canonical Exp 16–19 measurements for Qwen4-35B-A3B on Metal.

Reads only archived JSON runs under experiments/16..19. Zero inference, zero GPU,
zero external dependencies. Every displayed figure and claim is cross-checked
against guard, parity, and statistical invariants before publication.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
TPS_ROOT = PAPER_DIR.parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.append(str(PAPER_DIR))

from series_engine import fmt_num, fmt_signed, load_source, pct, require  # noqa: E402

EXP16_SUMMARY = "experiments/16-qwen4-baseline-and-tap/runs/exp16_summary.json"
EXP17_SUMMARY = "experiments/17-qwen4-dflash2-chain/runs/exp17_summary.json"
EXP18_CONFIRM_DIR = "experiments/18-qwen4-kernel-fusion/runs/20261219T094547Z-confirm"
EXP18_TURBO_DIR = "experiments/18-qwen4-kernel-fusion/runs/20261219T103928Z-turbo"
EXP19_ABL_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T110141Z-ablations"
EXP19_SCAL_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T113610Z-scaling"
EXP19_CHAMP_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T114814Z-champion"
EXP19_QUAL_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T123023Z-quality"
EXP19_RAW_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T155451Z-raw_probe"
EXP19_SUMMARY = "experiments/19-qwen4-context-and-qa/runs/exp19_summary.json"
EXP19_TIER4_ITEMS = f"{EXP19_QUAL_DIR}/tier4_items.jsonl"

SOURCES: dict[str, dict[str, str]] = {}
VALUES: dict[str, Any] = {}
CHARTS: dict[str, dict[str, Any]] = {}


def _src(rel: str, selector: str) -> Any:
    return load_source(TPS_ROOT, rel, selector, SOURCES)


def _check_guard(data: dict[str, Any], name: str) -> None:
    require(data.get("ok") is True, f"{name} guard failed: {data}")
    require(data.get("violations") == [], f"{name} guard violations: {data.get('violations')}")


def _check_parity(data: dict[str, Any], name: str, expected_count: int = 42) -> None:
    require(data.get("passed") is True, f"{name} parity failed")
    require(len(data.get("tests") or []) == expected_count, f"{name} parity test count != {expected_count}")


def _ratio_fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}×"


def _ci_fmt(lo: float, hi: float, digits: int = 3, suffix: str = "") -> str:
    s_lo = f"{lo:.{digits}f}".replace("-", "−")
    s_hi = f"{hi:.{digits}f}".replace("-", "−")
    return f"[{s_lo}{suffix}, {s_hi}{suffix}]"


def _signed_ci_fmt(lo: float, hi: float, digits: int = 4) -> str:
    return f"[{fmt_signed(lo, digits)}, {fmt_signed(hi, digits)}]"


def _collect_exp16(v: dict[str, Any]) -> dict[str, Any]:
    e16 = _src(EXP16_SUMMARY, "bandwidth_gb_s,checkpoint_audit,p0,p0_reconciled,p1,tier1")
    require(e16["checkpoint_audit"]["ok"] is True, "Exp 16 checkpoint_audit failed")
    require(e16["p0_reconciled"] is True, "Exp 16 P0 roofline not reconciled")
    p1 = e16["p1"]
    require(p1["verdict"] == "GO", f"Exp 16 P1 verdict != GO: {p1['verdict']}")
    require(p1["winner"] == "A", f"Exp 16 P1 winner != A: {p1['winner']}")
    require(p1["wrong_control_passed"] is True, "Exp 16 P1 wrong-tap control failed")
    require(e16["tier1"]["passed"] is True, "Exp 16 Tier 1 failed")

    # Audit details for sequential Exp 16 narrative
    def _chk(section: dict[str, Any], name: str) -> dict[str, Any]:
        return next(c["detail"] for c in section["checks"] if c["name"] == name)

    tgt = e16["checkpoint_audit"]["target"]
    bf_d = e16["checkpoint_audit"]["drafter_radixark"]
    b8_d = e16["checkpoint_audit"]["drafter_exalandru"]
    v["e16_shards"] = str(_chk(tgt, "shards_present")["present"])
    v["e16_keys"] = f"{_chk(tgt, 'index_matches_headers')['indexed_keys']:,}"
    hc_p = _chk(tgt, "hc_norm_payload")
    v["e16_hc_tensors"] = str(hc_p["tensors"])
    v["e16_hc_med"] = fmt_num(hc_p["median"], 3)
    bf_mb = _chk(bf_d, "payload_matches_roofline")["bytes"] / 1e6
    b8_mb = _chk(b8_d, "payload_matches_roofline")["bytes"] / 1e6
    v["e16_bf16_mb"] = fmt_num(bf_mb, 1)
    v["e16_bf16_t"] = str(_chk(bf_d, "tensor_count_and_dtypes")["tensors"])
    v["e16_8b_mb"] = fmt_num(b8_mb, 1)
    v["e16_8b_t"] = str(_chk(b8_d, "tensor_count_and_dtypes")["tensors"])
    v["e16_mb_saved"] = fmt_num(bf_mb - b8_mb, 1)
    v["e16_t1_n"] = str(len(e16["tier1"]["tests"]))

    v["bw_gb_s"] = f"{e16['bandwidth_gb_s']:.1f}"
    chat = e16["p0"]["chat_prose-512"]
    for m in ("1", "6", "16"):
        row = chat[m]
        c = row["profile"]["component_ms"]
        other = c["moe_other"] + c["shared_moe"] + c["router"] + c["dispatch_glue"] + c["embedding"]
        v[f"p0_m{m}_step"] = fmt_num(row["profile"]["step_ms"], 2)
        v[f"p0_m{m}_union"] = fmt_num(row["union"]["mean_union"], 1)
        v[f"p0_m{m}_moe"] = fmt_num(c["routed_moe"], 2)
        v[f"p0_m{m}_gdn"] = fmt_num(c["gdn"], 2)
        v[f"p0_m{m}_hc"] = fmt_num(c["hc"], 2)
        v[f"p0_m{m}_qsa"] = fmt_num(c["qsa"], 2)
        v[f"p0_m{m}_lm"] = fmt_num(c["lm_head"], 2)
        v[f"p0_m{m}_ple"] = fmt_num(c["ple"], 2)
        v[f"p0_m{m}_other"] = fmt_num(other, 2)
    v["p0_m6_moe_mult"] = _ratio_fmt(
        chat["6"]["profile"]["component_ms"]["routed_moe"] / chat["1"]["profile"]["component_ms"]["routed_moe"], 2
    )

    m1_steps = [e16["p0"][w]["1"]["profile"]["step_ms"] for w in ("math_reasoning-512", "short_code-512", "chat_prose-512", "long_code-4096", "long_code-16384")]
    v["p0_m1_min"] = fmt_num(min(m1_steps), 2)
    v["p0_m1_max"] = fmt_num(max(m1_steps), 2)

    # P1 tap scores (mean accepted tokens/round across math and code)
    for tap in ("A", "B", "C", "D", "E", "wrong"):
        v[f"tap_{tap}"] = fmt_num(p1["scores"][tap]["e"], 2)
    v["tap_A_math"] = fmt_num(p1["scores"]["A"]["math"], 2)
    v["tap_A_code"] = fmt_num(p1["scores"]["A"]["code"], 2)
    v["tap_margin"] = fmt_num(p1["margin"], 3)
    return e16


def _collect_exp17(v: dict[str, Any]) -> dict[str, Any]:
    e17 = _src(EXP17_SUMMARY, "m_star,drafter_star,winner_tap,width_sweep,pairwise_ab,tier1,tier2")
    require(e17["m_star"] == 6, f"Exp 17 m_star != 6: {e17['m_star']}")
    require(e17["drafter_star"] == "bf16", f"Exp 17 drafter_star != bf16: {e17['drafter_star']}")
    require(e17["winner_tap"] == "A", f"Exp 17 winner_tap != A: {e17['winner_tap']}")
    require(e17["tier1"]["passed"] is True, "Exp 17 Tier 1 failed")

    ws = e17["width_sweep"]
    for m in ("2", "4", "6", "8"):
        v[f"e17_m{m}_pri"] = fmt_num(ws[m]["primary_pooled_decode_tps"], 2)
        v[f"e17_m{m}_chat"] = fmt_num(ws[m]["chat_prose_decode_tps"], 2)
        mw = ws[m]["workloads"]["math_reasoning-512"]
        cw = ws[m]["workloads"]["chat_prose-512"]
        v[f"e17_m{m}_me"] = fmt_num(mw["e"], 2)
        v[f"e17_m{m}_mv"] = fmt_num(mw["verify_ms"], 2)
        v[f"e17_m{m}_md"] = fmt_num(mw["draft_ms"], 2)
        v[f"e17_m{m}_ce"] = fmt_num(cw["e"], 2)
        v[f"e17_m{m}_cv"] = fmt_num(cw["verify_ms"], 2)

    pa = e17["pairwise_ab"]
    eb = pa["eightbit_vs_bf16"]["primary"]
    fr = pa["frspec_vs_drafter"]["primary"]
    v["e17_8bit_a"] = fmt_num(eb["a_pooled_decode_tps"], 2)
    v["e17_8bit_b"] = fmt_num(eb["b_pooled_decode_tps"], 2)
    v["e17_8bit_geo"] = _ratio_fmt(eb["geo_mean_ratio"], 3)
    v["e17_8bit_ci"] = _ci_fmt(eb["ci95_low"], eb["ci95_high"], 3)
    fr_gain = (fr["geo_mean_ratio"] - 1.0) * 100.0
    v["e17_fr_a"] = fmt_num(fr["a_pooled_decode_tps"], 2)
    v["e17_fr_b"] = fmt_num(fr["b_pooled_decode_tps"], 2)
    v["e17_frspec_gain"] = pct(fr_gain, 2)
    v["e17_frspec_geo"] = _ratio_fmt(fr["geo_mean_ratio"], 3)
    v["e17_frspec_ci"] = _ci_fmt(fr["ci95_low"], fr["ci95_high"], 3)
    v["e17_stock_base_tps"] = fmt_num(pa["winner_vs_stock"]["primary"]["a_pooled_decode_tps"], 2)
    v["e17_win_tps"] = fmt_num(pa["winner_vs_stock"]["primary"]["b_pooled_decode_tps"], 2)
    v["e17_win_geo"] = _ratio_fmt(pa["winner_vs_stock"]["primary"]["geo_mean_ratio"], 3)

    cal = e17["tier2"]["stock-6"]["calibration"]
    v["e17_cal_kl"] = fmt_num(cal["kl_mean"], 5)
    v["e17_cal_flip"] = f"{cal['flip_050_rate'] * 100:.3f}%"
    v["e17_cal_mis"] = f"{cal['mismatch_rate'] * 100:.2f}%"
    v["e17_cal_pos"] = f"{cal['positions']:,}"

    CHARTS["12"] = {
        "title": "DFlash 2 width sweep · Experiment 17 (tok/s)",
        "labels": ["m = 2", "m = 4", "m = 6 (locked)", "m = 8"],
        "data": [
            [round(ws[m]["primary_pooled_decode_tps"], 2), round(ws[m]["chat_prose_decode_tps"], 2)]
            for m in ("2", "4", "6", "8")
        ],
        "first": ["Primary", "Chat"],
        "fmt": ".2f",
        "ref": 0,
        "domain": [0, 82],
        "ticks": [40, 80],
    }
    return e17


def _collect_exp18(v: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    conf = _src(f"{EXP18_CONFIRM_DIR}/comparison.json", "arm_a,arm_b,max_control_noise,meets_timing_threshold,statistics")
    conf_g = _src(f"{EXP18_CONFIRM_DIR}/guard.json", "ok,violations")
    conf_p = _src(f"{EXP18_CONFIRM_DIR}/parity.json", "passed,tests")
    _check_guard(conf_g, "Exp 18 confirm")
    _check_parity(conf_p, "Exp 18 confirm", 38)
    require(conf["meets_timing_threshold"] is True, "Exp 18 confirm timing threshold failed")

    turb = _src(f"{EXP18_TURBO_DIR}/comparison.json", "arm_a,arm_b,max_control_noise,meets_timing_threshold,statistics")
    turb_g = _src(f"{EXP18_TURBO_DIR}/guard.json", "ok,violations")
    turb_p = _src(f"{EXP18_TURBO_DIR}/parity.json", "passed,tests")
    _check_guard(turb_g, "Exp 18 turbo")
    _check_parity(turb_p, "Exp 18 turbo", 42)
    require(turb["meets_timing_threshold"] is True, "Exp 18 turbo timing threshold failed")

    cp = conf["statistics"]["primary"]
    tp = turb["statistics"]["primary"]
    wmap = (
        ("math_reasoning-512", "math"),
        ("short_code-512", "sc"),
        ("long_code-4096", "lc4"),
        ("long_code-16384", "lc16"),
        ("chat_prose-512", "chat"),
    )
    v["e18c_a"] = fmt_num(cp["a_pooled_decode_tps"], 2)
    v["e18c_b"] = fmt_num(cp["b_pooled_decode_tps"], 2)
    v["e18c_geo"] = _ratio_fmt(cp["geo_mean_ratio"], 3)
    v["e18c_ci"] = _ci_fmt(cp["ci95_low"], cp["ci95_high"], 3)
    v["e18c_wb_ci"] = _ci_fmt(conf["statistics"]["workload_bootstrap"]["ci95_low"], conf["statistics"]["workload_bootstrap"]["ci95_high"], 3)
    v["e18c_noise"] = f"{conf['max_control_noise'] * 100:.2f}%"
    v["e18c_parity"] = str(len(conf_p["tests"]))
    for wkey, tag in wmap:
        d = conf["statistics"]["per_workload"][wkey]
        v[f"e18c_{tag}_a"] = fmt_num(d["a_mean_decode_tps"], 2)
        v[f"e18c_{tag}_b"] = fmt_num(d["b_mean_decode_tps"], 2)
        v[f"e18c_{tag}_x"] = _ratio_fmt(d["geo_mean_ratio"], 3)

    v["e18t_a"] = fmt_num(tp["a_pooled_decode_tps"], 2)
    v["e18t_b"] = fmt_num(tp["b_pooled_decode_tps"], 2)
    v["e18t_geo"] = _ratio_fmt(tp["geo_mean_ratio"], 3)
    v["e18t_ci"] = _ci_fmt(tp["ci95_low"], tp["ci95_high"], 3)
    v["e18t_wb_ci"] = _ci_fmt(turb["statistics"]["workload_bootstrap"]["ci95_low"], turb["statistics"]["workload_bootstrap"]["ci95_high"], 3)
    v["e18t_noise"] = f"{turb['max_control_noise'] * 100:.2f}%"
    v["e18t_parity"] = str(len(turb_p["tests"]))
    for wkey, tag in wmap:
        d = turb["statistics"]["per_workload"][wkey]
        v[f"e18t_{tag}_a"] = fmt_num(d["a_mean_decode_tps"], 2)
        v[f"e18t_{tag}_b"] = fmt_num(d["b_mean_decode_tps"], 2)
        v[f"e18t_{tag}_x"] = _ratio_fmt(d["geo_mean_ratio"], 3)
    return conf, turb


def _collect_exp19(v: dict[str, Any]) -> None:
    abl = _src(f"{EXP19_ABL_DIR}/ablations.json", "champion,drafter_probe,dcut_probe")
    abl_g = _src(f"{EXP19_ABL_DIR}/guard.json", "ok,violations")
    _check_guard(abl_g, "Exp 19 ablations")
    require(abl["drafter_probe"]["verdict"] == "REJECT 8bit", f"unexpected drafter verdict: {abl['drafter_probe']['verdict']}")
    require(abl["dcut_probe"]["verdict"] == "REJECT dcut", f"unexpected dcut verdict: {abl['dcut_probe']['verdict']}")
    require(abl["champion"]["label"] == "turbo-bf16-frspec-m6", "champion label mismatch")

    d8 = abl["drafter_probe"]["summary"]
    dc = abl["dcut_probe"]["summary"]
    v["abl8_a"] = fmt_num(d8["a_pooled_decode_tps"], 2)
    v["abl8_b"] = fmt_num(d8["b_pooled_decode_tps"], 2)
    v["abl8_geo"] = _ratio_fmt(d8["all"]["geo_mean_ratio"], 3)
    v["abl8_ci"] = _ci_fmt(d8["all"]["ci95_low"], d8["all"]["ci95_high"], 3)
    v["abld_a"] = fmt_num(dc["a_pooled_decode_tps"], 2)
    v["abld_b"] = fmt_num(dc["b_pooled_decode_tps"], 2)
    v["abld_geo"] = _ratio_fmt(dc["all"]["geo_mean_ratio"], 3)
    v["abld_ci"] = _ci_fmt(dc["all"]["ci95_low"], dc["all"]["ci95_high"], 3)

    # Scaling & prefill hygiene A/B
    sc = _src(f"{EXP19_SCAL_DIR}/scaling.json", "hygiene_ab,scaling")
    sc_g = _src(f"{EXP19_SCAL_DIR}/guard.json", "ok,violations")
    _check_guard(sc_g, "Exp 19 scaling")
    hyg = {row["context"]: row for row in sc["hygiene_ab"]}
    v["hyg16_leg"] = fmt_num(hyg[16384]["legacy_ttft_ms"] / 1000.0, 2)
    v["hyg16_new"] = fmt_num(hyg[16384]["hygiene_ttft_ms"] / 1000.0, 2)
    v["hyg16_ratio"] = _ratio_fmt(hyg[16384]["ttft_speedup"], 3)
    v["hyg32_leg"] = fmt_num(hyg[32768]["legacy_ttft_ms"] / 1000.0, 2)
    v["hyg32_new"] = fmt_num(hyg[32768]["hygiene_ttft_ms"] / 1000.0, 2)
    v["hyg32_ratio"] = _ratio_fmt(hyg[32768]["ttft_speedup"], 3)

    pri_rows = {row["context"]: row for row in sc["scaling"] if row["mode"] == "primary"}
    grd_rows = {row["context"]: row for row in sc["scaling"] if row["mode"] == "greedy"}
    v["sc_g512_c"] = fmt_num(grd_rows[512]["champion"]["decode_tps"], 2)
    v["sc_g512_s"] = fmt_num(grd_rows[512]["stock"]["decode_tps"], 2)
    v["sc_g512_x"] = _ratio_fmt(grd_rows[512]["champion"]["decode_tps"] / grd_rows[512]["stock"]["decode_tps"], 2)
    v["sc_p512_s"] = fmt_num(pri_rows[512]["stock"]["decode_tps"], 2)
    v["sc_p512_c"] = fmt_num(pri_rows[512]["champion"]["decode_tps"], 2)
    v["sc_p32_s"] = fmt_num(pri_rows[32768]["stock"]["decode_tps"], 2)
    v["sc_p32_c"] = fmt_num(pri_rows[32768]["champion"]["decode_tps"], 2)
    mems = [pri_rows[ctx]["champion"]["gpu_in_use_gb_max"] for ctx in (512, 4096, 8192, 16384, 32768)]
    all_mems = [row["champion"]["gpu_in_use_gb_max"] for row in sc["scaling"]]
    all_freqs = [row["champion"]["gpu_freq_mhz_mean"] for row in sc["scaling"]]
    v["sc_mem_lo"] = fmt_num(min(all_mems), 2)
    v["sc_mem_hi"] = fmt_num(max(all_mems), 2)
    v["sc_mem_delta"] = fmt_num(max(mems) - min(mems), 2)
    v["sc_freq_lo"] = f"{min(all_freqs):.0f}"
    v["sc_freq_hi"] = f"{max(all_freqs):.0f}"
    ctx_labels = [(512, "512"), (4096, "4K"), (8192, "8K"), (16384, "16K"), (32768, "32K")]
    for ctx, tag in ctx_labels:
        r = pri_rows[ctx]
        rc = r["champion"]
        v[f"sc_{tag}_s"] = fmt_num(r["stock"]["decode_tps"], 2)
        v[f"sc_{tag}_c"] = fmt_num(rc["decode_tps"], 2)
        v[f"sc_{tag}_x"] = _ratio_fmt(rc["decode_tps"] / r["stock"]["decode_tps"], 2)
        v[f"sc_{tag}_m"] = fmt_num(rc["gpu_in_use_gb_max"], 2)
        v[f"sc_{tag}_g"] = fmt_num(grd_rows[ctx]["champion"]["decode_tps"], 2)
        v[f"sc_{tag}_d"] = fmt_num(rc["median_draft_ms"], 2)
        v[f"sc_{tag}_v"] = fmt_num(rc["median_verify_ms"], 2)
        v[f"sc_{tag}_epr"] = fmt_num(rc["mean_emitted_per_round"], 2)
        v[f"sc_{tag}_ttft"] = fmt_num(rc["ttft_ms"] / 1000.0, 2)
        v[f"sc_{tag}_mhz"] = f"{rc['gpu_freq_mhz_mean']:.0f}"

    CHARTS["13"] = {
        "title": "Context scaling · T=1, seed 42 (tok/s)",
        "labels": ["512 tokens", "4,096 tokens", "8,192 tokens", "16,384 tokens", "32,768 tokens"],
        "data": [
            [round(pri_rows[ctx]["stock"]["decode_tps"], 2), round(pri_rows[ctx]["champion"]["decode_tps"], 2)]
            for ctx, _ in ctx_labels
        ],
        "first": ["Stock m=1", "Champion"],
        "fmt": ".2f",
        "ref": 0,
        "domain": [0, 115],
        "ticks": [50, 100],
    }

    # Champion 35/35 ABBA
    ch = _src(f"{EXP19_CHAMP_DIR}/comparison.json", "arm_a,arm_b,max_control_noise,statistics")
    ch_g = _src(f"{EXP19_CHAMP_DIR}/guard.json", "ok,violations")
    ch_p = _src(f"{EXP19_CHAMP_DIR}/parity.json", "passed,tests")
    _check_guard(ch_g, "Exp 19 champion")
    _check_parity(ch_p, "Exp 19 champion", 42)
    st = ch["statistics"]
    require(st["promotes_plus3pct"] is True, "Exp 19 champion did not pass +3% rule")
    require(ch["max_control_noise"] < 0.01, f"Exp 19 champion control noise >= 1%: {ch['max_control_noise']}")
    require(st["primary"]["n"] == 20 and st["all"]["n"] == 25, "Exp 19 champion block counts mismatch")

    v["ch_a"] = fmt_num(st["primary"]["a_pooled_decode_tps"], 2)
    v["ch_b"] = fmt_num(st["primary"]["b_pooled_decode_tps"], 2)
    v["ch_geo"] = _ratio_fmt(st["primary"]["geo_mean_ratio"], 3)
    v["ch_ci"] = _ci_fmt(st["primary"]["ci95_low"], st["primary"]["ci95_high"], 3)
    v["ch_wb_ci"] = _ci_fmt(st["workload_bootstrap"]["ci95_low"], st["workload_bootstrap"]["ci95_high"], 3)
    v["ch_all_geo"] = _ratio_fmt(st["all"]["geo_mean_ratio"], 3)
    v["ch_all_ci"] = _ci_fmt(st["all"]["ci95_low"], st["all"]["ci95_high"], 3)
    v["ch_noise"] = f"{ch['max_control_noise'] * 100:.3f}%"
    v["ch_parity"] = str(len(ch_p["tests"]))

    pw = st["per_workload"]
    w_order = [
        ("math_reasoning-512", "math", "Math (512)"),
        ("short_code-512", "sc", "Short code (512)"),
        ("long_code-4096", "lc4", "Long code (4K)"),
        ("long_code-16384", "lc16", "Long code (16K)"),
        ("chat_prose-512", "chat", "Chat (512)"),
    ]
    for wkey, tag, _ in w_order:
        d = pw[wkey]
        v[f"ch_{tag}_a"] = fmt_num(d["a_mean_decode_tps"], 2)
        v[f"ch_{tag}_b"] = fmt_num(d["b_mean_decode_tps"], 2)
        v[f"ch_{tag}_x"] = _ratio_fmt(d["geo_mean_ratio"], 3)
        v[f"ch_{tag}_ci"] = _ci_fmt(d["ci95_low"], d["ci95_high"], 3)

    CHARTS["11"] = {
        "title": "Experiment 19 champion · 35/35 ABBA (tok/s)",
        "labels": [label for _, _, label in w_order] + ["Primary pooled"],
        "data": [
            [round(pw[wk]["a_mean_decode_tps"], 2), round(pw[wk]["b_mean_decode_tps"], 2)]
            for wk, _, _ in w_order
        ] + [[round(st["primary"]["a_pooled_decode_tps"], 2), round(st["primary"]["b_pooled_decode_tps"], 2)]],
        "first": ["Stock m=1", "Champion"],
        "fmt": ".2f",
        "ref": 100,
        "ref_label": "100",
        "ref_dashed": True,
        "domain": [0, 150],
        "ticks": [0, 50],
        "sep_before": 5,
    }

    # Quality (4-tier contract, kept unmodified with raw n=5 flag honest)
    qual = _src(f"{EXP19_QUAL_DIR}/quality.json", "all_tiers_passed,tier1,tier2,tier3,tier4")
    qual_g = _src(f"{EXP19_QUAL_DIR}/guard.json", "ok,violations")
    _check_guard(qual_g, "Exp 19 quality")
    require(qual["tier1"]["passed"] is True and len(qual["tier1"]["tests"]) == 42, "Exp 19 Tier 1 failed")
    require(qual["tier2"]["passed"] is True, "Exp 19 Tier 2 failed")
    require(qual["tier4"]["passed"] is True, "Exp 19 Tier 4 failed")
    require(qual["tier3"]["paired_excess_nll"]["primary"]["ci_high"] <= 0.05, "Exp 19 Tier 3 primary failed")
    require(qual["all_tiers_passed"] is False, "expected raw n=5 flag preserved in quality.json")

    t2 = qual["tier2"]
    t3 = qual["tier3"]
    t4 = qual["tier4"]
    v["q_t2_pos"] = f"{t2['summary']['positions']:,}"
    v["q_t2_ppl"] = pct(t2["pooled_rel_ppl_delta_pct"], 3)
    v["q_t2_kl"] = fmt_signed(t2["pooled_excess_kl"], 5)
    v["q_t2_flip"] = fmt_signed(t2["pooled_excess_flip_050_rate"], 5)
    for sp, tag in (("512", "512"), ("4096", "4k"), ("16384", "16k")):
        v[f"q_t2_{tag}_ppl"] = pct(t2["spans"][sp]["rel_ppl_delta_pct"], 3)
        v[f"q_t2_{tag}_kl"] = fmt_signed(t2["excess_by_span"][sp]["excess_kl"], 5)

    p3 = t3["paired_excess_nll"]["primary"]
    r3 = t3["paired_excess_nll"]["raw"]
    v["q_t3_pri_mean"] = fmt_signed(p3["mean"], 4)
    v["q_t3_pri_ci"] = _signed_ci_fmt(p3["ci_low"], p3["ci_high"], 4)
    v["q_t3_mis"] = f"{t3['mismatch_rate'] * 100:.2f}%"
    v["q_t3_base_mis"] = f"{t3['baseline_calibration']['mismatch_rate'] * 100:.2f}%"
    v["q_t3_flip"] = f"{t3['flip_050_rate'] * 100:.2f}%"
    v["q_t3_base_flip"] = f"{t3['baseline_calibration']['flip_050_rate'] * 100:.2f}%"
    v["q_t3_raw5_mean"] = fmt_signed(r3["mean"], 4)
    v["q_t3_raw5_lo"] = fmt_signed(r3["ci_low"], 4)
    v["q_t3_raw5_hi"] = fmt_signed(r3["ci_high"], 4)

    vm = t4["visible_math"]
    require(vm["answers_match"] is True, "visible math mismatch")
    v["q_t4_ans"] = str(vm["champion"]["extracted"])
    v["q_t4_st_tps"] = fmt_num(vm["stock"]["decode_tps"], 2)
    v["q_t4_ch_tps"] = fmt_num(vm["champion"]["decode_tps"], 2)
    v["q_t4_x"] = _ratio_fmt(vm["champion"]["decode_tps"] / vm["stock"]["decode_tps"], 2)
    ov = t4["overall"]["bootstrap"]
    mc = t4["overall"]["mcnemar"]
    v["q_t4_n"] = str(ov["n"])
    v["q_t4_a"] = str(ov["a_pass_count"])
    v["q_t4_b"] = str(ov["b_pass_count"])
    v["q_t4_pp"] = fmt_signed(ov["delta_pp"], 1) + " pp"
    v["q_t4_p2"] = fmt_num(mc["p_two_sided"], 1)
    v["q_t4_pdeg"] = fmt_num(mc["p_degrade_one_sided"], 1)
    for cat, tag in (("knowledge", "know"), ("math", "math"), ("instruction", "inst"), ("coding", "code"), ("long_context", "lctx")):
        cb = t4["by_category"][cat]["bootstrap"]
        v[f"q_t4_{tag}"] = f"{cb['a_pass_count']}/{cb['n']} → {cb['b_pass_count']}/{cb['n']}"

    # Identify discordant Tier 4 item from JSONL
    t4_raw = _src(EXP19_TIER4_ITEMS, "item_id,stock.grade.passed,champion.grade.passed")
    discordant = []
    for line in t4_raw.splitlines():
        item = json.loads(line)
        if item["stock"]["grade"]["passed"] != item["champion"]["grade"]["passed"]:
            discordant.append(item["item_id"])
    require(len(discordant) == 1, f"expected 1 discordant Tier 4 item, found {discordant}")
    v["q_t4_disc_id"] = discordant[0]

    # Raw 5-seed verification probe (n=25)
    rp = _src(f"{EXP19_RAW_DIR}/raw_probe.json", "n_pairs,overall,per_workload,raw_null_consistent,raw_non_inferior")
    rp_g = _src(f"{EXP19_RAW_DIR}/guard.json", "ok,violations")
    _check_guard(rp_g, "Exp 19 raw_probe")
    require(rp["n_pairs"] == 25, f"raw_probe n_pairs != 25: {rp['n_pairs']}")
    require(rp["raw_null_consistent"] is True, "raw_probe expected null-consistent overall")
    require(rp["raw_non_inferior"] is False, "raw_probe expected non-inferior=False")

    rpo = rp["overall"]
    v["rp_n"] = str(rp["n_pairs"])
    v["rp_mean"] = fmt_signed(rpo["mean"], 4)
    v["rp_ci"] = _signed_ci_fmt(rpo["ci_low"], rpo["ci_high"], 4)
    v["rp_a_nll"] = fmt_num(rp["a_mean_nll"], 4)
    v["rp_b_nll"] = fmt_num(rp["b_mean_nll"], 4)

    rp_order = [
        ("short_code-512", "sc", "Short code (512)"),
        ("math_reasoning-512", "math", "Math (512)"),
        ("chat_prose-512", "chat", "Chat (512)"),
        ("long_code-16384", "lc16", "Long code (16K)"),
        ("long_code-4096", "lc4", "Long code (4K)"),
    ]
    for wkey, tag, _ in rp_order:
        d = rp["per_workload"][wkey]["excess_nll"]
        v[f"rp_{tag}_m"] = fmt_signed(d["mean"], 4)
        v[f"rp_{tag}_ci"] = _signed_ci_fmt(d["ci_low"], d["ci_high"], 4)

    CHARTS["14"] = {
        "title": "Raw verification probe · excess NLL (n=25, T=1, top_p=1)",
        "kind": "diverging",
        "labels": [label for _, _, label in rp_order] + ["Overall (n=25)"],
        "data": [[round(rp["per_workload"][wk]["excess_nll"]["mean"], 3)] for wk, _, _ in rp_order]
        + [[round(rpo["mean"], 3)]],
        "ci": [
            [round(rp["per_workload"][wk]["excess_nll"]["ci_low"], 3), round(rp["per_workload"][wk]["excess_nll"]["ci_high"], 3)]
            for wk, _, _ in rp_order
        ] + [[round(rpo["ci_low"], 3), round(rpo["ci_high"], 3)]],
        "row_tones": ["teal", "teal", "teal", "teal", "crimson", "ink"],
        "first": ["Excess NLL"],
        "fmt": "+.3f",
        "ref": 0,
        "ref_label": "0",
        "ref_dashed": True,
        "domain": [-0.42, 0.76],
        "ticks": [-0.4, 0.7],
        "sep_before": 5,
        "pdf_pitch": 18,
    }

    # Cross-check exp19_summary.json agrees with primary runs
    e19s = _src(EXP19_SUMMARY, "champion,all_tiers_passed,champion_stats,raw_probe")
    require(e19s["champion"]["label"] == "turbo-bf16-frspec-m6", "exp19_summary champion mismatch")
    require(e19s["all_tiers_passed"] is False, "exp19_summary all_tiers_passed mismatch")
    require(e19s["raw_probe"]["raw_null_consistent"] is True, "exp19_summary raw_probe mismatch")


def collect() -> tuple[dict[str, dict[str, str]], dict[str, Any], dict[str, dict[str, Any]]]:
    SOURCES.clear()
    VALUES.clear()
    CHARTS.clear()
    _collect_exp16(VALUES)
    _collect_exp17(VALUES)
    _collect_exp18(VALUES)
    _collect_exp19(VALUES)
    VALUES["source_count"] = str(len(SOURCES))
    return SOURCES, VALUES, CHARTS


if __name__ == "__main__":
    s, vals, ch = collect()
    print(f"Verified {len(s)} source files, {len(vals)} values, {len(ch)} charts.")
