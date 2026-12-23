"""Verify and extract canonical Exp 16–19 measurements for Qwen4-35B-A3B on Metal.

Reads only archived JSON runs under experiments/16..19. Zero inference, zero GPU,
zero external dependencies. Every displayed figure and claim is cross-checked
against guard, parity, and statistical invariants before publication.
"""
from __future__ import annotations

import hashlib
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
EXP19_SCAL_EARLY_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T112331Z-scaling"
EXP19_SCAL_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T113610Z-scaling"
EXP19_CHAMP_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T114814Z-champion"
EXP19_QUAL_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T123023Z-quality"
EXP19_RAW_DIR = "experiments/19-qwen4-context-and-qa/runs/20261220T155451Z-raw_probe"
EXP19_SUMMARY = "experiments/19-qwen4-context-and-qa/runs/exp19_summary.json"
EXP19_TIER4_ITEMS = f"{EXP19_QUAL_DIR}/tier4_items.jsonl"
CHECKPOINT_EXTRACT = "docs/paper/qwen4/checkpoint_extract.json"
INK_CHAT_SCRIPT = "experiments/11-m3max-turbo-v2-v3/scripts/diagnose_chat_followup.py"

SOURCES: dict[str, dict[str, str]] = {}
VALUES: dict[str, Any] = {}
CHARTS: dict[str, dict[str, Any]] = {}
GUARD_VERDICTS: list[dict[str, Any]] = []


def _src(rel: str, selector: str) -> Any:
    return load_source(TPS_ROOT, rel, selector, SOURCES)


def _check_guard(data: dict[str, Any], name: str, rel: str = "") -> None:
    require(data.get("ok") is True, f"{name} guard failed: {data}")
    require(data.get("violations") == [], f"{name} guard violations: {data.get('violations')}")
    GUARD_VERDICTS.append(
        {"stage": name, "path": rel, "ok": bool(data["ok"]), "violations": len(data["violations"])}
    )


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
        v[f"p0_m{m}_moe_floor"] = fmt_num(row["union_moe_floor_ms"], 2)
        v[f"p0_m{m}_gdn"] = fmt_num(c["gdn"], 2)
        v[f"p0_m{m}_hc"] = fmt_num(c["hc"], 2)
        v[f"p0_m{m}_qsa"] = fmt_num(c["qsa"], 2)
        v[f"p0_m{m}_lm"] = fmt_num(c["lm_head"], 2)
        v[f"p0_m{m}_ple"] = fmt_num(c["ple"], 2)
        v[f"p0_m{m}_other"] = fmt_num(other, 2)
    v["p0_m6_moe_mult"] = _ratio_fmt(
        chat["6"]["profile"]["component_ms"]["routed_moe"] / chat["1"]["profile"]["component_ms"]["routed_moe"], 2
    )
    moe6 = float(chat["6"]["profile"]["component_ms"]["routed_moe"])
    floor6 = float(chat["6"]["union_moe_floor_ms"])
    moe16 = float(chat["16"]["profile"]["component_ms"]["routed_moe"])
    floor16 = float(chat["16"]["union_moe_floor_ms"])
    v["p0_m6_moe_gap"] = fmt_num(moe6 - floor6, 2)
    v["p0_m6_moe_ratio"] = _ratio_fmt(moe6 / floor6, 2)
    v["p0_m16_moe_ratio"] = _ratio_fmt(moe16 / floor16, 2)

    m1_steps = [e16["p0"][w]["1"]["profile"]["step_ms"] for w in ("math_reasoning-512", "short_code-512", "chat_prose-512", "long_code-4096", "long_code-16384")]
    v["p0_m1_min"] = fmt_num(min(m1_steps), 2)
    v["p0_m1_max"] = fmt_num(max(m1_steps), 2)
    max_unacc = 0.0
    for m in ("1", "6", "16"):
        p = chat[m]["profile"]
        res = p["step_ms"] - sum(p["component_ms"].values())
        v[f"p0_m{m}_res"] = fmt_signed(res, 2) + " ms"
        max_unacc = max(max_unacc, abs(p["unaccounted_fraction"]))
    v["p0_max_unacc"] = f"{max_unacc * 100:.1f}%"

    # P1 tap scores (mean accepted tokens/round across math and code)
    tap_m = e16.get("tap_measurements") or {}
    tap_round_counts = {
        int(row["rounds"])
        for wl_map in tap_m.values()
        for row in wl_map.values()
        if isinstance(row, dict) and "rounds" in row
    }
    require(tap_round_counts == {8}, f"unexpected Exp 16 tap rounds: {tap_round_counts}")
    v["e16_tap_rounds"] = str(next(iter(tap_round_counts)))
    for tap in ("A", "B", "C", "D", "E", "wrong"):
        v[f"tap_{tap}"] = fmt_num(p1["scores"][tap]["e"], 2)
    v["tap_A_math"] = fmt_num(p1["scores"]["A"]["math"], 2)
    v["tap_A_code"] = fmt_num(p1["scores"]["A"]["code"], 2)
    v["tap_A_3"] = fmt_num(p1["scores"]["A"]["e"], 3)
    v["tap_E_3"] = fmt_num(p1["scores"]["E"]["e"], 3)
    v["tap_margin"] = fmt_num(p1["margin"], 3)
    v["tap_lead_pct"] = f"{p1['margin'] * 100:.1f}%"

    # Extract org/repo and 40-char snapshot revision from locked checkpoint_audit paths (no /Users prefix).
    def _hf_id(raw_path: str) -> tuple[str, str]:
        parts = Path(raw_path).parts
        hub_idx = parts.index("hub")
        repo_dir = parts[hub_idx + 1]  # models--org--repo
        org, repo = repo_dir.removeprefix("models--").split("--", 1)
        snap = parts[hub_idx + 3]
        return f"{org}/{repo}", snap

    t_repo, t_sha = _hf_id(tgt["path"])
    bf_repo, bf_sha = _hf_id(bf_d["path"])
    b8_repo, b8_sha = _hf_id(b8_d["path"])
    v["tgt_repo"] = t_repo
    v["tgt_sha"] = t_sha
    v["drafter_bf16_repo"] = bf_repo
    v["drafter_bf16_sha"] = bf_sha
    v["drafter_8b_repo"] = b8_repo
    v["drafter_8b_sha"] = b8_sha
    ext = _src(CHECKPOINT_EXTRACT, "target_repo,target_sha,tensor_bytes,file_bytes,index_sha256,tokenizer_sha256")
    require(ext["target_repo"] == t_repo and ext["target_sha"] == t_sha, "checkpoint_extract target mismatch")
    tensor_bytes = int(ext["tensor_bytes"])
    file_bytes = int(ext["file_bytes"])
    require(tensor_bytes > 40_000_000_000 and file_bytes >= tensor_bytes, "checkpoint_extract byte counts invalid")
    v["tgt_tensor_bytes"] = f"{tensor_bytes:,}"
    v["tgt_file_bytes"] = f"{file_bytes:,}"
    v["tgt_disk_gb"] = fmt_num(file_bytes / 1e9, 2)
    v["tgt_disk_gib"] = fmt_num(file_bytes / (1024**3), 2)
    v["e16_bf16_bytes_gib"] = fmt_num(_chk(bf_d, "payload_matches_roofline")["bytes"] / (1024**3), 2)
    v["e16_8b_bytes_gib"] = fmt_num(_chk(b8_d, "payload_matches_roofline")["bytes"] / (1024**3), 2)
    ink_cf = _src(
        "experiments/11-m3max-turbo-v2-v3/runs/20261130T193653Z-chat-followup/summary.json",
        "channels.direct (Inkling visible-prose cross-series comparison)",
    )
    ink_script = _src(INK_CHAT_SCRIPT, "top_p=1.0, top_k=0")
    require("top_p=1.0" in ink_script and "top_k=0" in ink_script, "Inkling chat-followup sampler mismatch")
    v["ink_top_p"] = "1.0"
    v["ink_top_k"] = "0"
    direct_t0 = [r["decode_tps"] for r in ink_cf["channels"]["direct"] if r.get("seed") is None]
    direct_cp_t1 = [
        r["decode_tps"]
        for r in ink_cf["channels"]["direct"]
        if r["workload"] == "chat_prose" and r.get("seed") is not None
    ]
    direct_cp_t0 = next(
        r["decode_tps"]
        for r in ink_cf["channels"]["direct"]
        if r["workload"] == "chat_prose" and r.get("seed") is None
    )
    require(len(direct_t0) == 4 and len(direct_cp_t1) == 5, "Inkling chat-followup counts")
    v["ink_vis_min"] = fmt_num(min(direct_t0), 2)
    v["ink_vis_max"] = fmt_num(max(direct_t0), 2)
    v["ink_vis_mean"] = fmt_num(sum(direct_t0) / len(direct_t0), 2)
    v["ink_vis_chat_t0"] = fmt_num(direct_cp_t0, 2)
    v["ink_vis_t1"] = fmt_num(sum(direct_cp_t1) / len(direct_cp_t1), 2)
    pw_man = _src("bench/tps-suite/manifests/primary_workloads.json", "workloads")
    pw_lens = {
        (row["name"], row.get("target_context")): int(row["token_count"])
        for row in pw_man["workloads"]
        if row["name"] in ("short_code", "long_code", "math_reasoning", "chat_prose")
    }
    v["pw_sc_tok"] = f"{pw_lens[('short_code', 512)]:,}"
    v["pw_lc4_tok"] = f"{pw_lens[('long_code', 4096)]:,}"
    v["pw_lc16_tok"] = f"{pw_lens[('long_code', 16384)]:,}"
    v["pw_math_tok"] = f"{pw_lens[('math_reasoning', 512)]:,}"
    v["pw_chat_tok"] = f"{pw_lens[('chat_prose', 512)]:,}"
    return e16


def _collect_exp17(v: dict[str, Any]) -> dict[str, Any]:
    e17 = _src(EXP17_SUMMARY, "m_star,drafter_star,winner_tap,width_sweep,pairwise_ab,blocks,tier1,tier2")
    require(e17["m_star"] == 6, f"Exp 17 m_star != 6: {e17['m_star']}")
    require(e17["drafter_star"] == "bf16", f"Exp 17 drafter_star != bf16: {e17['drafter_star']}")
    require(e17["winner_tap"] == "A", f"Exp 17 winner_tap != A: {e17['winner_tap']}")
    require(e17["tier1"]["passed"] is True, "Exp 17 Tier 1 failed")
    require(len(e17["blocks"]) == 35, "Exp 17 direct block count != 35")
    require(
        all(b["arm_b"]["label"] == "bf16-m6" and b["arm_b"]["frspec"] is False for b in e17["blocks"]),
        "Exp 17 direct winner_vs_stock blocks must be bf16-m6 with frspec=False",
    )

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
    v["e17_8bit_min"] = _ratio_fmt(eb["min_ratio"], 3)
    e17_t3 = e17["stages"][1]["tier3"]
    require(e17_t3["passed"] is False, "expected Exp 17 8-bit drafter tier3.passed=False")
    e17_t3_pri = e17_t3["paired_excess_nll"]["primary"]
    v["e17_8bit_t3_mean"] = fmt_signed(e17_t3_pri["mean"], 4)
    v["e17_8bit_t3_ci"] = _signed_ci_fmt(e17_t3_pri["ci_low"], e17_t3_pri["ci_high"], 4)
    v["e17_8bit_t3_ub"] = fmt_signed(e17_t3_pri["ci_high"], 4)
    max_fr_b_drift = max(
        abs(r["runs"]["B1"]["decode_tps"] - r["runs"]["B2"]["decode_tps"])
        / max(r["runs"]["B1"]["decode_tps"], r["runs"]["B2"]["decode_tps"])
        * 100.0
        for r in e17["ab_frspec_rows"]
    )
    v["e17_fr_b_drift"] = f"{max_fr_b_drift:.2f}%"
    fr_gain = (fr["geo_mean_ratio"] - 1.0) * 100.0
    v["e17_fr_a"] = fmt_num(fr["a_pooled_decode_tps"], 2)
    v["e17_fr_b"] = fmt_num(fr["b_pooled_decode_tps"], 2)
    v["e17_frspec_gain"] = pct(fr_gain, 2)
    v["e17_frspec_pooled_gain"] = pct((fr["b_pooled_decode_tps"] / fr["a_pooled_decode_tps"] - 1.0) * 100.0, 2)
    fr_a_tok = fr_b_tok = 0
    fr_a_s = fr_b_s = 0.0
    for row in e17["ab_frspec_rows"]:
        if row.get("mode") == "primary" and row["workload"] != "chat_prose-512":
            for sl, run in row["runs"].items():
                if sl.startswith("A"):
                    fr_a_tok += run["emitted_tokens"] - 1
                    fr_a_s += run["decode_s"]
                elif sl.startswith("B"):
                    fr_b_tok += run["emitted_tokens"] - 1
                    fr_b_s += run["decode_s"]
    v["e17_fr_tp_a"] = fmt_num(fr_a_tok / fr_a_s, 2)
    v["e17_fr_tp_b"] = fmt_num(fr_b_tok / fr_b_s, 2)
    v["e17_frspec_tok_pool_gain"] = pct(((fr_b_tok / fr_b_s) / (fr_a_tok / fr_a_s) - 1.0) * 100.0, 2)
    v["e17_frspec_geo"] = _ratio_fmt(fr["geo_mean_ratio"], 3)
    v["e17_frspec_ci"] = _ci_fmt(fr["ci95_low"], fr["ci95_high"], 3)
    v["e17_frspec_min"] = _ratio_fmt(fr["min_ratio"], 3)
    fr_all = pa["frspec_vs_drafter"]["all"]
    v["e17_fr_all_geo"] = _ratio_fmt(fr_all["geo_mean_ratio"], 3)
    v["e17_fr_all_ci"] = _ci_fmt(fr_all["ci95_low"], fr_all["ci95_high"], 3)
    fr_pw = pa["frspec_vs_drafter"]["per_workload"]
    v["e17_fr_chat_x"] = _ratio_fmt(fr_pw["chat_prose-512"]["geo_mean_ratio"], 3)
    v["e17_fr_lc16_x"] = _ratio_fmt(fr_pw["long_code-16384"]["geo_mean_ratio"], 3)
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
        "kind": "bar",
        "focal_idx": 0,
        "cell_tones": [["", ""], ["", ""], ["", ""], ["", "crimson"]],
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
    replay = _src("experiments/18-qwen4-kernel-fusion/runs/20261214T034458Z-replay/replay.json", "direct_match,measured_variant,selected_variant,promotable")
    require(replay["direct_match"] is False and replay["promotable"] is False, "Exp 18 replay direct_match expected False")
    require(replay["measured_variant"] == ["bf16", False] and replay["selected_variant"] == ["bf16", True], "Exp 18 replay variant mismatch")
    conf = _src(f"{EXP18_CONFIRM_DIR}/comparison.json", "arm_a,arm_b,max_control_noise,meets_timing_threshold,statistics")
    conf_g = _src(f"{EXP18_CONFIRM_DIR}/guard.json", "ok,violations")
    conf_p = _src(f"{EXP18_CONFIRM_DIR}/parity.json", "passed,tests")
    _check_guard(conf_g, "Exp 18 confirm", f"{EXP18_CONFIRM_DIR}/guard.json")
    _check_parity(conf_p, "Exp 18 confirm", 38)
    require(conf["meets_timing_threshold"] is True, "Exp 18 confirm timing threshold failed")

    turb = _src(f"{EXP18_TURBO_DIR}/comparison.json", "arm_a,arm_b,max_control_noise,meets_timing_threshold,statistics")
    turb_g = _src(f"{EXP18_TURBO_DIR}/guard.json", "ok,violations")
    turb_p = _src(f"{EXP18_TURBO_DIR}/parity.json", "passed,tests")
    _check_guard(turb_g, "Exp 18 turbo", f"{EXP18_TURBO_DIR}/guard.json")
    _check_parity(turb_p, "Exp 18 turbo", 42)
    require(turb["meets_timing_threshold"] is True, "Exp 18 turbo timing threshold failed")

    # Exp 18 drift-retry counts from run.progress.jsonl
    def _exp18_retries(run_dir: str, tag: str) -> tuple[int, int, int, int]:
        import re as _re
        raw_p = _src(f"{run_dir}/run.progress.jsonl", "block_attempt pair/valid/reasons/workload/tps")
        atts = [json.loads(l) for l in raw_p.splitlines() if l.strip()]
        atts = [e for e in atts if e.get("event") == "block_attempt"]
        acc_n = sum(bool(e.get("valid")) for e in atts)
        is_ctl = lambda e: isinstance(e.get("pair"), list) and len(e["pair"]) == 2 and str(e["pair"][1]).startswith("repeat-")
        rej_ctl = [e for e in atts if (not e.get("valid")) and is_ctl(e)]
        rej_cmp = [e for e in atts if (not e.get("valid")) and not is_ctl(e)]
        drifts = []
        for e in rej_ctl:
            for rsn in e.get("reasons") or []:
                m = _re.search(r"drift (\d+\.\d+)%", str(rsn))
                if m:
                    drifts.append(float(m.group(1)))
        v[f"{tag}_att_n"] = str(len(atts))
        v[f"{tag}_acc_n"] = str(acc_n)
        v[f"{tag}_rej_cmp_n"] = str(len(rej_cmp))
        v[f"{tag}_rej_ctl_n"] = str(len(rej_ctl))
        v[f"{tag}_rej_tot_n"] = str(len(rej_cmp) + len(rej_ctl))
        v[f"{tag}_ctl_max_drift"] = f"{max(drifts):.2f}%" if drifts else "0.00%"
        if tag == "e18t":
            nonchat_offsets = []
            for e in atts:
                if e.get("valid") and is_ctl(e) and e.get("workload") != "chat_prose-512":
                    tps = e["tps"]
                    mean_a = (float(tps["A1"]) + float(tps["A2"])) / 2.0
                    mean_b = (float(tps["B1"]) + float(tps["B2"])) / 2.0
                    nonchat_offsets.append(abs(mean_b - mean_a) / mean_a * 100.0)
            require(len(nonchat_offsets) == 4, f"expected 4 non-chat e18t controls, got {len(nonchat_offsets)}")
            max_nc = max(nonchat_offsets)
            require(abs(max_nc - 0.1915) < 0.005, f"unexpected e18t non-chat control max {max_nc}")
            v["e18t_nonchat_ctl_max"] = f"{max_nc:.3f}%"
        return len(atts), acc_n, len(rej_cmp), len(rej_ctl)

    c_tot, c_acc, c_rc, c_rt = _exp18_retries(EXP18_CONFIRM_DIR, "e18c")
    t_tot, t_acc, t_rc, t_rt = _exp18_retries(EXP18_TURBO_DIR, "e18t")
    require((c_tot, c_acc, c_rc, c_rt) == (51, 40, 5, 6), f"Exp 18 confirm retries {(c_tot, c_acc, c_rc, c_rt)}")
    require((t_tot, t_acc, t_rc, t_rt) == (55, 40, 14, 1), f"Exp 18 turbo retries {(t_tot, t_acc, t_rc, t_rt)}")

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
    _check_guard(abl_g, "Exp 19 ablations", f"{EXP19_ABL_DIR}/guard.json")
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

    # Earlier guarded scaling run (disclosed for completeness)
    sc_e = _src(f"{EXP19_SCAL_EARLY_DIR}/scaling.json", "scaling,hygiene_ab")
    sc_eg = _src(f"{EXP19_SCAL_EARLY_DIR}/guard.json", "ok,violations")
    _check_guard(sc_eg, "Exp 19 early scaling", f"{EXP19_SCAL_EARLY_DIR}/guard.json")
    epri = {row["context"]: row for row in sc_e["scaling"] if row["mode"] == "primary"}
    e_mems = [epri[ctx]["champion"]["gpu_in_use_gb_max"] for ctx in (512, 4096, 8192, 16384, 32768)]
    e_clks = [row["champion"]["gpu_freq_mhz_mean"] for row in sc_e["scaling"]]
    v["sc_early_mem_lo"] = fmt_num(min(e_mems), 2)
    v["sc_early_mem_hi"] = fmt_num(max(e_mems), 2)
    v["sc_early_mem_span"] = fmt_num(max(e_mems) - min(e_mems), 2)
    v["sc_early_clk_lo"] = f"{min(e_clks):.0f}"
    v["sc_early_clk_hi"] = f"{max(e_clks):.0f}"
    e8 = epri[8192]
    e8_tok = round(e8["champion"]["rounds"] * e8["champion"]["mean_emitted_per_round"])
    e8_grd = next(row for row in sc_e["scaling"] if row["mode"] == "greedy" and row["context"] == 8192)
    e512_p = epri[512]
    e512_tok = round(e512_p["champion"]["rounds"] * e512_p["champion"]["mean_emitted_per_round"])
    e8g_tok = round(e8_grd["champion"]["rounds"] * e8_grd["champion"]["mean_emitted_per_round"])
    eh32 = next(row for row in sc_e["hygiene_ab"] if row["context"] == 32768)
    eh32_s = eh32["slots"]
    ea1_g = float(eh32_s["A1"]["gpu_in_use_gb_max"])
    ea2_g = float(eh32_s["A2"]["gpu_in_use_gb_max"])
    ea_spread = abs(ea1_g - ea2_g)
    require(abs(ea_spread - 1.756) < 0.02, f"unexpected early 32K A1/A2 spread {ea_spread}")
    v["sc_early_h32_a1_gib"] = fmt_num(ea1_g, 2)
    v["sc_early_h32_a2_gib"] = fmt_num(ea2_g, 2)
    v["sc_early_h32_aa_spread"] = fmt_num(ea_spread, 2)
    v["sc_early_h32_a1_ttft"] = fmt_num(float(eh32_s["A1"]["ttft_ms"]) / 1000.0, 1)
    v["sc_early_h32_a2_ttft"] = fmt_num(float(eh32_s["A2"]["ttft_ms"]) / 1000.0, 1)
    v["sc_early_512_tok"] = str(e512_tok)
    v["sc_early_8k_grd_tok"] = str(e8g_tok)
    v["sc_early_h32_ratio"] = _ratio_fmt(eh32["ttft_speedup"], 3)
    v["sc_early_8k_ratio"] = _ratio_fmt(e8["champion"]["decode_tps"] / e8["stock"]["decode_tps"], 2)
    v["sc_early_8k_champ_tok"] = str(e8_tok)
    v["sc_early_8k_stock_rds"] = str(e8["stock"]["rounds"])
    e_full_ratios = [_ratio_fmt(epri[ctx]["champion"]["decode_tps"] / epri[ctx]["stock"]["decode_tps"], 2) for ctx in (4096, 16384, 32768)]
    v["sc_early_4k_x"], v["sc_early_16k_x"], v["sc_early_32k_x"] = e_full_ratios
    v["sc_early_full_ratios"] = f"{e_full_ratios[0]}, {e_full_ratios[1]}, and {e_full_ratios[2]}"

    # Rejected drift-retry attempts from run.progress.jsonl
    abl_prog = _src(f"{EXP19_ABL_DIR}/run.progress.jsonl", "block_attempt valid/reasons")
    ch_prog = _src(f"{EXP19_CHAMP_DIR}/run.progress.jsonl", "block_attempt pair/valid/reasons")
    abl_atts = [json.loads(l) for l in abl_prog.splitlines() if l.strip()]
    abl_atts = [e for e in abl_atts if e.get("event") == "block_attempt"]
    ch_atts = [json.loads(l) for l in ch_prog.splitlines() if l.strip()]
    ch_atts = [e for e in ch_atts if e.get("event") == "block_attempt"]
    abl_rej = sum(not e.get("valid") for e in abl_atts)
    abl_acc = sum(bool(e.get("valid")) for e in abl_atts)
    ch_rej_cmp = sum((not e.get("valid")) and e.get("pair") != ["stock-m1", "repeat-stock-m1"] for e in ch_atts)
    ch_rej_ctl = sum((not e.get("valid")) and e.get("pair") == ["stock-m1", "repeat-stock-m1"] for e in ch_atts)
    ch_acc_tot = sum(bool(e.get("valid")) for e in ch_atts)
    require(abl_rej == 15 and abl_acc == 18, f"ablations attempts {abl_rej}/{abl_acc}")
    require(ch_rej_cmp == 13 and ch_rej_ctl == 1 and ch_acc_tot == 40, f"champion attempts {ch_rej_cmp}+{ch_rej_ctl}/{ch_acc_tot}")
    v["abl_rej_n"] = str(abl_rej)
    v["abl_acc_n"] = str(abl_acc)
    v["ch_rej_cmp_n"] = str(ch_rej_cmp)
    v["ch_rej_ctl_n"] = str(ch_rej_ctl)
    v["ch_rej_tot_n"] = str(ch_rej_cmp + ch_rej_ctl)
    v["ch_acc_tot_n"] = str(ch_acc_tot)

    # Scaling & prefill hygiene A/B
    sc = _src(f"{EXP19_SCAL_DIR}/scaling.json", "hygiene_ab,scaling")
    sc_g = _src(f"{EXP19_SCAL_DIR}/guard.json", "ok,violations")
    _check_guard(sc_g, "Exp 19 scaling", f"{EXP19_SCAL_DIR}/guard.json")
    hyg = {row["context"]: row for row in sc["hygiene_ab"]}
    v["hyg16_leg"] = fmt_num(hyg[16384]["legacy_ttft_ms"] / 1000.0, 2)
    v["hyg16_new"] = fmt_num(hyg[16384]["hygiene_ttft_ms"] / 1000.0, 2)
    v["hyg16_ratio"] = _ratio_fmt(hyg[16384]["ttft_speedup"], 3)
    v["hyg16_leg_gb"] = fmt_num(hyg[16384]["legacy_peak_gb"], 2)
    v["hyg16_new_gb"] = fmt_num(hyg[16384]["hygiene_peak_gb"], 2)
    v["hyg32_leg"] = fmt_num(hyg[32768]["legacy_ttft_ms"] / 1000.0, 2)
    v["hyg32_new"] = fmt_num(hyg[32768]["hygiene_ttft_ms"] / 1000.0, 2)
    v["hyg32_ratio"] = _ratio_fmt(hyg[32768]["ttft_speedup"], 3)
    v["hyg32_leg_gb"] = fmt_num(hyg[32768]["legacy_peak_gb"], 2)
    v["hyg32_new_gb"] = fmt_num(hyg[32768]["hygiene_peak_gb"], 2)
    h32s = hyg[32768]["slots"]
    v["hyg32_aa_lo"] = fmt_num(min(h32s["A1"]["gpu_in_use_gb_max"], h32s["A2"]["gpu_in_use_gb_max"]), 2)
    v["hyg32_aa_hi"] = fmt_num(max(h32s["A1"]["gpu_in_use_gb_max"], h32s["A2"]["gpu_in_use_gb_max"]), 2)
    v["hyg32_aa_spread"] = fmt_num(abs(h32s["A1"]["gpu_in_use_gb_max"] - h32s["A2"]["gpu_in_use_gb_max"]), 2)
    v["hyg32_bb_spread"] = fmt_num(abs(h32s["B1"]["gpu_in_use_gb_max"] - h32s["B2"]["gpu_in_use_gb_max"]), 2)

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
    stock_mems = [pri_rows[ctx]["stock"]["gpu_in_use_gb_max"] for ctx in (512, 4096, 8192, 16384, 32768)]
    ratios = [pri_rows[ctx]["champion"]["decode_tps"] / pri_rows[ctx]["stock"]["decode_tps"] for ctx in (512, 4096, 8192, 16384, 32768)]
    all_mems = [row["champion"]["gpu_in_use_gb_max"] for row in sc["scaling"]]
    all_freqs = [row["champion"]["gpu_freq_mhz_mean"] for row in sc["scaling"]]
    pri_freqs = [row["champion"]["gpu_freq_mhz_mean"] for row in pri_rows.values()]
    v["sc_pri_freq_lo"] = f"{min(pri_freqs):.0f}"
    v["sc_pri_freq_hi"] = f"{max(pri_freqs):.0f}"
    v["sc_mem_lo"] = fmt_num(min(all_mems), 2)
    v["sc_mem_hi"] = fmt_num(max(all_mems), 2)
    v["sc_mem_delta"] = fmt_num(max(mems) - min(mems), 2)
    v["sc_t1_mem_lo"] = fmt_num(min(mems), 2)
    v["sc_t1_mem_hi"] = fmt_num(max(mems), 2)
    v["sc_t1_mem_span"] = fmt_num(max(mems) - min(mems), 2)
    v["sc_t1_mem_512_32k"] = fmt_signed(mems[-1] - mems[0], 2)
    v["sc_stock_mem_growth"] = fmt_signed(stock_mems[-1] - stock_mems[0], 2)
    v["sc_512_stock_gb"] = fmt_num(stock_mems[0], 2)
    v["sc_32k_stock_gb"] = fmt_num(stock_mems[-1], 2)
    v["sc_512_overhead_gb"] = fmt_signed(mems[0] - stock_mems[0], 2)
    v["sc_4k_overhead_gib"] = fmt_signed(mems[1] - stock_mems[1], 2)
    v["sc_8k_overhead_gib"] = fmt_signed(mems[2] - stock_mems[2], 2)
    v["sc_16k_overhead_gib"] = fmt_signed(mems[3] - stock_mems[3], 2)
    v["sc_32k_overhead_gb"] = fmt_signed(mems[-1] - stock_mems[-1], 2)
    hyg32_lo = min(hyg[32768]["legacy_peak_gb"], hyg[32768]["hygiene_peak_gb"])
    hyg32_hi = max(hyg[32768]["legacy_peak_gb"], hyg[32768]["hygiene_peak_gb"])
    v["sc_32k_hyg_range"] = f"{fmt_num(hyg32_lo, 2)}–{fmt_num(hyg32_hi, 2)}"
    v["sc_16k_grd_c_gib"] = fmt_num(grd_rows[16384]["champion"]["gpu_in_use_gb_max"], 2)
    v["sc_32k_grd_c_gib"] = fmt_num(grd_rows[32768]["champion"]["gpu_in_use_gb_max"], 2)
    v["sc_greedy_max_gib"] = fmt_num(max(row["champion"]["gpu_in_use_gb_max"] for row in grd_rows.values()), 2)
    v["sc_ratio_lo"] = _ratio_fmt(min(ratios), 2)
    v["sc_ratio_hi"] = _ratio_fmt(max(ratios), 2)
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
        "title": "Context scaling · T=1, seed 42 (tok/s and peak GPU memory)",
        "kind": "split_bar",
        "left_x": 100.0,
        "divider_x": 366.0,
        "labels": ["512 tokens", "4,096 tokens", "8,192 tokens", "16,384 tokens", "32,768 tokens"],
        "data": [
            [round(pri_rows[ctx]["stock"]["decode_tps"], 2), round(pri_rows[ctx]["champion"]["decode_tps"], 2)]
            for ctx, _ in ctx_labels
        ],
        "first": ["Stock", "Champ"],
        "fmt": ".2f",
        "panels": [
            {
                "title": "Decode speed at T=1 (tok/s)",
                "first": ["Stock", "Champ"],
                "val_w": 54.0,
                "data": [
                    [round(pri_rows[ctx]["stock"]["decode_tps"], 2), round(pri_rows[ctx]["champion"]["decode_tps"], 2)]
                    for ctx, _ in ctx_labels
                ],
                "fmt": ".2f",
                "ref": 0,
                "domain": [0, 115],
                "ticks": [50, 100],
            },
            {
                "title": "Peak GPU memory (GiB)",
                "first": ["Stock", "Champ"],
                "val_w": 54.0,
                "data": [
                    [round(pri_rows[ctx]["stock"]["gpu_in_use_gb_max"], 2), round(pri_rows[ctx]["champion"]["gpu_in_use_gb_max"], 2)]
                    for ctx, _ in ctx_labels
                ],
                "fmt": ".2f",
                "ref": 0,
                "domain": [0, 52],
                "ticks": [20, 40],
            },
        ],
    }

    # Champion 35/35 ABBA
    ch = _src(f"{EXP19_CHAMP_DIR}/comparison.json", "arm_a,arm_b,max_control_noise,statistics")
    ch_g = _src(f"{EXP19_CHAMP_DIR}/guard.json", "ok,violations")
    ch_p = _src(f"{EXP19_CHAMP_DIR}/parity.json", "passed,tests")
    _check_guard(ch_g, "Exp 19 champion", f"{EXP19_CHAMP_DIR}/guard.json")
    _check_parity(ch_p, "Exp 19 champion", 42)
    st = ch["statistics"]
    require(st["promotes_plus3pct"] is True, "Exp 19 champion did not pass +3% rule")
    require(ch["max_control_noise"] < 0.01, f"Exp 19 champion control noise >= 1%: {ch['max_control_noise']}")
    require(st["primary"]["n"] == 20 and st["all"]["n"] == 25, "Exp 19 champion block counts mismatch")

    ch_blocks = sorted((TPS_ROOT / EXP19_CHAMP_DIR).glob("block-*.json"))
    require(len(ch_blocks) == 35, f"expected 35 champion block files, found {len(ch_blocks)}")
    math_tot = math_unclosed = math_fair = 0
    fair_trials = tot_trials = 0
    math_a_s: list[float] = []
    math_b_s: list[float] = []
    tp_a_tok = tp_b_tok = 0
    tp_a_s = tp_b_s = 0.0
    tp25_a_tok = tp25_b_tok = 0
    tp25_a_s = tp25_b_s = 0.0
    sc_early: list[tuple[int, int]] = []
    m256_n = 0
    m256_a_s: list[float] = []
    m256_b_s: list[float] = []
    b008 = None
    grd_map = {
        "short_code-512": "sc",
        "long_code-4096": "lc4",
        "long_code-16384": "lc16",
        "math_reasoning-512": "math",
        "chat_prose-512": "chat",
    }
    grd_seen: dict[str, dict[str, Any]] = {}
    b035 = None
    for bf in ch_blocks:
        rel = str(bf.relative_to(TPS_ROOT))
        blk = _src(rel, "mode,workload,runs.*.emitted_tokens,decode_s,token_ids,trial_telemetry.thermal_worst")
        if bf.name == "block-008.json":
            b008 = blk
        if bf.name == "block-035.json":
            b035 = blk
        wl = blk["workload"]
        mode = blk.get("mode")
        for sl, run in blk["runs"].items():
            tot_trials += 1
            if run.get("trial_telemetry", {}).get("thermal_worst") == "fair":
                fair_trials += 1
        if mode == "greedy":
            ta1, tb1 = blk["runs"]["A1"]["token_ids"], blk["runs"]["B1"]["token_ids"]
            require(
                blk["runs"]["A2"]["token_ids"] == ta1 and blk["runs"]["B2"]["token_ids"] == tb1,
                f"greedy pair identity failed on {bf.name}",
            )
            mn = min(len(ta1), len(tb1))
            first_i = next((i for i in range(mn) if ta1[i] != tb1[i]), None)
            require(first_i is not None, f"expected greedy divergence on {bf.name}")
            ov_diffs = sum(ta1[i] != tb1[i] for i in range(mn))
            grd_seen[wl] = {
                "first_1": first_i + 1,
                "len_a": len(ta1),
                "len_b": len(tb1),
                "ov_diffs": ov_diffs,
                "tot_diffs": ov_diffs + abs(len(ta1) - len(tb1)),
            }
        if wl == "math_reasoning-512" and mode == "primary":
            for sl, run in blk["runs"].items():
                math_tot += 1
                if run.get("trial_telemetry", {}).get("thermal_worst") == "fair":
                    math_fair += 1
                if sl.startswith("A"):
                    math_a_s.append(float(run["decode_s"]))
                elif sl.startswith("B"):
                    math_b_s.append(float(run["decode_s"]))
                if run["emitted_tokens"] == 1024 and 248069 not in run["token_ids"]:
                    math_unclosed += 1
        if mode == "primary":
            for sl, run in blk["runs"].items():
                if sl.startswith("A"):
                    tp25_a_tok += run["emitted_tokens"] - 1
                    tp25_a_s += run["decode_s"]
                elif sl.startswith("B"):
                    tp25_b_tok += run["emitted_tokens"] - 1
                    tp25_b_s += run["decode_s"]
            if wl == "short_code-512":
                a_len = blk["runs"]["A1"]["emitted_tokens"]
                b_len = blk["runs"]["B1"]["emitted_tokens"]
                if a_len < 256:
                    require(
                        blk["runs"]["A2"]["emitted_tokens"] == a_len
                        and blk["runs"]["B2"]["emitted_tokens"] == b_len == 256
                        and blk["runs"]["A1"]["token_ids"][-1] == 248046
                        and blk["runs"]["A2"]["token_ids"][-1] == 248046
                        and blk["runs"]["B1"]["token_ids"][-1] != 248046
                        and blk["runs"]["B2"]["token_ids"][-1] != 248046,
                        f"unexpected short_code early-stop symmetry on {bf.name}",
                    )
                    sc_early.append((int(blk["seed"]), int(a_len)))
        if mode == "primary" and wl != "chat_prose-512":
            for sl, run in blk["runs"].items():
                if sl.startswith("A"):
                    tp_a_tok += run["emitted_tokens"] - 1
                    tp_a_s += run["decode_s"]
                elif sl.startswith("B"):
                    tp_b_tok += run["emitted_tokens"] - 1
                    tp_b_s += run["decode_s"]
            if all(blk["runs"][s]["emitted_tokens"] == 256 for s in ("A1", "A2", "B1", "B2")):
                m256_n += 1
                m256_a_s.extend([float(blk["runs"]["A1"]["decode_s"]), float(blk["runs"]["A2"]["decode_s"])])
                m256_b_s.extend([float(blk["runs"]["B1"]["decode_s"]), float(blk["runs"]["B2"]["decode_s"])])
    require(m256_n == 12, f"expected 12 matched 256-tok primary blocks, got {m256_n}")
    sc_early.sort()
    require(
        sc_early == [(42, 233), (999, 163), (7777, 250)],
        f"unexpected short_code early stops: {sc_early}",
    )
    v["ch_sc_early_seeds"] = f"{sc_early[0][0]}, {sc_early[1][0]}, and {sc_early[2][0]}"
    v["ch_sc_early_toks"] = f"{sc_early[0][1]}, {sc_early[1][1]}, and {sc_early[2][1]}"
    m256_a_mean = sum(m256_a_s) / len(m256_a_s)
    m256_b_mean = sum(m256_b_s) / len(m256_b_s)
    require(abs(m256_a_mean - 6.1565) < 0.02 and abs(m256_b_mean - 3.2055) < 0.02, f"unexpected m256 means {m256_a_mean:.4f}/{m256_b_mean:.4f}")
    v["ch_256_obs_n"] = str(m256_n)
    v["ch_256_obs_a"] = fmt_num(m256_a_mean, 2)
    v["ch_256_obs_b"] = fmt_num(m256_b_mean, 2)
    require(math_tot == 20 and math_unclosed == 20, f"math unclosed {math_unclosed}/{math_tot}")
    require(fair_trials == 32 and tot_trials == 140, f"champion fair thermals {fair_trials}/{tot_trials}")
    require(math_fair == 20, f"primary math fair thermals {math_fair}/{math_tot}")
    require(set(grd_seen.keys()) == set(grd_map.keys()), f"greedy workloads missing: {grd_seen.keys()}")
    uniq_t3_pos = 0
    for wl, tag in grd_map.items():
        g = grd_seen[wl]
        uniq_t3_pos += g["len_b"]
        v[f"ch_grd_{tag}_pos"] = str(g["first_1"])
        v[f"ch_grd_{tag}_diffs"] = str(g["ov_diffs"])
        v[f"ch_grd_{tag}_lena"] = str(g["len_a"])
        v[f"ch_grd_{tag}_lenb"] = str(g["len_b"])
    v["q_t3_uniq_pos"] = f"{uniq_t3_pos:,}"
    v["q_t3_eval_pos"] = f"{uniq_t3_pos * 2:,}"
    require(b035 is not None and b035["mode"] == "raw" and b035["workload"] == "chat_prose-512", "missing block-035 raw chat")
    v["ch_raw_chat_a"] = fmt_num((b035["runs"]["A1"]["decode_tps"] + b035["runs"]["A2"]["decode_tps"]) / 2.0, 2)
    v["ch_raw_chat_b"] = fmt_num((b035["runs"]["B1"]["decode_tps"] + b035["runs"]["B2"]["decode_tps"]) / 2.0, 2)
    require(b008 is not None, "missing block-008.json")
    t_a1, t_b1 = b008["runs"]["A1"]["token_ids"], b008["runs"]["B1"]["token_ids"]
    require(len(t_a1) == len(t_b1) == 256, "block-008 length")
    require(b008["runs"]["A2"]["token_ids"] == t_a1 and b008["runs"]["B2"]["token_ids"] == t_b1, "block-008 pair identity")
    first_diff_idx = next(i for i, (x, y) in enumerate(zip(t_a1, t_b1)) if x != y)
    diff_count = sum(x != y for x, y in zip(t_a1, t_b1))
    v["ch_math_unclosed_n"] = f"{math_unclosed}/{math_tot}"
    v["ch_fair_trials"] = f"{fair_trials}/{tot_trials}"
    v["ch_math_fair_n"] = f"{math_fair}/{math_tot}"
    v["ch_math_stock_s"] = fmt_num(sum(math_a_s) / len(math_a_s), 1)
    math_b_mean = sum(math_b_s) / len(math_b_s)
    require(abs(math_b_mean - 7.2244) < 0.02, f"unexpected math champion mean {math_b_mean:.4f}")
    v["ch_math_champ_s"] = fmt_num(math_b_mean, 1)
    v["ch_256_wait_a"] = fmt_num(255.0 / st["primary"]["a_pooled_decode_tps"], 1)
    v["ch_256_wait_b"] = fmt_num(255.0 / st["primary"]["b_pooled_decode_tps"], 1)
    tp_a_tps = tp_a_tok / tp_a_s
    tp_b_tps = tp_b_tok / tp_b_s
    tp_ratio = tp_b_tps / tp_a_tps
    require(abs(tp_ratio - 2.508) < 0.01, f"unexpected pooled ratio {tp_ratio}")
    v["ch_tok_pool_a"] = fmt_num(tp_a_tps, 2)
    v["ch_tok_pool_b"] = fmt_num(tp_b_tps, 2)
    v["ch_tok_pool_ratio"] = _ratio_fmt(tp_ratio, 2)
    tp25_a_tps = tp25_a_tok / tp25_a_s
    tp25_b_tps = tp25_b_tok / tp25_b_s
    tp25_ratio = tp25_b_tps / tp25_a_tps
    require(abs(tp25_ratio - 2.403) < 0.01, f"unexpected 25-block pooled ratio {tp25_ratio}")
    v["ch_tok_pool25_a"] = fmt_num(tp25_a_tps, 2)
    v["ch_tok_pool25_b"] = fmt_num(tp25_b_tps, 2)
    v["ch_tok_pool25_ratio"] = _ratio_fmt(tp25_ratio, 2)
    v["ch_b008_split_pos"] = str(first_diff_idx + 1)
    v["ch_b008_diff_count"] = str(diff_count)
    v["ch_b008_len"] = str(len(t_a1))

    v["ch_a"] = fmt_num(st["primary"]["a_pooled_decode_tps"], 2)
    v["ch_b"] = fmt_num(st["primary"]["b_pooled_decode_tps"], 2)
    v["ch_gain_tok"] = fmt_signed(st["primary"]["b_pooled_decode_tps"] - st["primary"]["a_pooled_decode_tps"], 2)
    v["ch_geo"] = _ratio_fmt(st["primary"]["geo_mean_ratio"], 3)
    v["ch_ci"] = _ci_fmt(st["primary"]["ci95_low"], st["primary"]["ci95_high"], 3)
    v["ch_wb_ci"] = _ci_fmt(st["workload_bootstrap"]["ci95_low"], st["workload_bootstrap"]["ci95_high"], 3)
    v["ch_all_geo"] = _ratio_fmt(st["all"]["geo_mean_ratio"], 3)
    v["ch_all_ci"] = _ci_fmt(st["all"]["ci95_low"], st["all"]["ci95_high"], 3)
    v["ch_noise"] = f"{ch['max_control_noise'] * 100:.3f}%"
    v["ch_arith_ratio"] = _ratio_fmt(st["primary"]["b_pooled_decode_tps"] / st["primary"]["a_pooled_decode_tps"], 2)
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
        v[f"ch_{tag}_n"] = str(d["n"])
        v[f"ch_{tag}_gain"] = fmt_signed(d["b_mean_decode_tps"] - d["a_mean_decode_tps"], 2)
        v[f"ch_{tag}_x"] = _ratio_fmt(d["geo_mean_ratio"], 3)
        v[f"ch_{tag}_ci"] = _ci_fmt(d["ci95_low"], d["ci95_high"], 3)

    CHARTS["11"] = {
        "title": "Experiment 19 champion · 35/35 ABBA (tok/s)",
        "kind": "bar",
        "focal_idx": 1,
        "labels": [label for _, _, label in w_order] + ["Primary mean"],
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
    _check_guard(qual_g, "Exp 19 quality", f"{EXP19_QUAL_DIR}/guard.json")
    require(qual["tier1"]["passed"] is True and len(qual["tier1"]["tests"]) == 42, "Exp 19 Tier 1 failed")
    require(qual["tier2"]["passed"] is True, "Exp 19 Tier 2 failed")
    require(qual["tier3"]["passed"] is False, "expected tier3.passed=False in quality.json")
    require(qual["tier4"]["passed"] is True, "Exp 19 Tier 4 failed")
    require(qual["tier3"]["paired_excess_nll"]["primary"]["ci_high"] <= 0.05, "Exp 19 Tier 3 primary failed")
    require(qual["all_tiers_passed"] is False, "expected raw n=5 flag preserved in quality.json")
    require(qual["tier4"]["overall"]["bootstrap"]["non_inferior_m2pp"] is False, "expected Tier 4 −2 pp non-inferiority=False")

    t2 = qual["tier2"]
    t3 = qual["tier3"]
    t4 = qual["tier4"]
    v["q_t2_pos"] = f"{t2['summary']['positions']:,}"
    v["q_t2_mis"] = f"{t2['summary']['mismatch_rate'] * 100:.2f}%"
    v["q_t2_flip_abs"] = f"{t2['summary']['flip_050_rate'] * 100:.2f}%"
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
    v["q_t3_pri_ub"] = fmt_signed(p3["ci_high"], 4)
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
    v["q_t4_vm_ch_tok"] = str(vm["champion"]["emitted_tokens"])
    v["q_t4_vm_st_tok"] = str(vm["stock"]["emitted_tokens"])
    ov = t4["overall"]["bootstrap"]
    mc = t4["overall"]["mcnemar"]
    v["q_t4_n"] = str(ov["n"])
    v["q_t4_a"] = str(ov["a_pass_count"])
    v["q_t4_b"] = str(ov["b_pass_count"])
    v["q_t4_pp"] = fmt_signed(ov["delta_pp"], 1) + " pp"
    v["q_t4_ci_pp"] = _ci_fmt(ov["ci95_low_pp"], ov["ci95_high_pp"], 2, " pp")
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
    _check_guard(rp_g, "Exp 19 raw_probe", f"{EXP19_RAW_DIR}/guard.json")
    require(rp["n_pairs"] == 25, f"raw_probe n_pairs != 25: {rp['n_pairs']}")
    require(rp["raw_null_consistent"] is True, "raw_probe expected null-consistent overall")
    require(rp["raw_non_inferior"] is False, "raw_probe expected non-inferior=False")
    raw_lc4_files = [f"{EXP19_RAW_DIR}/raw-{idx:02d}.json" for idx in range(6, 11)]
    raw_lc4_docs = [_src(rel, "workload,seed,a.token_ids,b.token_ids") for rel in raw_lc4_files]
    require(all(d["workload"] == "long_code-4096" for d in raw_lc4_docs), "raw-06..10 workload check")
    raw_chat_files = [f"{EXP19_RAW_DIR}/raw-{idx:02d}.json" for idx in range(21, 26)]
    raw_chat_docs = [_src(rel, "workload,seed,a.decode_tps,b.decode_tps,b.token_ids") for rel in raw_chat_files]
    require(all(d["workload"] == "chat_prose-512" for d in raw_chat_docs), "raw-21..25 workload check")
    b035_live = json.loads((TPS_ROOT / EXP19_CHAMP_DIR / "block-035.json").read_text(encoding="utf-8"))
    require(
        raw_chat_docs[0]["seed"] == 42
        and raw_chat_docs[0]["b"]["token_ids"] == b035_live["runs"]["B1"]["token_ids"],
        "raw-21 seed-42 token identity vs block-035 B1",
    )
    rp_chat_bs = [float(d["b"]["decode_tps"]) for d in raw_chat_docs]
    rp_chat_as = [float(d["a"]["decode_tps"]) for d in raw_chat_docs]
    v["rp_chat_b_mean"] = fmt_num(sum(rp_chat_bs) / len(rp_chat_bs), 2)
    v["rp_chat_b_min"] = fmt_num(min(rp_chat_bs), 2)
    v["rp_chat_b_max"] = fmt_num(max(rp_chat_bs), 2)
    v["rp_chat_a_mean"] = fmt_num(sum(rp_chat_as) / len(rp_chat_as), 2)
    v["rp_chat_s42_b"] = fmt_num(float(raw_chat_docs[0]["b"]["decode_tps"]), 2)
    v["rp_chat_s42_a"] = fmt_num(float(raw_chat_docs[0]["a"]["decode_tps"]), 2)
    ext = _src(CHECKPOINT_EXTRACT, "block_008,raw_lc4_files")
    ext_b8 = ext["block_008"]
    b008_live = json.loads((TPS_ROOT / EXP19_CHAMP_DIR / "block-008.json").read_text(encoding="utf-8"))
    split_i = int(v["ch_b008_split_pos"]) - 1
    require(
        ext_b8["split_index_0"] == split_i
        and ext_b8["a_token_id"] == int(b008_live["runs"]["A1"]["token_ids"][split_i])
        and ext_b8["b_token_id"] == int(b008_live["runs"]["B1"]["token_ids"][split_i]),
        "checkpoint_extract block-008 token ID mismatch",
    )
    v["ch_b008_tok_a"] = str(ext_b8["a_token_text"])
    v["ch_b008_tok_b"] = str(ext_b8["b_token_text"])
    ext_raw_map = {r["file"]: r for r in ext["raw_lc4_files"]}
    stock_bp = champ_by = 0
    for idx, d in enumerate(raw_lc4_docs, start=6):
        fname = f"raw-{idx:02d}.json"
        er = ext_raw_map[fname]
        require(
            er["seed"] == d["seed"]
            and er["a_sha256"] == hashlib.sha256(json.dumps(d["a"]["token_ids"]).encode()).hexdigest()
            and er["b_sha256"] == hashlib.sha256(json.dumps(d["b"]["token_ids"]).encode()).hexdigest(),
            f"checkpoint_extract hash mismatch for {fname}",
        )
        stock_bp += er["a_first_file"] == "bench_projections.py"
        champ_by += er["b_first_file"] == "block_yield.py"
    require(stock_bp == 4 and champ_by == 5, f"raw lc4 file counts {stock_bp}, {champ_by}")
    v["rp_lc4_stock_file_n"] = f"{stock_bp}/5"
    v["rp_lc4_champ_file_n"] = f"{champ_by}/5"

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
        "row_tones": ["ink", "teal", "ink", "ink", "crimson", "ink"],
        "first": ["Excess NLL"],
        "fmt": "+.3f",
        "ref": 0,
        "ref_label": "0",
        "ref_dashed": True,
        "limit": 0.05,
        "limit_label": "+0.05 limit",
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
    GUARD_VERDICTS.clear()
    _collect_exp16(VALUES)
    _collect_exp17(VALUES)
    _collect_exp18(VALUES)
    _collect_exp19(VALUES)
    require(len(GUARD_VERDICTS) == 8, f"expected 8 guard verdicts, got {len(GUARD_VERDICTS)}")
    VALUES["guard_verdicts_json"] = json.dumps(GUARD_VERDICTS)
    VALUES["source_count"] = str(len(SOURCES))
    return SOURCES, VALUES, CHARTS


if __name__ == "__main__":
    s, vals, ch = collect()
    print(f"Verified {len(s)} source files, {len(vals)} values, {len(ch)} charts.")
