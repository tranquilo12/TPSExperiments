"""G2 causal DFlash 2 chain measurements, width sweep, BF16/8-bit/FR-Spec A/B, and Tiers 1-3."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from tps_suite.adapters.base import SubprocessWorker
from tps_suite.adapters.qwen4_mlx import Qwen4MLXWorker
from tps_suite.core import (
    comparison,
    gpu_guard,
    oracle,
    progress,
    quality,
    results,
    roofline,
    runner,
    stats,
    telemetry,
)

G1_SCRIPTS = Path(__file__).resolve().parents[2] / "16-qwen4-baseline-and-tap/scripts"
sys.path.insert(0, str(G1_SCRIPTS))
from run_exp16 import (  # noqa: E402
    MANIFESTS,
    chunk,
    guarded_run,
    inputs,
    next_ids,
    progress_log,
    rpc,
    workload_key,
)

WIDTHS = (2, 4, 6, 8)
SEEDS = runner.SEEDS_T1
VARIANTS = (("bf16", False), ("8bit", False), ("bf16", True), ("8bit", True))
PRIMARY_WORKLOADS = comparison.PRIMARY_WORKLOADS
CHAT_WORKLOAD = comparison.CHAT_WORKLOAD


def sweep_modes():
    yield "greedy", 0.0, 1.0, 0, 42
    yield "primary", 1.0, 0.95, 20, SEEDS[0]


def full_modes():
    yield from comparison.MODES


def stage_paths(out: Path) -> tuple[Path, Path, Path, Path]:
    return (
        out.with_suffix(".part1.json"),
        out.with_suffix(".part1.ckpt.json"),
        out.with_suffix(".part2.json"),
        out.with_suffix(".part2.ckpt.json"),
    )


def summarize_block_telemetry(blocks, extra_summaries=()):
    if any(not b.get("telemetry") for b in blocks):
        return dict(
            valid=False, invalid_reasons=["missing block telemetry"], block_count=len(blocks)
        )
    items = [b["telemetry"] for b in blocks] + list(extra_summaries)
    if not items:
        return dict(valid=False, invalid_reasons=["no telemetry records"], block_count=0)
    reasons = [r for t in items for r in t.get("invalid_reasons", ())]
    thermal = max(
        (t.get("thermal_worst", "unknown") for t in items),
        key=lambda s: telemetry.THERMAL_ORDER.index(s)
        if s in telemetry.THERMAL_ORDER
        else len(telemetry.THERMAL_ORDER),
    )
    pressure = max(
        (t.get("memory_pressure_worst", "unknown") for t in items),
        key=lambda s: telemetry.PRESSURE_ORDER.index(s)
        if s in telemetry.PRESSURE_ORDER
        else len(telemetry.PRESSURE_ORDER),
    )

    def _vals(key):
        return [float(t[key]) for t in items if t.get(key) is not None]

    mhz_min = _vals("gpu_freq_mhz_min")
    mhz_mean = _vals("gpu_freq_mhz_mean")
    mhz_max = _vals("gpu_freq_mhz_max")
    dev_pct = _vals("gpu_device_pct_mean")
    gpu_w = _vals("gpu_watts_mean")
    cpu_w = _vals("cpu_watts_mean")
    dram_w = _vals("dram_watts_mean")
    mem_max = _vals("gpu_in_use_gb_max")
    swap_max = _vals("swap_used_mb_max")
    return dict(
        valid=all(t.get("valid", False) for t in items) and not reasons,
        invalid_reasons=reasons,
        block_count=len(items),
        thermal_worst=thermal,
        memory_pressure_worst=pressure,
        swapouts_delta=sum(int(t.get("swapouts_delta") or 0) for t in items),
        gpu_freq_mhz_min=min(mhz_min) if mhz_min else None,
        gpu_freq_mhz_mean=mean(mhz_mean) if mhz_mean else None,
        gpu_freq_mhz_max=max(mhz_max) if mhz_max else None,
        gpu_device_pct_mean=mean(dev_pct) if dev_pct else None,
        gpu_watts_mean=mean(gpu_w) if gpu_w else None,
        cpu_watts_mean=mean(cpu_w) if cpu_w else None,
        dram_watts_mean=mean(dram_w) if dram_w else None,
        gpu_in_use_gb_max=max(mem_max) if mem_max else None,
        swap_used_mb_max=max(swap_max) if swap_max else None,
    )


def _oracle_tier2_complete(folder: Path, corpus) -> bool:
    for seq in corpus:
        n = seq["length"]
        start = 15360 if n == 16384 else 0
        for pos in range(start, n, 256):
            p = folder / f"oracle-{n}-{pos}.npy"
            rows = min(256, n - pos)
            if not p.is_file() or p.stat().st_size < rows * 248320 * 4:
                return False
    return True


def arm_spec(label, *, stock, drafter=None, frspec=False, m=1, tap="A", turbo=False):
    return dict(label=label, stock=stock, drafter=drafter, frspec=frspec, m=m, tap=tap, turbo=turbo)


def distribution_chunks(worker, seq, folder, m, reference=False):
    n, tokens = seq["length"], seq["token_ids"]
    start = 15360 if n == 16384 else 0
    if start:
        if reference:
            pre = worker.prefill(tokens=tokens[:start], reset=True)
        else:
            pre = rpc(worker, "restore_prefix", tokens=tokens[:start])
        if pre["cache_offset"] != start:
            raise ValueError("Incorrect long-context prefix offset")
    for pos in range(start, n, 256):
        path = folder / (f"oracle-{n}-{pos}.npy" if reference else "candidate.npy")
        logits = chunk(worker, tokens[pos : pos + 256], path, pos, m=m, reset=pos == 0)
        yield pos, logits


def tier2(worker, corpus, folder, width, *, baseline=None, calibration_only=False):
    scores = {}
    for seq in corpus:
        n = seq["length"]
        labels = next_ids(seq, max(corpus, key=lambda c: c["length"])["token_ids"])
        acc = quality.StreamedKLAccumulator()
        for pos, candidate in distribution_chunks(worker, seq, folder, width):
            stock = np.load(folder / f"oracle-{n}-{pos}.npy", mmap_mode="r")
            acc.update(stock, candidate, labels[pos : pos + len(candidate)])
        expected = min(n, 1024) if n == 16384 else n
        scores[n] = dict(
            acc.result(),
            cache_offset=n - expected,
            skipped_positions=expected - acc.positions,
        )
    return quality.evaluate_tier2(scores, baseline=baseline, calibration_only=calibration_only)


def score_trace(ref, prefix, trace, path):
    if len(prefix) > 1:
        pre = ref.prefill(tokens=prefix[:-1], reset=True)
        if pre["cache_offset"] != len(prefix) - 1:
            raise ValueError("Oracle did not reset its prefix")
    forced = [prefix[-1], *trace[:-1]]
    margins = []
    total_nll = 0.0
    for pos in range(0, len(trace), 256):
        x = chunk(
            ref,
            forced[pos : pos + 256],
            path,
            len(prefix) - 1 + pos,
            m=1,
            reset=pos == 0 and len(prefix) == 1,
        )
        ids = np.asarray(trace[pos : pos + len(x)])
        top = x.max(axis=-1)
        gap = top - x[np.arange(len(x)), ids]
        margins.extend(gap.tolist())
        total_nll += np.sum(gap + np.log(np.exp(x - top[:, None]).sum(axis=-1)), dtype=np.float64)
    return float(total_nll / len(trace)), margins


def quality_of_traces(ref, rows, prompts, folder, cached_scores=None, on_flush=None):
    cache = dict(cached_scores or {})
    unique = []
    seen = set()
    for row in rows:
        wl = row["workload"]
        for arm in ("A1", "B1", "B2", "A2"):
            trace = row["runs"][arm]["token_ids"]
            digest = hashlib.sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()
            key = f"{wl}:{digest}"
            if key not in seen:
                seen.add(key)
                unique.append((wl, key, trace))
    # Order by workload so qwen4_oracle reuses its cached prefix for every trace.
    unique.sort(key=lambda item: item[0])
    newly_scored = 0
    for wl, key, trace in unique:
        if key in cache:
            continue
        prefix = prompts[wl]["token_ids"]
        nll, margins = score_trace(ref, prefix, trace, folder / "trace.npy")
        cache[key] = [nll, margins]
        newly_scored += 1
        if on_flush is not None and newly_scored % 10 == 0:
            on_flush(cache)
    if on_flush is not None and newly_scored > 0:
        on_flush(cache)
    for row in rows:
        wl = row["workload"]
        for arm in ("A1", "B1", "B2", "A2"):
            run = row["runs"][arm]
            digest = hashlib.sha256(
                json.dumps(run["token_ids"], separators=(",", ":")).encode()
            ).hexdigest()
            nll, margins = cache[f"{wl}:{digest}"]
            run["oracle_nll"] = nll
            if row["mode"] == "greedy":
                run["oracle_margins"] = margins


def measure(
    worker,
    arm_a_spec,
    arm_b_spec,
    row,
    mode,
    temp,
    top_p,
    top_k,
    seed,
    args,
    warmed_arms,
    progress=None,
):
    drift = gpu_guard.repo_violations(gpu_guard.GuardDeps(), gpu_guard.EXPECTED_MLX_DSPARK_HEAD)
    if drift:
        raise RuntimeError("; ".join(drift))
    wk = workload_key(row)
    base_options = dict(
        tokens=row["token_ids"],
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        max_tokens=comparison.budget(wk, args.max_tokens),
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
        )

    for spec in (arm_a_spec, arm_b_spec):
        wkey = (wk, spec["label"])
        if wkey not in warmed_arms:
            _call_arm(spec, min(16, base_options["max_tokens"]))
            warmed_arms.add(wkey)

    def _prepare_slot(spec):
        time.sleep(1.5)
        _call_arm(spec, min(16, base_options["max_tokens"]))

    def run_arm_a(_trial):
        _prepare_slot(arm_a_spec)
        run = _call_arm(arm_a_spec, base_options["max_tokens"])
        return dict(run, tps=run["decode_tps"])

    def run_arm_b(_trial):
        _prepare_slot(arm_b_spec)
        run = _call_arm(arm_b_spec, base_options["max_tokens"])
        return dict(run, tps=run["decode_tps"])

    runs = {}

    def record(r):
        if "slot" in r:
            runs[r["slot"]] = r["result"]
        elif "block_attempt" in r and progress is not None:
            ba = r["block_attempt"]
            hw = ba.get("telemetry") or {}
            progress(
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

    block = runner.run_block(
        run_arm_a,
        run_arm_b,
        shape=wk,
        temperature=temp,
        seed=seed,
        max_attempts=8,
        sampler_factory=telemetry.TelemetrySampler,
        on_record=record,
    )
    if not block["valid"]:
        raise RuntimeError(f"Invalid block: {block['attempts'][-1]['reasons']}")
    hardware = block["attempts"][-1]["telemetry"]
    return dict(
        stage_pair=[arm_a_spec["label"], arm_b_spec["label"]],
        sampling=[mode, temp, top_p, top_k, seed],
        token_limit=base_options["max_tokens"],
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


def summarize_paired_rows(rows):
    return comparison.summarize(rows)


def summarize_sweep(sweep_rows, tap):
    by_m_wl = defaultdict(lambda: defaultdict(list))
    for r in sweep_rows:
        if r["tap"] != tap:
            continue
        by_m_wl[r["m"]][r["workload"]].append(r)
    table = {}
    for m in sorted(by_m_wl):
        wl_metrics = {}
        for wk, rs in by_m_wl[m].items():
            prim = [r for r in rs if r["mode"] == "primary"] or rs
            a_tps = mean(
                mean([r["runs"]["A1"]["decode_tps"], r["runs"]["A2"]["decode_tps"]]) for r in prim
            )
            b_tps = mean(
                mean([r["runs"]["B1"]["decode_tps"], r["runs"]["B2"]["decode_tps"]]) for r in prim
            )
            ratios = [
                mean(
                    [
                        r["runs"]["B1"]["decode_tps"] / r["runs"]["A1"]["decode_tps"],
                        r["runs"]["B2"]["decode_tps"] / r["runs"]["A2"]["decode_tps"],
                    ]
                )
                for r in prim
            ]
            rounds = [
                s
                for r in prim
                for arm in ("B1", "B2")
                for s in r["runs"][arm]["rounds"]
                if s["m"] == m
            ]
            wl_metrics[wk] = dict(
                stock_decode_tps=a_tps,
                cand_decode_tps=b_tps,
                ratio=mean(ratios),
                e=mean(s["emitted_tokens"] for s in rounds),
                draft_ms=mean(s["draft_ms"] for s in rounds),
                verify_ms=mean(s["verify_ms"] for s in rounds),
            )
        prim_tps = mean(wl_metrics[wk]["cand_decode_tps"] for wk in PRIMARY_WORKLOADS)
        prim_ratio = mean(wl_metrics[wk]["ratio"] for wk in PRIMARY_WORKLOADS)
        table[str(m)] = dict(
            m=m,
            primary_pooled_decode_tps=prim_tps,
            primary_mean_ratio=prim_ratio,
            chat_prose_decode_tps=wl_metrics[CHAT_WORKLOAD]["cand_decode_tps"],
            workloads=wl_metrics,
        )
    m_star = max(
        sorted(by_m_wl),
        key=lambda m: (
            table[str(m)]["primary_pooled_decode_tps"],
            table[str(m)]["primary_mean_ratio"],
            -m,
        ),
    )
    per_wl_star = {
        wk: max(
            sorted(by_m_wl),
            key=lambda m: (table[str(m)]["workloads"][wk]["cand_decode_tps"], -m),
        )
        for wk in (*PRIMARY_WORKLOADS, CHAT_WORKLOAD)
    }
    return table, m_star, per_wl_star


def variant_stage_verdict(
    rows,
    arm_slots,
    m,
    stock_nll,
    stock_tps_by_key,
    baseline_calibration,
    direct=False,
):
    margins = []
    greedy_excess = []
    excess = defaultdict(list)
    by_wl_rows = defaultdict(list)
    for r in rows:
        s1, s2 = arm_slots
        b1, b2 = r["runs"][s1], r["runs"][s2]
        wk, mode, seed = r["workload"], r["mode"], r["seed"]
        ref_nll = stock_nll[(wk, mode, seed)]
        delta_nll = mean([b1["oracle_nll"] - ref_nll, b2["oracle_nll"] - ref_nll])
        if mode == "greedy":
            greedy_excess.append(delta_nll)
            for b in (b1, b2):
                margins.extend(b["oracle_margins"])
        else:
            excess[mode].append(delta_nll)
        if mode == "primary":
            by_wl_rows[wk].append((r, b1, b2))
    intervals = {k: stats.paired_bootstrap_ci(excess[k]) for k in ("primary", "raw")}
    t3 = quality.evaluate_tier3(
        margins,
        intervals["primary"]["ci_high"],
        baseline_calibration=baseline_calibration,
    )
    t3["raw_null_consistent"] = bool(intervals["raw"]["ci_low"] <= 0.05)
    t3["passed"] = bool(t3["passed"] and t3["raw_null_consistent"])
    t3["greedy_excess_nll_vs_stock"] = mean(greedy_excess)
    t3["paired_excess_nll"] = intervals
    t3.pop("greedy_mismatch_margins")
    t3["max_greedy_margin"] = max(margins)

    perf = {}
    prim_cand_tps = []
    prim_stock_tps = []
    for wk, entries in by_wl_rows.items():
        rounds = [s for _r, b1, b2 in entries for b in (b1, b2) for s in b["rounds"] if s["m"] == m]
        cand_vals = [mean([b1["decode_tps"], b2["decode_tps"]]) for _r, b1, b2 in entries]
        e2e_vals = [mean([b1["e2e_tps"], b2["e2e_tps"]]) for _r, b1, b2 in entries]
        stock_vals = [stock_tps_by_key[(wk, r["mode"], r["seed"])] for r, _b1, _b2 in entries]
        ratio = mean(c / s for c, s in zip(cand_vals, stock_vals, strict=True)) if direct else None
        perf[wk] = dict(
            stock_decode_tps=mean(stock_vals),
            cand_decode_tps=mean(cand_vals),
            e2e_tps=mean(e2e_vals),
            ratio=ratio,
            e=mean(s["emitted_tokens"] for s in rounds),
            draft_ms=mean(s["draft_ms"] for s in rounds),
            verify_ms=mean(s["verify_ms"] for s in rounds),
        )
        if wk in PRIMARY_WORKLOADS:
            prim_cand_tps.extend(cand_vals)
            prim_stock_tps.extend(stock_vals)
    extra = dict(
        primary_pooled_decode_tps=mean(perf[wk]["cand_decode_tps"] for wk in PRIMARY_WORKLOADS),
        primary_pooled_stock_decode_tps=mean(
            perf[wk]["stock_decode_tps"] for wk in PRIMARY_WORKLOADS
        ),
        direct_against_stock=direct,
        primary_pooled_ratio=stats.paired_ratio_stats(prim_stock_tps, prim_cand_tps)
        if direct
        else None,
        chat_prose_decode_tps=perf[CHAT_WORKLOAD]["cand_decode_tps"],
        chat_prose_ratio=perf[CHAT_WORKLOAD]["ratio"],
    )
    return t3, perf, extra


def route(stages, g1, tier2_reports, fix_attempt, winner_variant=None):
    winning_stages = [
        s
        for s in stages
        if winner_variant is None or (s["precision"], s["frspec"]) == tuple(winner_variant)
    ]
    if len(winning_stages) != 1 or winning_stages[0].get("direct_against_stock") is not True:
        raise ValueError("No unique direct stock comparison for this winner")
    if not all(t["passed"] for t in tier2_reports.values()) or not all(
        s["tier3"]["passed"] for s in winning_stages
    ):
        return "fix-tier-failure" if fix_attempt < 2 else "exp19-reduced"
    direct, post_union = [], []
    for stage in winning_stages:
        width = str(stage["m"])
        conditions = []
        for key, p in stage["performance"].items():
            stock = g1["p0"][key]
            t1 = stock["1"]["t_stock_m1_ms"]
            control = stock[width]
            be = roofline.break_even_acceptance(control["verify_ms"], p["draft_ms"], t1)
            saved = max(0, control["moe_excess_fraction"]) * control["verify_ms"]
            union_ms = max(control["union_moe_floor_ms"], control["verify_ms"] - saved)
            be_union = roofline.break_even_acceptance(union_ms, p["draft_ms"], t1)
            p.update(e_be=be, e_be_union=be_union)
            conditions.append((p["e"], be, be_union, p["ratio"], control["moe_excess_fraction"]))
        if not stage["tier3"]["passed"]:
            continue
        e, be, union, speed, excess = map(mean, zip(*conditions, strict=True))
        direct.append(e >= be and speed >= 1)
        post_union.append(
            (speed < 1 or (stage["m"] == 8 and speed < 1.25)) and excess >= 0.15 and e >= union
        )
    if any(direct):
        return "exp18"
    return "exp18-expert-union" if any(post_union) else "exp19-reduced"


def _validated_inputs(exp16_path: Path):
    g1 = results.read_json(exp16_path)
    if (
        g1.get("experiment") != 16
        or not g1.get("tier1", {}).get("passed")
        or g1.get("telemetry", {}).get("valid") is not True
    ):
        raise ValueError("G2 requires a complete G1 GPU entry gate")
    inputs_doc, corpus_doc = inputs()
    previous = g1["provenance"]
    if previous["inputs"]["prompt_manifest_sha256"] != results.sha256_file(
        MANIFESTS / "primary_workloads.json"
    ) or previous["extra"]["corpus_sha256"] != results.sha256_file(
        MANIFESTS / "kl_corpus_qwen4.json"
    ):
        raise ValueError("The prompt or corpus manifest differs from G1")
    return g1, inputs_doc, corpus_doc


def _run_part1(args):
    p1_path, p1_ckpt_path, _, _ = stage_paths(args.out)
    g1, inputs_doc, corpus_doc = _validated_inputs(args.exp16)
    if g1["route"] == "exp19-reduced":
        payload = dict(
            experiment=17,
            route="exp19-reduced",
            reason="G1 tap NO-GO",
            source_sha256=results.sha256_file(args.exp16),
        )
        results.write_json_atomic(p1_path, payload)
        results.write_json_atomic(args.out, payload)
        return
    if g1["route"] != "exp17":
        raise ValueError(f"G1 requires {g1['route']}")
    prompts = comparison.prompts(inputs_doc["workloads"])
    model = inputs_doc["model"]
    corpus = corpus_doc["sequences"]
    winner = g1["p1"]["winner"]
    exp16_sha = results.sha256_file(args.exp16)
    corpus_sha = results.sha256_file(MANIFESTS / "kl_corpus_qwen4.json")
    contract = comparison.contract(args.max_tokens)
    oracle_dir = args.out.with_suffix(".oracle")
    oracle_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {}
    if p1_ckpt_path.exists():
        loaded_ckpt = results.read_json(p1_ckpt_path)
        comparison.check_contract(loaded_ckpt, contract)
        if (
            loaded_ckpt.get("exp16_sha256") == exp16_sha
            and loaded_ckpt.get("corpus_sha256") == corpus_sha
        ):
            ckpt = loaded_ckpt
        else:
            raise ValueError("Stale Part 1 checkpoint")

    tiers = ckpt.get("tier2", {})
    tier2_telemetry = ckpt.get("tier2_telemetry", [])
    sweep_rows = ckpt.get("sweep_rows", [])
    tie_rows = ckpt.get("tie_rows", [])
    sweep_index = {(r["m"], r["workload"], r["mode"], r["seed"]): r for r in sweep_rows}
    tie_index = {(r["tap"], r["workload"], r["mode"], r["seed"]): r for r in tie_rows}
    if len(sweep_index) != len(sweep_rows) or len(tie_index) != len(tie_rows):
        raise ValueError("Duplicate width or tap checkpoint row")
    for saved in sweep_rows + tie_rows:
        comparison.validate([saved], complete=False)
        if saved["token_limit"] != contract["token_limits"][saved["workload"]]:
            raise ValueError("Inconsistent token limit in width or tap checkpoint")
    warmed_arms = set()
    record = progress_log(args.out, 17)
    record("part1_start")

    def _save_ckpt():
        results.write_json_atomic(
            p1_ckpt_path,
            dict(
                contract=contract,
                exp16_sha256=exp16_sha,
                corpus_sha256=corpus_sha,
                tier2=tiers,
                tier2_telemetry=tier2_telemetry,
                sweep_rows=sweep_rows,
                tie_rows=tie_rows,
            ),
        )

    need_tier2_base = any(k not in tiers for k in ("stock-1", "stock-4", "stock-8"))
    if not _oracle_tier2_complete(oracle_dir, corpus):

        def freeze_reference(ref):
            rpc(ref, "load", model=model)
            for seq in corpus:
                for _pos, _logits in distribution_chunks(ref, seq, oracle_dir, 1, reference=True):
                    pass

        with Qwen4MLXWorker() as w:
            oracle.run_stock_after_candidate(w, freeze_reference)

    with Qwen4MLXWorker() as w:
        if need_tier2_base:
            rpc(w, "load", model=model, tap=winner)
            for m, cal_only in ((1, False), (4, True), (8, True)):
                arm = f"stock-{m}"
                if arm in tiers:
                    continue
                with telemetry.TelemetrySampler() as hw_t2:
                    tiers[arm] = tier2(w, corpus, oracle_dir, m, calibration_only=cal_only)
                t2_hw = hw_t2.summary()
                if not t2_hw["valid"]:
                    raise RuntimeError(
                        f"Invalid G2 Tier 2 telemetry ({arm}): {t2_hw['invalid_reasons']}"
                    )
                tier2_telemetry.append(t2_hw)
                record("tier2", arm=arm, result=tiers[arm])
                _save_ckpt()

        rpc(w, "load", model=model, drafter="bf16", frspec=False, tap=winner)
        stock_spec = arm_spec("stock-m1", stock=True, m=1, tap=winner)
        for m in WIDTHS:
            bf_spec = arm_spec(
                f"bf16-m{m}", stock=False, drafter="bf16", frspec=False, m=m, tap=winner
            )
            for row in prompts.values():
                wk = workload_key(row)
                for mode, temp, p, k, seed in sweep_modes():
                    skey = (m, wk, mode, seed)
                    if skey in sweep_index:
                        continue
                    res = measure(
                        w,
                        stock_spec,
                        bf_spec,
                        row,
                        mode,
                        temp,
                        p,
                        k,
                        seed,
                        args,
                        warmed_arms,
                        progress=record,
                    )
                    sweep_rows.append(res)
                    sweep_index[skey] = res
                    record("width_sweep_block", m=m, result=res)
                    _save_ckpt()

        for tie_tap in g1["p1"]["g2_taps"]:
            if tie_tap == winner:
                continue
            rpc(w, "load", model=model, drafter="bf16", frspec=False, tap=tie_tap)
            tie_spec = arm_spec(
                f"bf16-tap{tie_tap}-m4",
                stock=False,
                drafter="bf16",
                frspec=False,
                m=4,
                tap=tie_tap,
            )
            for row in prompts.values():
                wk = workload_key(row)
                for mode, temp, p, k, seed in sweep_modes():
                    tkey = (tie_tap, wk, mode, seed)
                    if tkey in tie_index:
                        continue
                    res = measure(
                        w,
                        stock_spec,
                        tie_spec,
                        row,
                        mode,
                        temp,
                        p,
                        k,
                        seed,
                        args,
                        warmed_arms,
                        progress=record,
                    )
                    tie_rows.append(res)
                    tie_index[tkey] = res
                    _save_ckpt()

        sweep_table, m_star, per_wl_star = summarize_sweep(sweep_rows, winner)
        record(
            "m_star_selected",
            m_star=m_star,
            per_workload_m_star=per_wl_star,
        )

        if f"stock-{m_star}" not in tiers:
            rpc(w, "load", model=model, drafter=None, frspec=False, tap=winner)
            with telemetry.TelemetrySampler() as hw_t2:
                tiers[f"stock-{m_star}"] = tier2(
                    w, corpus, oracle_dir, m_star, calibration_only=True
                )
            t2_hw = hw_t2.summary()
            if not t2_hw["valid"]:
                raise RuntimeError(
                    f"Invalid G2 Tier 2 telemetry (stock-{m_star}): {t2_hw['invalid_reasons']}"
                )
            tier2_telemetry.append(t2_hw)
            record("tier2", arm=f"stock-{m_star}", result=tiers[f"stock-{m_star}"])
            _save_ckpt()

        baseline_spans = {int(k): v for k, v in tiers[f"stock-{m_star}"]["spans"].items()}
        for precision, fr in VARIANTS:
            arm = f"{precision}-{fr}-{winner}-{m_star}"
            if arm in tiers:
                tiers[arm] = quality.evaluate_tier2(
                    {int(k): v for k, v in tiers[arm]["spans"].items()},
                    baseline=baseline_spans,
                )
                record("tier2", arm=arm, result=tiers[arm])
                _save_ckpt()
                continue
            rpc(
                w,
                "load",
                model=model,
                drafter=precision,
                frspec=fr,
                tap=winner,
            )
            with telemetry.TelemetrySampler() as hw_t2:
                tiers[arm] = tier2(w, corpus, oracle_dir, m_star, baseline=baseline_spans)
            t2_hw = hw_t2.summary()
            if not t2_hw["valid"]:
                raise RuntimeError(
                    f"Invalid G2 Tier 2 telemetry ({arm}): {t2_hw['invalid_reasons']}"
                )
            tier2_telemetry.append(t2_hw)
            record("tier2", arm=arm, result=tiers[arm])
            _save_ckpt()

    hardware = summarize_block_telemetry(sweep_rows + tie_rows, extra_summaries=tier2_telemetry)
    record("part1_telemetry", result=hardware)
    if not hardware["valid"]:
        raise RuntimeError(f"Invalid G2 Part 1 telemetry: {hardware['invalid_reasons']}")

    results.write_json_atomic(
        p1_path,
        dict(
            experiment=17,
            stage="part1",
            contract=contract,
            exp16_sha256=exp16_sha,
            winner_tap=winner,
            m_star=m_star,
            per_workload_m_star=per_wl_star,
            width_sweep=sweep_table,
            tier2=tiers,
            sweep_rows=sweep_rows,
            tie_rows=tie_rows,
            telemetry=hardware,
        ),
    )
    p1_ckpt_path.unlink(missing_ok=True)
    shutil.rmtree(oracle_dir, ignore_errors=True)


def _run_part2(args):
    p1_path, _, p2_path, ckpt_path = stage_paths(args.out)
    p1 = results.read_json(p1_path)
    if p1.get("route") == "exp19-reduced":
        return
    contract = comparison.contract(args.max_tokens)
    comparison.check_contract(p1, contract)
    g1, inputs_doc, _ = _validated_inputs(args.exp16)
    p1_sha = results.sha256_file(p1_path)
    if p1["exp16_sha256"] != results.sha256_file(args.exp16):
        raise ValueError("Part 1 exp16 SHA-256 disagrees")

    prompts = comparison.prompts(inputs_doc["workloads"])
    model = inputs_doc["model"]
    winner_tap = p1["winner_tap"]
    m_star = p1["m_star"]
    tiers = p1["tier2"]
    record = progress_log(args.out, 17)
    record("part2_start", m_star=m_star, winner_tap=winner_tap)

    ckpt = {}
    if ckpt_path.exists():
        loaded_ckpt = results.read_json(ckpt_path)
        comparison.check_contract(loaded_ckpt, contract)
        if loaded_ckpt.get("part1_sha256") != p1_sha:
            raise ValueError("Stale Part 2 checkpoint")
        ckpt = loaded_ckpt

    warmed_arms = set()

    def _run_pair(worker, pair_key, label_tag, spec_a, spec_b):
        rows = list(ckpt.get(pair_key, []))
        comparison.validate(rows, expected=(spec_a, spec_b), complete=False)
        if any(row["token_limit"] != contract["token_limits"][row["workload"]] for row in rows):
            raise ValueError("Checkpoint token limit differs from the run contract")
        done = {comparison.key(r) for r in rows}
        for row in prompts.values():
            wk = workload_key(row)
            for mode, temp, p, k, seed in full_modes():
                if (wk, mode, seed) in done:
                    continue
                res = measure(
                    worker,
                    spec_a,
                    spec_b,
                    row,
                    mode,
                    temp,
                    p,
                    k,
                    seed,
                    args,
                    warmed_arms,
                    progress=record,
                )
                rows.append(res)
                done.add((wk, mode, seed))
                ckpt["contract"] = contract
                ckpt["part1_sha256"] = p1_sha
                ckpt[pair_key] = rows
                results.write_json_atomic(ckpt_path, ckpt)
                record(label_tag, result=res)
                progress.publish(
                    args.out.with_suffix(f".{label_tag}"),
                    rows,
                    source=f"{args.out.name} · {pair_key} · Part 1 {p1_sha[:12]}",
                )
        return rows

    with Qwen4MLXWorker() as w:
        rpc(w, "load", model=model, tap=winner_tap)
        bf16_spec = arm_spec(
            f"bf16-m{m_star}",
            stock=False,
            drafter="bf16",
            frspec=False,
            m=m_star,
            tap=winner_tap,
        )
        eight_spec = arm_spec(
            f"8bit-m{m_star}",
            stock=False,
            drafter="8bit",
            frspec=False,
            m=m_star,
            tap=winner_tap,
        )

        ab_drafter_rows = _run_pair(w, "ab_drafter_rows", "ab_drafter", bf16_spec, eight_spec)

        eight_vs_bf16 = summarize_paired_rows(ab_drafter_rows)
        eight_t2_ok = tiers[f"8bit-False-{winner_tap}-{m_star}"]["passed"]
        drafter_star = (
            "8bit"
            if (
                eight_t2_ok
                and eight_vs_bf16["primary"]["geo_mean_ratio"] >= 0.99
                and eight_vs_bf16["primary"]["min_ratio"] >= 0.97
            )
            else "bf16"
        )
        record("ab_drafter_summary", drafter_star=drafter_star, summary=eight_vs_bf16)
        if args.part2_phase == "drafter":
            return

        base_spec = eight_spec if drafter_star == "8bit" else bf16_spec
        fr_spec = arm_spec(
            f"{drafter_star}-frspec-m{m_star}",
            stock=False,
            drafter=drafter_star,
            frspec=True,
            m=m_star,
            tap=winner_tap,
        )

        ab_frspec_rows = _run_pair(w, "ab_frspec_rows", "ab_frspec", base_spec, fr_spec)

        frspec_vs_drafter = summarize_paired_rows(ab_frspec_rows)
        fr_t2_ok = tiers[f"{drafter_star}-True-{winner_tap}-{m_star}"]["passed"]
        use_fr = fr_t2_ok and frspec_vs_drafter["promotes_plus3pct"]
        winner_variant = (drafter_star, use_fr)
        winner_spec = fr_spec if use_fr else base_spec
        record("ab_frspec_summary", winner=winner_variant, summary=frspec_vs_drafter)
        if args.part2_phase == "frspec":
            return

        stock_spec = arm_spec("stock-m1", stock=True, m=1, tap=winner_tap)
        certified_rows = _run_pair(
            w, "certified_rows", "certified_vs_stock", stock_spec, winner_spec
        )

    hardware = summarize_block_telemetry(ab_drafter_rows + ab_frspec_rows + certified_rows)
    record("part2_telemetry", result=hardware)
    if not hardware["valid"]:
        raise RuntimeError(f"Invalid G2 Part 2 telemetry: {hardware['invalid_reasons']}")

    results.write_json_atomic(
        p2_path,
        dict(
            experiment=17,
            stage="part2",
            contract=contract,
            part1_sha256=p1_sha,
            drafter_star=drafter_star,
            winner_variant=list(winner_variant),
            ab_drafter_rows=ab_drafter_rows,
            ab_frspec_rows=ab_frspec_rows,
            certified_rows=certified_rows,
            pairwise_ab=dict(
                eightbit_vs_bf16=eight_vs_bf16,
                frspec_vs_drafter=frspec_vs_drafter,
                winner_vs_stock=summarize_paired_rows(certified_rows),
            ),
            telemetry=hardware,
        ),
    )
    ckpt_path.unlink(missing_ok=True)


def verify_part2(p2, width, tap):
    if p2["telemetry"].get("valid") is not True:
        raise ValueError("Invalid Part 2 telemetry")
    measured = comparison.direct_variant(p2["certified_rows"], width, tap)
    if tuple(p2["winner_variant"]) != measured:
        raise ValueError("Selected variant differs from measured stock comparison")
    if p2["drafter_star"] != measured[0]:
        raise ValueError("Drafter differs from the measured winner")
    for key, pair, expected in (
        ("ab_drafter_rows", "eightbit_vs_bf16", (("bf16", False), ("8bit", False))),
        ("ab_frspec_rows", "frspec_vs_drafter", ((measured[0], False), (measured[0], True))),
        ("certified_rows", "winner_vs_stock", None),
    ):
        rows = p2[key]
        summary = comparison.summarize(rows)
        if expected:
            a, b = rows[0]["arm_a"], rows[0]["arm_b"]
            if (
                any(
                    x["m"] != width or x["tap"] != tap or x["stock"] or x.get("turbo")
                    for x in (a, b)
                )
                or tuple((x["drafter"], x["frspec"]) for x in (a, b)) != expected
            ):
                raise ValueError("Unexpected comparison arms")
        if summary != p2["pairwise_ab"][pair]:
            raise ValueError("Recorded statistics differ from direct measurements")


def _run_part3(args):
    p1_path, _, p2_path, _ = stage_paths(args.out)
    p1 = results.read_json(p1_path)
    if p1.get("route") == "exp19-reduced":
        return
    contract = comparison.contract(args.max_tokens)
    comparison.check_contract(p1, contract)
    p2 = results.read_json(p2_path)
    comparison.check_contract(p2, contract)
    if (
        p1["exp16_sha256"] != results.sha256_file(args.exp16)
        or p1["telemetry"].get("valid") is not True
    ):
        raise ValueError("Invalid Part 1 source or telemetry")
    verify_part2(p2, p1["m_star"], p1["winner_tap"])
    if p2["part1_sha256"] != results.sha256_file(p1_path):
        raise ValueError("Part 2 does not match Part 1")
    g1, inputs_doc, _ = _validated_inputs(args.exp16)
    prompts = comparison.prompts(inputs_doc["workloads"])
    model = inputs_doc["model"]
    winner_tap = p1["winner_tap"]
    m_star = p1["m_star"]
    drafter_star = p2["drafter_star"]
    winner_variant = tuple(p2["winner_variant"])
    record = progress_log(args.out, 17)
    record("part3_start")

    sweep_rows = p1["sweep_rows"]
    ab_drafter_rows = p2["ab_drafter_rows"]
    ab_frspec_rows = p2["ab_frspec_rows"]
    certified_rows = p2["certified_rows"]
    all_rows = ab_drafter_rows + ab_frspec_rows + certified_rows
    p2_sha = results.sha256_file(p2_path)
    p3_ckpt_path = args.out.with_suffix(".part3.ckpt.json")
    cached_scores = {}
    if p3_ckpt_path.exists():
        loaded_p3 = results.read_json(p3_ckpt_path)
        comparison.check_contract(loaded_p3, contract)
        if loaded_p3.get("part2_sha256") != p2_sha:
            raise ValueError("Stale Part 3 checkpoint")
        cached_scores = loaded_p3["scores"]

    def _flush_p3(scores_map):
        results.write_json_atomic(
            p3_ckpt_path,
            dict(contract=contract, part2_sha256=p2_sha, scores=scores_map),
        )

    with TemporaryDirectory() as td, telemetry.TelemetrySampler() as hw:
        folder = Path(td)
        with SubprocessWorker("qwen4_oracle") as ref:
            ref._call("load", model=model)
            quality_of_traces(
                ref,
                all_rows,
                prompts,
                folder,
                cached_scores=cached_scores,
                on_flush=_flush_p3,
            )
    hardware = hw.summary()
    record("part3_telemetry", result=hardware)
    if not hardware["valid"]:
        raise RuntimeError(f"Invalid G2 Part 3 telemetry: {hardware['invalid_reasons']}")

    tiers = p1["tier2"]
    stages = score_stages(
        certified_rows,
        ab_drafter_rows,
        ab_frspec_rows,
        winner_variant,
        drafter_star,
        m_star,
        winner_tap,
        tiers,
    )
    decision = route(stages, g1, tiers, args.fix_attempt, winner_variant=winner_variant)
    summary = dict(
        experiment=17,
        contract=contract,
        route=decision,
        measured_variant=list(winner_variant),
        selected_variant=list(winner_variant),
        promotable=False,
        winner_tap=winner_tap,
        m_star=m_star,
        per_workload_m_star=p1["per_workload_m_star"],
        drafter_star=drafter_star,
        winner_variant=list(winner_variant),
        width_sweep=p1["width_sweep"],
        pairwise_ab=p2["pairwise_ab"],
        stages=stages,
        tier1=g1["tier1"],
        tier2=tiers,
        telemetry=dict(
            valid=p1["telemetry"]["valid"] and p2["telemetry"]["valid"] and hardware["valid"],
            part1=p1["telemetry"],
            part2=p2["telemetry"],
            part3=hardware,
        ),
        sweep_rows=sweep_rows,
        ab_drafter_rows=ab_drafter_rows,
        ab_frspec_rows=ab_frspec_rows,
        blocks=certified_rows,
        fix_attempt=args.fix_attempt,
        provenance=results.collect_provenance(
            experiment="exp17",
            prompt_manifest_sha256=results.sha256_file(MANIFESTS / "primary_workloads.json"),
            extra={
                "exp16_sha256": results.sha256_file(args.exp16),
                "part1_sha256": results.sha256_file(p1_path),
                "part2_sha256": results.sha256_file(p2_path),
            },
        ),
    )
    results.write_json_atomic(args.out, summary)
    p3_ckpt_path.unlink(missing_ok=True)
    record("complete", route=decision, winner=winner_variant, m_star=m_star)


def score_stages(
    certified_rows,
    ab_drafter_rows,
    ab_frspec_rows,
    winner_variant,
    drafter_star,
    m_star,
    winner_tap,
    tiers,
):
    stock_nll = {}
    stock_tps_by_key = {}
    for r in certified_rows:
        key = (r["workload"], r["mode"], r["seed"])
        a1, a2 = r["runs"]["A1"], r["runs"]["A2"]
        stock_nll[key] = mean([a1["oracle_nll"], a2["oracle_nll"]])
        stock_tps_by_key[key] = mean([a1["decode_tps"], a2["decode_tps"]])

    stock_cal = tiers[f"stock-{m_star}"].get("calibration") or quality.summarize_tier2_calibration(
        {int(k): v for k, v in tiers[f"stock-{m_star}"]["spans"].items()}
    )

    stage_sources = [
        (
            "bf16",
            False,
            certified_rows if winner_variant == ("bf16", False) else ab_drafter_rows,
            ("B1", "B2") if winner_variant == ("bf16", False) else ("A1", "A2"),
        ),
        (
            "8bit",
            False,
            certified_rows if winner_variant == ("8bit", False) else ab_drafter_rows,
            ("B1", "B2"),
        ),
        (
            drafter_star,
            True,
            certified_rows if winner_variant == (drafter_star, True) else ab_frspec_rows,
            ("B1", "B2"),
        ),
    ]

    stages = []
    for prec, fr, srows, slots in stage_sources:
        t3, perf, extra = variant_stage_verdict(
            srows,
            slots,
            m_star,
            stock_nll,
            stock_tps_by_key,
            stock_cal,
            direct=(prec, fr) == winner_variant,
        )
        stages.append(
            dict(
                precision=prec,
                frspec=fr,
                m=m_star,
                tap=winner_tap,
                tier3=t3,
                performance=perf,
                **extra,
            )
        )

    return stages


def _run_rescore(args):
    """Record a new decision without rewriting or relabelling a measured run."""
    s = results.read_json(args.out)
    if s["provenance"]["extra"]["exp16_sha256"] != results.sha256_file(args.exp16):
        raise ValueError("Wrong Experiment 16 source")
    if s["telemetry"].get("valid") is not True:
        raise ValueError("Invalid source telemetry")
    legacy = "contract" not in s
    measured = comparison.direct_variant(s["blocks"], s["m_star"], s["winner_tap"], legacy=legacy)
    fr = comparison.summarize(s["ab_frspec_rows"], legacy=legacy)
    if not legacy:
        comparison.check_contract(s, comparison.contract(args.max_tokens))
    # Historical runs lack the symmetric drift gate. Keep the reported selection
    # without asserting that a new protocol would select the same configuration.
    selected = (
        tuple(s["winner_variant"])
        if legacy
        else (
            s["drafter_star"],
            fr["promotes_plus3pct"]
            and s["tier2"][f"{s['drafter_star']}-True-{s['winner_tap']}-{s['m_star']}"]["passed"],
        )
    )
    audit = dict(
        source_sha256=results.sha256_file(args.out),
        script_sha256=results.sha256_file(__file__),
        measured_variant=measured,
        selected_variant=selected,
        reported_variant=s["winner_variant"],
        direct_match=measured == selected,
        legacy=legacy,
        promotable=False,
        route="repeat-direct-comparison" if legacy or selected != measured else "review-quality",
        measured_vs_stock=comparison.summarize(s["blocks"], legacy=legacy),
        frspec_vs_drafter=fr,
    )
    if not legacy and measured == selected:
        verify_part2(dict(s, certified_rows=s["blocks"]), s["m_star"], s["winner_tap"])
        stages = score_stages(
            s["blocks"],
            s["ab_drafter_rows"],
            s["ab_frspec_rows"],
            measured,
            s["drafter_star"],
            s["m_star"],
            s["winner_tap"],
            s["tier2"],
        )
        audit["route"] = route(
            stages, results.read_json(args.exp16), s["tier2"], args.fix_attempt, measured
        )
        audit["stages"] = stages
    dest = args.out.with_suffix(".rescore.json")
    results.write_json_atomic(dest, audit)
    results.append_jsonl_atomic(
        args.out.with_suffix(".rescore.jsonl"),
        dict(event="rescore", utc=results.utc_now_iso(), **audit),
    )
    print(dest)


def run(args):
    if args.out.exists():
        raise FileExistsError("Preserve the existing result. Use a new output path.")
    if args.stage in ("all", "part1"):
        _run_part1(args)
    if args.stage in ("all", "part2"):
        _run_part2(args)
    if args.stage in ("all", "part3"):
        _run_part3(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp16", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=("all", "part1", "part2", "part3", "rescore"), default="all")
    p.add_argument(
        "--part2-phase",
        choices=("all", "drafter", "frspec", "certified"),
        default="all",
    )
    p.add_argument("--fix-attempt", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--max-tokens", type=int)
    args = p.parse_args()
    if args.stage == "rescore":
        _run_rescore(args)
        return
    if args.out.exists():
        p.error("The result already exists. Choose a fresh output path.")
    guarded_run(run, args)


if __name__ == "__main__":
    main()
