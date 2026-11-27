"""Run Tier 4 22-task capability eval (coding, math, structured, long_context) on Turbo candidates.

Matches `baselines/tier4_live_dflash2.json` (`reasoning_effort="low"`, `max_tokens=1024`, `temperature=0.0`).
Compares every candidate against both the in-process baseline (if run) and saved `tier4_live_dflash2.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_dspark import inkling_fused as F
from mlx_dspark.generate import dflash_generate, encode_messages

from inkling_bench import turbo_kernels as TK
from inkling_bench.cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
from inkling_bench.quality import (
    _grade_coding,
    _grade_long_context,
    _grade_math,
    _grade_structured,
    diff_capability_against_baseline,
)
from inkling_bench.tasks import CODING_TASKS, LONG_CONTEXT_TASKS, MATH_TASKS, STRUCTURED_TASKS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_turbo_gates import precision_scope


def eval_22_tasks(target, tok, drafter, max_tokens: int = 1024) -> dict:
    results = []
    by_cat: dict[str, dict[str, int]] = {}

    def run_one(prompt: str):
        pids = encode_messages(tok, [{"role": "user", "content": prompt}], reasoning_effort="low")
        res = dflash_generate(
            target, tok, drafter,
            prompt_ids=pids,
            max_new_tokens=max_tokens,
            max_draft_tokens=7,
            tree=0,
            temperature=0.0,
        )
        mx.clear_cache()
        raw_text = tok.decode(res.token_ids, skip_special_tokens=False)
        return raw_text, {
            "wall_s": round(res.seconds, 3),
            "decode_tps": round(res.decode_tokens_per_sec, 2),
            "accept_len": round(res.mean_accept_len, 2),
            "tokens": res.num_tokens,
        }

    def record(cat: str, tid: str, ok: bool, detail: str, meta: dict):
        results.append({"category": cat, "id": tid, "passed": ok, "detail": detail, "meta": meta})
        slot = by_cat.setdefault(cat, {"passed": 0, "total": 0})
        slot["total"] += 1
        if ok:
            slot["passed"] += 1
        print(f"    [{cat:12s}] {tid:28s} -> {'PASS' if ok else 'FAIL'} ({detail}) [{meta['tokens']} tok, {meta['decode_tps']} tps]", flush=True)

    for t in CODING_TASKS:
        txt, meta = run_one(t.prompt)
        ok, detail = _grade_coding(txt, t.test_code)
        record("coding", t.id, ok, detail, meta)
    for t in MATH_TASKS:
        txt, meta = run_one(t.prompt)
        ok, detail = _grade_math(txt, t.expected)
        record("math", t.id, ok, detail, meta)
    for t in STRUCTURED_TASKS:
        txt, meta = run_one(t.prompt)
        ok, detail = _grade_structured(txt, t.check_kind, t.spec)
        record("structured", t.id, ok, detail, meta)
    for t in LONG_CONTEXT_TASKS:
        txt, meta = run_one(t.prompt)
        ok, detail = _grade_long_context(txt, t.expected_substrings)
        record("long_context", t.id, ok, detail, meta)

    total_ok = sum(1 for r in results if r["passed"])
    total_n = len(results)
    return {
        "score": f"{total_ok}/{total_n}",
        "pass_rate": round(total_ok / max(total_n, 1), 4),
        "by_category": {
            cat: {**s, "pass_rate": round(s["passed"] / max(s["total"], 1), 4)}
            for cat, s in by_cat.items()
        },
        "tasks": results,
    }


def main():
    tps_root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["base", "B", "C"], choices=["base", "A", "B", "C"])
    ap.add_argument(
        "--live-baseline",
        type=Path,
        default=tps_root / "experiments" / "01-baseline-gguf-vs-mlx" / "runs" / "tier4_live_dflash2.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=tps_root / "experiments" / "06-turbo-megamoe-qvgo8" / "runs" / "turbo_tier4_results.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    _, target, tok, drafter, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
    lm = target.model.language_model

    live_path = args.live_baseline
    live_base = json.loads(live_path.read_text())["tier4_capability"] if live_path.exists() else None

    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arms": {}}
    arm_cfg = {
        "base": ("bf16", False),
        "A": ("bf16", True),
        "B": ("head_only", True),
        "C": ("head_qvgo", True),
    }

    for arm in args.arms:
        pmode, use_turbo = arm_cfg[arm]
        print(f"\n=== TIER 4 (22 tasks): Arm {arm} (precision={pmode}, turbo={use_turbo}) ===", flush=True)
        F.set_packed(lm, True, min_keys=1024)
        with precision_scope(lm, pmode):
            ctx = (
                TK.turbo_scope(target, drafter, mega_moe=True, mega_internal_router=False, fuse_qrsg=True)
                if use_turbo
                else contextlib.nullcontext()
            )
            with ctx:
                res = eval_22_tasks(target, tok, drafter, max_tokens=1024)
        entry = {"capability": res}
        if live_base is not None:
            entry["diff_vs_live_baseline"] = diff_capability_against_baseline(res, live_base)
        if "base" in out["arms"] and arm != "base":
            entry["diff_vs_inproc_baseline"] = diff_capability_against_baseline(res, out["arms"]["base"]["capability"])
        out["arms"][arm] = entry
        print(
            f"  >>> Arm {arm} SCORE = {res['score']} ({res['pass_rate']*100:.1f}%) | "
            f"vs_live={entry.get('diff_vs_live_baseline', {}).get('no_regressions')} "
            f"regs={entry.get('diff_vs_live_baseline', {}).get('regressions')}",
            flush=True,
        )

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
