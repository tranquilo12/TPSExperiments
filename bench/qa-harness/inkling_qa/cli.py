"""Unified CLI for the Inkling-2-Mini Prompt/Response QA & Regression Harness."""

from __future__ import annotations

import argparse
from pathlib import Path

from .arms import ARM_SUITES, ARMS, check_arm_availability, resolve_arm_list
from .datasets_loader import DEFAULT_MANIFEST_DIR, PROFILES, prepare_manifest
from .report import analyze_and_render
from .runner import run_qa_suite
from .worker_oracle import score_run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="inkling_qa",
        description="Prompt/Response QA & Quality Regression Harness across all Inkling-2-Mini TPS stages",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-arms", help="List registered optimization arms and local availability")
    p_list.add_argument("--suite", choices=list(ARM_SUITES), default=None)

    p_prep = sub.add_parser("prepare", help="Download public HF benchmarks and freeze deterministic manifests")
    p_prep.add_argument("--profile", choices=list(PROFILES), default="standard")
    p_prep.add_argument("--out-dir", type=Path, default=DEFAULT_MANIFEST_DIR)

    p_run = sub.add_parser("run", help="Execute QA sweep across isolated arm subprocesses")
    p_run.add_argument("--profile", choices=list(PROFILES), default="standard")
    p_run.add_argument("--suite", choices=list(ARM_SUITES), default="journey")
    p_run.add_argument("--arms", nargs="+", default=None, help="Explicit arm IDs overriding --suite")
    p_run.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    p_run.add_argument("--run-dir", type=Path, default=None)
    p_run.add_argument("--resume", type=Path, default=None)
    p_run.add_argument("--reasoning-effort", default="none")
    p_run.add_argument("--max-tokens", type=int, default=1024)
    p_run.add_argument("--temperatures", default="0.0")
    p_run.add_argument("--seeds", default="42,137,999")
    p_run.add_argument("--kl-widths", default="1,8")
    p_run.add_argument("--skip-kl", action="store_true")
    p_run.add_argument("--skip-oracle", action="store_true")
    p_run.add_argument("--keep-kl-ref", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_ora = sub.add_parser("oracle", help="Run clean-room Stock Oracle scoring on a completed run directory")
    p_ora.add_argument("--run-dir", type=Path, required=True)
    p_ora.add_argument("--max-prompt-tokens", type=int, default=16384)

    p_ana = sub.add_parser("analyze", help="Re-analyze a run directory and regenerate report.{json,md,html}")
    p_ana.add_argument("--run-dir", type=Path, required=True)
    p_ana.add_argument("--ref-arm", default="stock_mlx_bf16")

    args = ap.parse_args(argv)

    if args.cmd == "list-arms":
        specs = resolve_arm_list(suite=args.suite) if args.suite else sorted(
            ARMS.values(), key=lambda a: (a.stage_order, a.arm_id)
        )
        print(f"{'Stage':>5s} | {'Arm ID':30s} | {'Backend':12s} | {'Lossless':8s} | {'Status':7s} | Detail")
        print("-" * 105)
        for a in specs:
            ok, msg = check_arm_availability(a)
            st = "READY" if ok else "MISSING"
            ll = "yes" if a.expected_lossless else "no"
            print(f"{a.stage_order:5d} | {a.arm_id:30s} | {a.backend:12s} | {ll:8s} | {st:7s} | {msg}")
        return 0

    if args.cmd == "prepare":
        jsonl_p, meta_p = prepare_manifest(args.profile, out_dir=args.out_dir)
        print(f"Prepared manifest: {jsonl_p}")
        print(f"Metadata & hashes: {meta_p}")
        return 0

    if args.cmd == "run":
        out = run_qa_suite(
            profile=args.profile,
            suite=None if args.arms else args.suite,
            arm_ids=args.arms,
            manifest_dir=args.manifest_dir,
            run_dir=args.run_dir,
            resume_dir=args.resume,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            temperatures=args.temperatures,
            seeds=args.seeds,
            kl_widths=args.kl_widths,
            skip_kl=args.skip_kl,
            skip_oracle=args.skip_oracle,
            keep_kl_ref=args.keep_kl_ref,
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            print(f"Run complete: {out}")
        return 0

    if args.cmd == "oracle":
        out = score_run_dir(args.run_dir, max_oracle_prompt_tokens=args.max_prompt_tokens)
        print(f"Saved Stock Oracle scores: {out}")
        return 0

    if args.cmd == "analyze":
        jp, mp, hp = analyze_and_render(args.run_dir, ref_arm=args.ref_arm)
        print(f"Generated: {jp}\n           {mp}\n           {hp}")
        return 0

    return 1
