"""CLI for the Inkling-2-Mini airtight quality & throughput test-bench."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .profiler import check_live_server, profile_inkling_components, run_throughput_bench
from .quality import (
    diff_capability_against_baseline,
    run_tier1_selftest,
    run_tier2_logit_fidelity,
    run_tier3_token_force,
    run_tier4_capability_eval,
)

MODEL_DEFAULT = "thinkingmachines/Inkling-2-Mini"
DFLASH2_DEFAULT = "incoai/Inkling-2-Mini-DFlash2"


def _load_stack(
    model: str,
    mode: str,
    drafter_repo: str | None,
    target_bits: int,
    apply_cal: bool = True,
):
    from mlx_dspark.calibrate import (
        apply_multirow_attn,
        apply_sdpa_split,
        apply_small_m,
        static_cap,
        static_tree,
    )
    from mlx_dspark.load import load_dflash, load_drafter, load_target, resolve_mode

    resolved_mode, target_id, resolved_drafter = resolve_mode(
        model, mode=mode, drafter=drafter_repo
    )
    target, tok = load_target(
        target_id,
        require_tap=resolved_mode in ("dspark", "dflash"),
        target_bits=target_bits or None,
    )
    drafter = None
    if resolved_mode == "dspark":
        drafter, _ = load_drafter(resolved_drafter)
    elif resolved_mode == "dflash":
        drafter, _ = load_dflash(resolved_drafter)
        drafter.bind(target.model)

    cap = None
    tree_nodes = None
    if apply_cal:
        apply_small_m(target, drafter, target_repo=target_id, drafter_repo=resolved_drafter, verbose=False)
        apply_sdpa_split(target, target_repo=target_id, verbose=False)
        apply_multirow_attn(target, drafter, verbose=False)
        if resolved_mode in ("dspark", "dflash"):
            cap = static_cap(
                target, drafter, mode=resolved_mode,
                target_repo=target_id, drafter_repo=resolved_drafter,
            )
            tree_nodes = static_tree(
                target, drafter, setting="auto",
                target_repo=target_id, drafter_repo=resolved_drafter,
                cap=cap, mode=resolved_mode,
            )
    return resolved_mode, target, tok, drafter, cap, tree_nodes


def _write_json(path: str | None, data: dict[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def cmd_server_check(args: argparse.Namespace) -> int:
    res = check_live_server(args.server, max_tokens=args.max_tokens)
    _write_json(args.out, res)
    print(json.dumps(res, indent=2))
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    mode, target, _tok, drafter, cap, tree = _load_stack(
        args.model, args.mode, args.drafter, args.target_bits, apply_cal=True
    )
    if args.no_fused:
        from mlx_dspark import inkling_fused as F
        F.set_enabled(target.model.language_model, False)
    widths = tuple(int(w) for w in args.widths.split(","))
    res = profile_inkling_components(
        target, drafter, mode=mode, widths=widths, ctx_len=args.ctx_len, repeats=args.repeats
    )
    res["meta"] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "mode": mode,
        "target_bits": args.target_bits,
        "static_cap": cap,
        "static_tree": tree,
        "no_fused": args.no_fused,
    }
    _write_json(args.out, res)
    print(json.dumps(res, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    mode, target, tok, drafter, cap, tree = _load_stack(
        args.model, args.mode, args.drafter, args.target_bits, apply_cal=True
    )
    if args.no_fused:
        from mlx_dspark import inkling_fused as F
        F.set_enabled(target.model.language_model, False)
    eff_cap = args.max_draft if args.max_draft is not None else cap
    if args.tree == "off":
        eff_tree = None
    elif args.tree == "auto":
        eff_tree = tree
    else:
        eff_tree = int(args.tree)
    prompts = tuple(p.strip() for p in args.prompts.split(",") if p.strip())
    res = run_throughput_bench(
        target, tok, mode=mode, drafter=drafter, max_draft=eff_cap, tree=eff_tree,
        temperature=args.temperature, max_new_tokens=args.max_tokens,
        trials=args.trials, prompts=prompts, target_tps=args.target_tps,
    )
    res["meta"] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "target_bits": args.target_bits,
        "no_fused": args.no_fused,
    }
    _write_json(args.out, res)
    print(json.dumps(res, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Run the 4-tier quality verification gate."""
    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "mode": args.mode,
        "target_bits": args.target_bits,
        "tiers_run": [],
    }
    tiers = set(t.strip() for t in args.tiers.split(",") if t.strip())

    # Always load unmodified released bf16 reference if Tiers 2 or 3 are requested with target_bits > 0
    mode, cand_target, tok, drafter, cap, tree = _load_stack(
        args.model, args.mode, args.drafter, args.target_bits, apply_cal=True
    )
    eff_cap = args.max_draft if args.max_draft is not None else cap
    eff_tree = None if args.tree == "off" else (tree if args.tree == "auto" else int(args.tree))

    if args.target_bits and ({"2", "3"} & tiers):
        from mlx_dspark.load import load_target
        ref_target, _ = load_target(args.model, require_tap=False, target_bits=None)
    else:
        ref_target = cand_target

    overall_pass = True

    if "1" in tiers:
        t1 = run_tier1_selftest(cand_target)
        report["tier1_selftest"] = t1
        report["tiers_run"].append("1")
        overall_pass = overall_pass and bool(t1["passed"])

    if "2" in tiers:
        widths = tuple(int(w) for w in args.widths.split(","))
        t2 = run_tier2_logit_fidelity(
            ref_target, cand_target, tok, widths=widths,
            max_tokens_per_text=args.ppl_tokens,
            kl_mean_gate=args.kl_gate,
            rel_ppl_gate_pct=args.ppl_gate_pct,
        )
        report["tier2_logit_fidelity"] = t2
        report["tiers_run"].append("2")
        overall_pass = overall_pass and bool(t2["passed"])

    if "3" in tiers:
        t3 = run_tier3_token_force(
            ref_target, cand_target, tok, mode=mode, drafter=drafter,
            max_draft=eff_cap, tree=eff_tree, max_new_tokens=args.tf_tokens,
        )
        report["tier3_token_force"] = t3
        report["tiers_run"].append("3")
        overall_pass = overall_pass and bool(t3["passed"])

    if "4" in tiers:
        cats = tuple(c.strip() for c in args.categories.split(",") if c.strip())
        t4 = run_tier4_capability_eval(
            server_url=args.server,
            target=None if args.server else cand_target,
            tokenizer=None if args.server else tok,
            drafter=None if args.server else drafter,
            mode=mode, max_draft=eff_cap, tree=eff_tree,
            temperature=args.temperature, max_tokens=args.eval_max_tokens,
            categories=cats, reasoning_effort=args.reasoning_effort,
        )
        report["tier4_capability"] = t4
        report["tiers_run"].append("4")
        if args.baseline:
            base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            base_t4 = base.get("tier4_capability", base)
            diff = diff_capability_against_baseline(t4, base_t4)
            report["tier4_diff_vs_baseline"] = diff
            overall_pass = overall_pass and bool(diff["no_regressions"])

    report["overall_passed"] = overall_pass
    _write_json(args.out, report)
    print(json.dumps(report, indent=2))
    return 0 if overall_pass else 1


def cmd_eval_server(args: argparse.Namespace) -> int:
    """Run Tier 4 capability suite directly against a running OpenAI-compatible server."""
    cats = tuple(c.strip() for c in args.categories.split(",") if c.strip())
    t4 = run_tier4_capability_eval(
        server_url=args.server, temperature=args.temperature,
        max_tokens=args.eval_max_tokens, categories=cats,
        reasoning_effort=args.reasoning_effort,
    )
    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "server": args.server,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "tier4_capability": t4,
    }
    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        base_t4 = base.get("tier4_capability", base)
        report["tier4_diff_vs_baseline"] = diff_capability_against_baseline(t4, base_t4)
    _write_json(args.out, report)
    print(json.dumps(report, indent=2))
    if args.baseline and not report["tier4_diff_vs_baseline"]["no_regressions"]:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="inkling-bench",
        description="Airtight quality & throughput test-bench for Inkling-2-Mini MLX kernels & drafters.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("experiment", help="Run an isolated scheduled DFlash experiment.")
    p_exp.add_argument("--schedule", required=True, help="JSON array of scheduled request rows")
    p_exp.add_argument("--out", required=True, help="Append-only JSONL evidence file")
    p_exp.add_argument("--cache-dir", required=True, help="Private calibration cache for this precision")
    p_exp.add_argument("--precision", choices=["native", "8bit", "bf16"], default="native")
    p_exp.add_argument("--model", default=MODEL_DEFAULT)
    p_exp.add_argument("--drafter", default=DFLASH2_DEFAULT)
    p_exp.add_argument("--server", default="http://127.0.0.1:18129")
    def experiment_command(args):
        from .experiment import run
        run(args)
        return 0
    p_exp.set_defaults(func=experiment_command)

    p_srv = sub.add_parser("server-check", help="Verify live server health, DFlash 2 TPS, and 2048 prefix cache.")
    p_srv.add_argument("--server", default="http://127.0.0.1:18129")
    p_srv.add_argument("--max-tokens", type=int, default=192)
    p_srv.add_argument("--out", default=None)
    p_srv.set_defaults(func=cmd_server_check)

    p_prof = sub.add_parser("profile", help="Component-level kernel micro-profiler + M3 Max roofline.")
    p_prof.add_argument("--model", default=MODEL_DEFAULT)
    p_prof.add_argument("--mode", choices=["auto", "dflash", "dspark", "baseline"], default="dflash")
    p_prof.add_argument("--drafter", default=None)
    p_prof.add_argument("--target-bits", type=int, choices=[0, 8], default=0)
    p_prof.add_argument("--no-fused", action="store_true")
    p_prof.add_argument("--widths", default="1,4,7,8")
    p_prof.add_argument("--ctx-len", type=int, default=512)
    p_prof.add_argument("--repeats", type=int, default=8)
    p_prof.add_argument("--out", default=None)
    p_prof.set_defaults(func=cmd_profile)

    p_bench = sub.add_parser("bench", help="Throughput & drafter benchmark toward >=100 TPS.")
    p_bench.add_argument("--model", default=MODEL_DEFAULT)
    p_bench.add_argument("--mode", choices=["auto", "dflash", "dspark", "baseline"], default="dflash")
    p_bench.add_argument("--drafter", default=None)
    p_bench.add_argument("--target-bits", type=int, choices=[0, 8], default=0)
    p_bench.add_argument("--max-draft", type=int, default=None)
    p_bench.add_argument("--tree", default="auto")
    p_bench.add_argument("--no-fused", action="store_true")
    p_bench.add_argument("--temperature", type=float, default=0.0)
    p_bench.add_argument("--max-tokens", type=int, default=192)
    p_bench.add_argument("--trials", type=int, default=3)
    p_bench.add_argument("--prompts", default="short_code,long_code,math_reasoning,chat_prose")
    p_bench.add_argument("--target-tps", type=float, default=100.0)
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=cmd_bench)

    p_ver = sub.add_parser("verify", help="Run 4-tier quality verification gate (Tiers 1-4).")
    p_ver.add_argument("--model", default=MODEL_DEFAULT)
    p_ver.add_argument("--mode", choices=["auto", "dflash", "dspark", "baseline"], default="dflash")
    p_ver.add_argument("--drafter", default=None)
    p_ver.add_argument("--target-bits", type=int, choices=[0, 8], default=0)
    p_ver.add_argument("--max-draft", type=int, default=None)
    p_ver.add_argument("--tree", default="auto")
    p_ver.add_argument("--tiers", default="1,2,3")
    p_ver.add_argument("--widths", default="1,4,7")
    p_ver.add_argument("--ppl-tokens", type=int, default=160)
    p_ver.add_argument("--kl-gate", type=float, default=5e-3)
    p_ver.add_argument("--ppl-gate-pct", type=float, default=0.5)
    p_ver.add_argument("--tf-tokens", type=int, default=192)
    p_ver.add_argument("--categories", default="coding,math,structured,long_context")
    p_ver.add_argument("--eval-max-tokens", type=int, default=1024)
    p_ver.add_argument("--temperature", type=float, default=0.0)
    p_ver.add_argument("--reasoning-effort", default="low")
    p_ver.add_argument("--server", default=None)
    p_ver.add_argument("--baseline", default=None)
    p_ver.add_argument("--out", default=None)
    p_ver.set_defaults(func=cmd_verify)

    p_ev = sub.add_parser("eval-server", help="Run Tier 4 capability eval suite against live server.")
    p_ev.add_argument("--server", default="http://127.0.0.1:18129")
    p_ev.add_argument("--categories", default="coding,math,structured,long_context")
    p_ev.add_argument("--eval-max-tokens", type=int, default=1024)
    p_ev.add_argument("--temperature", type=float, default=0.0)
    p_ev.add_argument("--reasoning-effort", default="low")
    p_ev.add_argument("--baseline", default=None)
    p_ev.add_argument("--out", default=None)
    p_ev.set_defaults(func=cmd_eval_server)

    return ap


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
