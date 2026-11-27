"""Counterbalanced, multi-seed paired final benchmark for verified Turbo candidates.

Measures:
  - T=0.0 (256 tokens, tree=0, counterbalanced 2 passes: forward + reverse arm order)
  - T=1.0 (256 tokens, 3 seeds [42, 137, 999], Baseline Chain vs Verified Candidates with
    ONE-SYNC GPU Sampled Tree AND Candidate A Chain so kernel vs tree gains decompose cleanly!)
  - Memory/swap & AC-power telemetry, `mx.clear_cache()` between every prompt, 1.5s cool-down between arms.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_dspark import inkling_fused as F
from mlx_dspark.generate import dflash_generate, encode_messages

from inkling_bench import turbo_kernels as TK
from inkling_bench.cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
from inkling_bench.tasks import THROUGHPUT_PROMPTS
from inkling_bench.tree_sampling import dflash_generate_sampled_tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_turbo_gates import precision_scope


def sys_telemetry() -> dict:
    try:
        swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        batt = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0].strip()
    except Exception:
        swap, batt = "", ""
    import os
    la1, la5, la15 = os.getloadavg()
    return {"swap": swap, "power": batt, "loadavg_1m": round(la1, 2), "loadavg_5m": round(la5, 2)}


def wait_for_quiet_host(max_load: float = 12.0, timeout_s: float = 120.0) -> float:
    import os
    t_wait = time.time()
    la = os.getloadavg()[0]
    while la > max_load and (time.time() - t_wait) < timeout_s:
        print(f"  [host-guard] loadavg_1m={la:.1f} > {max_load}, waiting 5s...", flush=True)
        time.sleep(5.0)
        la = os.getloadavg()[0]
    return round(la, 2)


def main():
    tps_root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["base", "A", "B", "C"], choices=["base", "A", "B", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 999])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--out",
        type=Path,
        default=tps_root / "experiments" / "06-turbo-megamoe-qvgo8" / "runs" / "turbo_final_bench.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    _, target, tok, drafter, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
    lm = target.model.language_model
    prompts = {
        k: encode_messages(tok, [{"role": "user", "content": v}], reasoning_effort="none")
        for k, v in THROUGHPUT_PROMPTS.items()
    }
    pnames = list(prompts.keys())

    # Warmup every code path once
    _ = dflash_generate(target, tok, drafter, prompt_ids=prompts["chat_prose"], max_new_tokens=16, max_draft_tokens=7, temperature=0.0, tree=0)
    with TK.turbo_scope(target, drafter, mega_moe=True, mega_internal_router=False, fuse_qrsg=True):
        _ = dflash_generate(target, tok, drafter, prompt_ids=prompts["chat_prose"], max_new_tokens=16, max_draft_tokens=7, temperature=0.0, tree=0)
        _ = dflash_generate_sampled_tree(
            target, tok, drafter, prompt_ids=prompts["chat_prose"],
            max_new_tokens=16, max_draft_tokens=7, n_tree_nodes=7, max_branch=3,
            branch_alpha=0.72, proposal_temp_scale=0.85, temperature=1.0, seed=42,
        )
    mx.clear_cache()

    arm_spec = {
        "base": ("bf16", False, "Installed Baseline (bf16, stock kernels)"),
        "A": ("bf16", True, "Cand A: 100% Released bf16 + Turbo + L2-MegaMoE"),
        "B": ("head_only", True, "Cand B: head_only 8b gs64 + Turbo + L2-MegaMoE"),
        "C": ("head_qvgo", True, "Cand C: head 8b gs64 + qvgo 8b gs32 + Turbo"),
    }

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "telemetry_start": sys_telemetry(),
        "max_tokens": args.max_tokens,
        "seeds_t1": args.seeds,
        "arms": {a: arm_spec[a][2] for a in args.arms},
        "t0": {},
        "t1": {},
    }

    # ---- Counterbalanced T=0.0 (2 passes: forward + reverse order across arms) ----
    print("=== 1. Counterbalanced T=0.0 Benchmark (2 passes: fwd + rev, 256 tok) ===", flush=True)
    t0_raw: dict[str, dict[str, list[dict]]] = {a: {p: [] for p in pnames} for a in args.arms}
    t0_order = list(args.arms) + list(reversed(args.arms))
    for pass_idx, arm in enumerate(t0_order):
        pmode, use_turbo, _ = arm_spec[arm]
        F.set_packed(lm, True, min_keys=1024)
        mx.clear_cache()
        wait_for_quiet_host(max_load=18.0, timeout_s=90.0)
        time.sleep(1.5)
        with precision_scope(lm, pmode):
            ctx = (
                TK.turbo_scope(target, drafter, mega_moe=True, mega_internal_router=False, fuse_qrsg=True)
                if use_turbo
                else contextlib.nullcontext()
            )
            with ctx:
                for p in pnames:
                    mx.clear_cache()
                    r = dflash_generate(
                        target, tok, drafter,
                        prompt_ids=prompts[p],
                        max_new_tokens=args.max_tokens,
                        max_draft_tokens=7,
                        tree=0,
                        temperature=0.0,
                    )
                    t0_raw[arm][p].append({
                        "tps": round(r.decode_tokens_per_sec, 2),
                        "accept": round(r.mean_accept_len, 3),
                        "ms_per_round": round(1000.0 * r.decode_seconds / max(r.num_rounds, 1), 2),
                        "rounds": r.num_rounds,
                        "tokens": r.num_tokens,
                    })
        pass_mean = statistics.mean(t0_raw[arm][p][-1]["tps"] for p in pnames)
        print(f"  [T=0 pass {pass_idx+1}/{len(t0_order)} arm={arm:4s}] MEAN={pass_mean:5.1f} | " +
              " | ".join(f"{p[:4]}={t0_raw[arm][p][-1]['tps']:5.1f}({t0_raw[arm][p][-1]['accept']:.2f},{t0_raw[arm][p][-1]['ms_per_round']:.1f}ms)" for p in pnames), flush=True)

    for arm in args.arms:
        summary = {}
        for p in pnames:
            runs = t0_raw[arm][p]
            summary[p] = {
                "tps": round(statistics.mean(x["tps"] for x in runs), 2),
                "accept": round(statistics.mean(x["accept"] for x in runs), 3),
                "ms_per_round": round(statistics.mean(x["ms_per_round"] for x in runs), 2),
                "runs": runs,
            }
        summary["mean_tps"] = round(statistics.mean(summary[p]["tps"] for p in pnames), 2)
        summary["mean_ms_per_round"] = round(statistics.mean(summary[p]["ms_per_round"] for p in pnames), 2)
        report["t0"][arm] = summary

    # ---- Multi-Seed Counterbalanced T=1.0 (3 seeds: base-chain, A-chain, A-tree, B-tree, C-tree) ----
    print("\n=== 2. Multi-Seed Counterbalanced T=1.0 Benchmark (3 seeds, 256 tok) ===", flush=True)
    t1_configs = []
    if "base" in args.arms:
        t1_configs.append(("base_chain", "bf16", False, "chain"))
    if "A" in args.arms:
        t1_configs.append(("A_chain", "bf16", True, "chain"))
        t1_configs.append(("A_tree", "bf16", True, "tree"))
    if "B" in args.arms:
        t1_configs.append(("B_tree", "head_only", True, "tree"))
    if "C" in args.arms:
        t1_configs.append(("C_tree", "head_qvgo", True, "tree"))

    t1_raw: dict[str, dict[str, list[dict]]] = {cfg[0]: {p: [] for p in pnames} for cfg in t1_configs}
    for s_idx, seed in enumerate(args.seeds):
        order = t1_configs if s_idx % 2 == 0 else list(reversed(t1_configs))
        for cname, pmode, use_turbo, dmode in order:
            F.set_packed(lm, True, min_keys=1024)
            mx.clear_cache()
            wait_for_quiet_host(max_load=18.0, timeout_s=90.0)
            time.sleep(1.5)
            with precision_scope(lm, pmode):
                ctx = (
                    TK.turbo_scope(target, drafter, mega_moe=True, mega_internal_router=False, fuse_qrsg=True)
                    if use_turbo
                    else contextlib.nullcontext()
                )
                with ctx:
                    for p in pnames:
                        mx.clear_cache()
                        if dmode == "chain":
                            r = dflash_generate(
                                target, tok, drafter,
                                prompt_ids=prompts[p],
                                max_new_tokens=args.max_tokens,
                                max_draft_tokens=7,
                                temperature=1.0,
                                seed=seed,
                            )
                        else:
                            r = dflash_generate_sampled_tree(
                                target, tok, drafter,
                                prompt_ids=prompts[p],
                                max_new_tokens=args.max_tokens,
                                max_draft_tokens=7,
                                n_tree_nodes=7,
                                max_branch=3,
                                branch_alpha=0.72,
                                proposal_temp_scale=0.85,
                                temperature=1.0,
                                seed=seed,
                            )
                        t1_raw[cname][p].append({
                            "seed": seed,
                            "tps": round(r.decode_tokens_per_sec, 2),
                            "accept": round(r.mean_accept_len, 3),
                            "ms_per_round": round(1000.0 * r.decode_seconds / max(r.num_rounds, 1), 2),
                            "tree_rounds": r.tree_rounds,
                            "rounds": r.num_rounds,
                        })
            s_mean = statistics.mean(t1_raw[cname][p][-1]["tps"] for p in pnames)
            print(f"  [T=1 seed={seed:3d} {cname:10s}] MEAN={s_mean:5.1f} | " +
                  " | ".join(f"{p[:4]}={t1_raw[cname][p][-1]['tps']:5.1f}({t1_raw[cname][p][-1]['accept']:.2f},{t1_raw[cname][p][-1]['ms_per_round']:.1f}ms)" for p in pnames), flush=True)

    for cname, _, _, _ in t1_configs:
        summary = {}
        for p in pnames:
            runs = t1_raw[cname][p]
            summary[p] = {
                "tps": round(statistics.mean(x["tps"] for x in runs), 2),
                "tps_std": round(statistics.stdev(x["tps"] for x in runs), 2) if len(runs) > 1 else 0.0,
                "accept": round(statistics.mean(x["accept"] for x in runs), 3),
                "ms_per_round": round(statistics.mean(x["ms_per_round"] for x in runs), 2),
                "runs": runs,
            }
        summary["mean_tps"] = round(statistics.mean(summary[p]["tps"] for p in pnames), 2)
        summary["mean_ms_per_round"] = round(statistics.mean(summary[p]["ms_per_round"] for p in pnames), 2)
        report["t1"][cname] = summary

    report["telemetry_end"] = sys_telemetry()
    report["elapsed_seconds"] = round(time.time() - t0, 1)

    print("\n=== FINAL SUMMARY ===", flush=True)
    print("T=0.0 (2-pass counterbalanced mean):")
    for arm in args.arms:
        s = report["t0"][arm]
        print(f"  {arm:10s}: MEAN={s['mean_tps']:5.1f} TPS ({s['mean_ms_per_round']:4.1f} ms/rnd) | " +
              " | ".join(f"{p[:4]}={s[p]['tps']:5.1f}({s[p]['accept']:.2f})" for p in pnames))
    print("T=1.0 (3-seed counterbalanced mean):")
    for cname, _, _, _ in t1_configs:
        s = report["t1"][cname]
        print(f"  {cname:10s}: MEAN={s['mean_tps']:5.1f} TPS ({s['mean_ms_per_round']:4.1f} ms/rnd) | " +
              " | ".join(f"{p[:4]}={s[p]['tps']:5.1f}({s[p]['accept']:.2f})" for p in pnames))

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
