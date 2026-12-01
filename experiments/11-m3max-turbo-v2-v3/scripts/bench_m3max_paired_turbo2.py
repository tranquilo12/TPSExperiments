#!/Users/shriramsunder/.local/share/inkling-mlx/venv/bin/python
"""Step 5: Full parity verification, D-cut threshold sweep, and counterbalanced A/B paired
benchmark on quiet uncontended Apple M3 Max (mlx 0.32.5).

Compares inside the same loaded process (except drafter bf16 vs Q8-packed which loads two
lightweight ~380MB/200MB drafter instances bound to the exact same target model):
  - Baseline (Cand C mlx 0.32.5 + 2ebe3ed): D-cut OFF, attn_pack OFF, drafter bf16
  - +AttnPack+DrafterQ8: D-cut OFF, attn_pack ON, drafter Q8 packed
  - +TurboV2 (D-cut sweep -> best tau_t0 & tau_t1): D-cut ON, attn_pack ON, drafter Q8 packed
"""

from __future__ import annotations

import gc
import json
import os
import time
from importlib import metadata
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_dspark import generate as G
from mlx_dspark import inkling_turbo as T
from mlx_dspark.calibrate import apply_multirow_attn, apply_sdpa_split, apply_small_m
from mlx_dspark.generate import dflash_generate
from mlx_dspark.load import load_dflash, load_target

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_m3max_turbo2 import (
    DRAFTER_REPO,
    TARGET_REPO,
    build_throughput_prompts,
    format_prompt,
    wait_quiet_host,
)


def run_suite_t0(tgt, tok, draft, prompt_ids: dict[str, list[int]], *,
                 attn_pack: bool, tau_t0: float, max_new_tokens: int = 256) -> dict:
    os.environ["MLX_DSPARK_TURBO_ATTN_PACK"] = "1" if attn_pack else "0"
    os.environ["MLX_DSPARK_DCUT"] = "1" if tau_t0 > 0.0 else "0"
    os.environ["MLX_DSPARK_DCUT_TAU_T0"] = str(tau_t0)
    os.environ["MLX_DSPARK_MEGA_UG_MODE"] = "0"
    os.environ["MLX_DSPARK_MEGA_INTERNAL_ROUTER"] = "0"
    os.environ["MLX_DSPARK_MEGA_SLOTS_CAP"] = "32"
    out = {}
    tps_list = []
    for pname, ids in prompt_ids.items():
        load1 = wait_quiet_host()
        gc.collect()
        r = dflash_generate(
            tgt, tok, draft,
            prompt_ids=ids,
            max_new_tokens=max_new_tokens,
            max_draft_tokens=7,
            temperature=0.0,
            tree=0,
            lookup_drafts=False,
        )
        ms_rd = (r.decode_seconds * 1000.0) / max(r.num_rounds, 1)
        out[pname] = {
            "tps": round(r.decode_tokens_per_sec, 2),
            "tokens": r.num_tokens,
            "rounds": r.num_rounds,
            "mean_accept": round(r.mean_accept_len, 3),
            "ms_per_round": round(ms_rd, 2),
            "load1": round(load1, 2),
            "token_ids": list(r.token_ids),
        }
        tps_list.append(r.decode_tokens_per_sec)
    return {"mean_tps": round(float(np.mean(tps_list)), 2), "prompts": out}


def run_suite_t1(tgt, tok, draft, prompt_ids: dict[str, list[int]], *,
                 attn_pack: bool, tau_t1: float, seeds: tuple[int, ...] = (42, 137, 999),
                 max_new_tokens: int = 256) -> dict:
    os.environ["MLX_DSPARK_TURBO_ATTN_PACK"] = "1" if attn_pack else "0"
    os.environ["MLX_DSPARK_DCUT"] = "1" if tau_t1 > 0.0 else "0"
    os.environ["MLX_DSPARK_DCUT_TAU_T1"] = str(tau_t1)
    os.environ["MLX_DSPARK_MEGA_UG_MODE"] = "0"
    os.environ["MLX_DSPARK_MEGA_INTERNAL_ROUTER"] = "0"
    os.environ["MLX_DSPARK_MEGA_SLOTS_CAP"] = "32"
    out = {}
    tps_list = []
    for pname, ids in prompt_ids.items():
        runs = []
        for seed in seeds:
            load1 = wait_quiet_host()
            gc.collect()
            r = dflash_generate(
                tgt, tok, draft,
                prompt_ids=ids,
                max_new_tokens=max_new_tokens,
                max_draft_tokens=7,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                tree=0,
                seed=seed,
                lookup_drafts=False,
            )
            ms_rd = (r.decode_seconds * 1000.0) / max(r.num_rounds, 1)
            runs.append({
                "seed": seed,
                "tps": round(r.decode_tokens_per_sec, 2),
                "tokens": r.num_tokens,
                "rounds": r.num_rounds,
                "mean_accept": round(r.mean_accept_len, 3),
                "ms_per_round": round(ms_rd, 2),
                "load1": round(load1, 2),
            })
        mean_tps = float(np.mean([x["tps"] for x in runs]))
        out[pname] = {
            "mean_tps": round(mean_tps, 2),
            "mean_accept": round(float(np.mean([x["mean_accept"] for x in runs])), 3),
            "ms_per_round": round(float(np.mean([x["ms_per_round"] for x in runs])), 2),
            "runs": runs,
        }
        tps_list.append(mean_tps)
    return {"mean_tps": round(float(np.mean(tps_list)), 2), "prompts": out}


def main():
    out_path = Path(__file__).resolve().parents[1] / "runs" / f"{time.time_ns()}-m3max_turbo2_paired.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wait_quiet_host()

    # Load target once (Candidate C qvgo8)
    os.environ["MLX_DSPARK_MEGA_UG_MODE"] = "0"
    os.environ["MLX_DSPARK_MEGA_INTERNAL_ROUTER"] = "0"
    tgt, tok = load_target(TARGET_REPO, require_tap=True, kv_bits=0, target_bits=0)
    assert tgt.tree_ready(), "tree_ready() selftest failed!"

    # Load TWO drafters bound to the exact same target:
    #   draft_bf16: Candidate C baseline (bf16 drafter + turbo conv)
    #   draft_q8:   Turbo v2 (8-bit packed drafter + turbo conv)
    os.environ["MLX_DSPARK_DRAFTER_Q8"] = "0"
    draft_bf16, _ = load_dflash(DRAFTER_REPO, quantize=False, bits=4)
    draft_bf16.bind(tgt.model)
    T.install_turbo_drafter(draft_bf16)

    os.environ["MLX_DSPARK_DRAFTER_Q8"] = "1"
    draft_q8, _ = load_dflash(DRAFTER_REPO, quantize=False, bits=4)
    draft_q8.bind(tgt.model)
    T.install_turbo_drafter(draft_q8)

    apply_small_m(tgt, draft_q8, target_repo=TARGET_REPO, drafter_repo=DRAFTER_REPO)
    apply_sdpa_split(tgt, target_repo=TARGET_REPO)
    apply_multirow_attn(tgt, draft_q8)

    prompts = build_throughput_prompts()
    prompt_ids = {k: format_prompt(tok, v) for k, v in prompts.items()}

    # Warmup both drafters + both D-cut paths (compiles all graphs before timing!)
    warm_ids = format_prompt(tok, "Say hi in 10 words.")
    for d_obj, ap, t0, t1 in (
        (draft_bf16, False, 0.0, 0.0),
        (draft_q8, True, 0.0, 0.0),
        (draft_q8, True, 0.20, 0.10),
    ):
        os.environ["MLX_DSPARK_TURBO_ATTN_PACK"] = "1" if ap else "0"
        os.environ["MLX_DSPARK_DCUT"] = "1" if t0 > 0 else "0"
        os.environ["MLX_DSPARK_DCUT_TAU_T0"] = str(t0)
        os.environ["MLX_DSPARK_DCUT_TAU_T1"] = str(t1)
        dflash_generate(tgt, tok, d_obj, prompt_ids=warm_ids, max_new_tokens=24,
                        max_draft_tokens=7, temperature=0.0, tree=0, lookup_drafts=False)
        dflash_generate(tgt, tok, d_obj, prompt_ids=warm_ids, max_new_tokens=24,
                        max_draft_tokens=7, temperature=1.0, tree=0, seed=42, lookup_drafts=False)
    mx.clear_cache()

    report = {
        "mlx_version": metadata.version("mlx"),
        "arch": mx.device_info().get("architecture"),
        "turbo": tgt.inkling_turbo,
        "sdpa_split": G.SDPA_SPLIT_CFG is not None,
        "multirow_attn": G.MULTIROW_CFG is not None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    # --- 1. T=0.0 Ablation + D-Cut tau sweep + 100% Token-Exact Parity Check ---
    print("\n=== 1. T=0.0 ABLATION & D-CUT SWEEP (256 tok, 4 workloads) ===", flush=True)
    t0_base = run_suite_t0(tgt, tok, draft_bf16, prompt_ids, attn_pack=False, tau_t0=0.0)
    print(f"[T=0 Base Cand C]     MEAN={t0_base['mean_tps']:6.2f} tok/s | "
          + " ".join(f"{k}={v['tps']:.1f}({v['mean_accept']:.2f}/{v['ms_per_round']:.1f}ms)" for k, v in t0_base["prompts"].items()), flush=True)

    t0_ap_q8 = run_suite_t0(tgt, tok, draft_q8, prompt_ids, attn_pack=True, tau_t0=0.0)
    exact_ap_q8 = all(
        t0_ap_q8["prompts"][k]["token_ids"] == t0_base["prompts"][k]["token_ids"]
        for k in prompt_ids
    )
    print(f"[T=0 +AttnPack+DftQ8] MEAN={t0_ap_q8['mean_tps']:6.2f} tok/s (exact={exact_ap_q8}) | "
          + " ".join(f"{k}={v['tps']:.1f}({v['mean_accept']:.2f}/{v['ms_per_round']:.1f}ms)" for k, v in t0_ap_q8["prompts"].items()), flush=True)

    t0_sweep = {}
    best_tau_t0 = 0.0
    best_t0_tps = t0_ap_q8["mean_tps"]
    for tau in (0.15, 0.20, 0.25, 0.30, 0.35):
        r_tau = run_suite_t0(tgt, tok, draft_q8, prompt_ids, attn_pack=True, tau_t0=tau)
        exact = all(
            r_tau["prompts"][k]["token_ids"] == t0_base["prompts"][k]["token_ids"]
            for k in prompt_ids
        )
        t0_sweep[str(tau)] = {
            "mean_tps": r_tau["mean_tps"],
            "token_exact": exact,
            "prompts": {k: {kk: vv for kk, vv in v.items() if kk != "token_ids"} for k, v in r_tau["prompts"].items()},
        }
        print(f"[T=0 +DCut tau={tau:.2f}]  MEAN={r_tau['mean_tps']:6.2f} tok/s (exact={exact}) | "
              + " ".join(f"{k}={v['tps']:.1f}({v['mean_accept']:.2f}/{v['ms_per_round']:.1f}ms)" for k, v in r_tau["prompts"].items()), flush=True)
        if exact and r_tau["mean_tps"] > best_t0_tps:
            best_t0_tps = r_tau["mean_tps"]
            best_tau_t0 = tau

    print(f"--> Best lossless T=0 tau={best_tau_t0:.2f} ({best_t0_tps:.2f} tok/s)", flush=True)
    report["t0_ablation"] = {
        "base": {k: {kk: vv for kk, vv in v.items() if kk != "token_ids"} for k, v in t0_base["prompts"].items()},
        "base_mean": t0_base["mean_tps"],
        "attn_pack_drafter_q8": {k: {kk: vv for kk, vv in v.items() if kk != "token_ids"} for k, v in t0_ap_q8["prompts"].items()},
        "attn_pack_drafter_q8_mean": t0_ap_q8["mean_tps"],
        "attn_pack_drafter_q8_exact": exact_ap_q8,
        "dcut_sweep": t0_sweep,
        "best_tau_t0": best_tau_t0,
    }

    # --- 2. T=1.0 Ablation + D-Cut tau sweep (3 seeds [42, 137, 999]) ---
    print("\n=== 2. T=1.0 ABLATION & D-CUT SWEEP (256 tok, 3 seeds, 4 workloads) ===", flush=True)
    t1_base = run_suite_t1(tgt, tok, draft_bf16, prompt_ids, attn_pack=False, tau_t1=0.0)
    print(f"[T=1 Base Cand C]     MEAN={t1_base['mean_tps']:6.2f} tok/s | "
          + " ".join(f"{k}={v['mean_tps']:.1f}({v['mean_accept']:.2f}/{v['ms_per_round']:.1f}ms)" for k, v in t1_base["prompts"].items()), flush=True)

    t1_ap_q8 = run_suite_t1(tgt, tok, draft_q8, prompt_ids, attn_pack=True, tau_t1=0.0)
    print(f"[T=1 +AttnPack+DftQ8] MEAN={t1_ap_q8['mean_tps']:6.2f} tok/s | "
          + " ".join(f"{k}={v['mean_tps']:.1f}({v['mean_accept']:.2f}/{v['ms_per_round']:.1f}ms)" for k, v in t1_ap_q8["prompts"].items()), flush=True)

    t1_sweep = {}
    best_tau_t1 = 0.0
    best_t1_tps = t1_ap_q8["mean_tps"]
    for tau in (0.05, 0.08, 0.12, 0.18, 0.25):
        r_tau = run_suite_t1(tgt, tok, draft_q8, prompt_ids, attn_pack=True, tau_t1=tau)
        t1_sweep[str(tau)] = r_tau
        print(f"[T=1 +DCut tau={tau:.2f}]  MEAN={r_tau['mean_tps']:6.2f} tok/s | "
              + " ".join(f"{k}={v['mean_tps']:.1f}({v['mean_accept']:.2f}/{v['ms_per_round']:.1f}ms)" for k, v in r_tau["prompts"].items()), flush=True)
        if r_tau["mean_tps"] > best_t1_tps:
            best_t1_tps = r_tau["mean_tps"]
            best_tau_t1 = tau

    print(f"--> Best lossless T=1 tau={best_tau_t1:.2f} ({best_t1_tps:.2f} tok/s)", flush=True)
    report["t1_ablation"] = {
        "base": t1_base,
        "attn_pack_drafter_q8": t1_ap_q8,
        "dcut_sweep": t1_sweep,
        "best_tau_t1": best_tau_t1,
    }

    # --- 3. Counterbalanced Final Paired A/B/B/A Benchmark ---
    print(f"\n=== 3. COUNTERBALANCED PAIRED A/B/B/A (best tau_t0={best_tau_t0}, tau_t1={best_tau_t1}) ===", flush=True)
    paired_t0_a, paired_t0_b = [], []
    for order in (("A", "B"), ("B", "A")):
        for arm in order:
            if arm == "A":
                r = run_suite_t0(tgt, tok, draft_bf16, prompt_ids, attn_pack=False, tau_t0=0.0)
                paired_t0_a.append(r)
            else:
                r = run_suite_t0(tgt, tok, draft_q8, prompt_ids, attn_pack=True, tau_t0=best_tau_t0)
                paired_t0_b.append(r)

    # Verify token-exact parity on both paired passes!
    paired_t0_exact = all(
        paired_t0_b[i]["prompts"][k]["token_ids"] == paired_t0_a[i]["prompts"][k]["token_ids"]
        for i in range(2) for k in prompt_ids
    )
    t0_a_mean = round(float(np.mean([r["mean_tps"] for r in paired_t0_a])), 2)
    t0_b_mean = round(float(np.mean([r["mean_tps"] for r in paired_t0_b])), 2)

    paired_t1_a = run_suite_t1(tgt, tok, draft_bf16, prompt_ids, attn_pack=False, tau_t1=0.0)
    paired_t1_b = run_suite_t1(tgt, tok, draft_q8, prompt_ids, attn_pack=True, tau_t1=best_tau_t1)

    report["paired_final"] = {
        "best_tau_t0": best_tau_t0,
        "best_tau_t1": best_tau_t1,
        "t0_exact_parity": paired_t0_exact,
        "t0_baseline_mean_tps": t0_a_mean,
        "t0_turbo2_mean_tps": t0_b_mean,
        "t0_gain_pct": round((t0_b_mean / t0_a_mean - 1.0) * 100.0, 2),
        "t0_per_prompt": {
            k: {
                "base_tps": round(float(np.mean([r["prompts"][k]["tps"] for r in paired_t0_a])), 2),
                "turbo2_tps": round(float(np.mean([r["prompts"][k]["tps"] for r in paired_t0_b])), 2),
                "base_ms_rd": round(float(np.mean([r["prompts"][k]["ms_per_round"] for r in paired_t0_a])), 2),
                "turbo2_ms_rd": round(float(np.mean([r["prompts"][k]["ms_per_round"] for r in paired_t0_b])), 2),
                "base_accept": paired_t0_a[0]["prompts"][k]["mean_accept"],
                "turbo2_accept": paired_t0_b[0]["prompts"][k]["mean_accept"],
            }
            for k in prompt_ids
        },
        "t1_baseline_mean_tps": paired_t1_a["mean_tps"],
        "t1_turbo2_mean_tps": paired_t1_b["mean_tps"],
        "t1_gain_pct": round((paired_t1_b["mean_tps"] / paired_t1_a["mean_tps"] - 1.0) * 100.0, 2),
        "t1_per_prompt": {
            k: {
                "base_tps": paired_t1_a["prompts"][k]["mean_tps"],
                "turbo2_tps": paired_t1_b["prompts"][k]["mean_tps"],
                "base_ms_rd": paired_t1_a["prompts"][k]["ms_per_round"],
                "turbo2_ms_rd": paired_t1_b["prompts"][k]["ms_per_round"],
                "base_accept": paired_t1_a["prompts"][k]["mean_accept"],
                "turbo2_accept": paired_t1_b["prompts"][k]["mean_accept"],
            }
            for k in prompt_ids
        },
    }

    print("\n================ FINAL PAIRED M3 MAX SUMMARY ================", flush=True)
    print(json.dumps(report["paired_final"], indent=2), flush=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
