#!/Users/shriramsunder/.local/share/inkling-mlx/venv/bin/python
"""Final counterbalanced paired A/B/B/A benchmark on quiet uncontended M3 Max (mlx 0.32.5).
  Arm A (Cand C mlx 0.32.5 + 2ebe3ed): D-cut OFF, Drafter bf16
  Arm B (Turbo v2):                    MegaMoE v2 GPU D-cut (tau_t0=0.25, tau_t1=0.12)
                                       + Strided P2 + 8-bit Packed DFlash 2 Drafter
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_dspark import generate as G
from mlx_dspark import inkling_fused as F
from mlx_dspark import inkling_turbo as T
from mlx_dspark.calibrate import apply_multirow_attn, apply_sdpa_split, apply_small_m
from mlx_dspark.generate import dflash_generate
from mlx_dspark.load import load_dflash, load_target

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_m3max_turbo2 import (
    DRAFTER_REPO,
    TARGET_REPO,
    build_throughput_prompts,
    format_prompt,
    wait_quiet_host,
)


def main():
    out_path = Path(__file__).resolve().parents[1] / "runs" / f"{time.time_ns()}-m3max_turbo2_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wait_quiet_host()

    tgt, tok = load_target(TARGET_REPO, require_tap=True, kv_bits=0, target_bits=0)
    assert tgt.tree_ready(), "tree_ready() selftest failed!"

    # Verify bit-exactness of strided_p2 vs F.packed_attention and row_mask active rows
    from mlx_dspark.tree import synthetic_tree, to_device
    tap = [1, 10, 20, 30]
    c_chk = tgt.make_cache()
    tgt.prefill(mx.array([list(range(100, 228))], dtype=mx.int32), c_chk, tap, want_logits=False)
    dt_chk = to_device(synthetic_tree(7, 7, anchor=100), conv_k=4)
    mx.eval(dt_chk.tokens, dt_chk.parent, dt_chk.depth, dt_chk.anc, dt_chk.bits, dt_chk.conv_idx)
    l_full, f_full = tgt.verify_tree(dt_chk, c_chk, tap)
    mx.eval(l_full, f_full)
    tgt._txn.abort(); tgt._txn = None
    rm4 = mx.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=mx.uint8)
    with T.row_mask_scope(rm4):
        l_m4, f_m4 = tgt.verify_tree(dt_chk, c_chk, tap)
        mx.eval(l_m4, f_m4)
    tgt._txn.abort(); tgt._txn = None
    mask_max_abs = float(mx.abs(l_full[:, :4] - l_m4[:, :4]).max().item())
    fused_max_abs = float(mx.abs(f_full[:, :4].astype(mx.float32) - f_m4[:, :4].astype(mx.float32)).max().item())
    print(f"[parity] 48-visit verify_tree row_mask(4) active-row max_abs: logits={mask_max_abs} fused={fused_max_abs}", flush=True)
    assert mask_max_abs == 0.0 and fused_max_abs == 0.0

    # Load baseline bf16 drafter & Turbo v2 8-bit packed drafter bound to the SAME target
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
    pids = {k: format_prompt(tok, v) for k, v in prompts.items()}

    # Warmup both arms cleanly
    warm_ids = format_prompt(tok, "Say hi in 10 words.")
    for d_obj, dcut in ((draft_bf16, "0"), (draft_q8, "1")):
        os.environ["MLX_DSPARK_DCUT"] = dcut
        dflash_generate(tgt, tok, d_obj, prompt_ids=warm_ids, max_new_tokens=24,
                        max_draft_tokens=7, temperature=0.0, tree=0, lookup_drafts=False)
        dflash_generate(tgt, tok, d_obj, prompt_ids=warm_ids, max_new_tokens=24,
                        max_draft_tokens=7, temperature=1.0, tree=0, seed=42, lookup_drafts=False)
    mx.clear_cache()

    def run_t0_arm(arm: str) -> dict:
        os.environ["MLX_DSPARK_DCUT"] = "0" if arm == "A" else "1"
        os.environ["MLX_DSPARK_DCUT_TAU_T0"] = "0.25"
        d_obj = draft_bf16 if arm == "A" else draft_q8
        out = {}
        for pname, ids in pids.items():
            load1 = wait_quiet_host()
            gc.collect()
            r = dflash_generate(
                tgt, tok, d_obj, prompt_ids=ids, max_new_tokens=256,
                max_draft_tokens=7, temperature=0.0, tree=0, lookup_drafts=False,
            )
            out[pname] = {
                "tps": round(r.decode_tokens_per_sec, 2),
                "mean_accept": round(r.mean_accept_len, 3),
                "ms_rd": round((r.decode_seconds * 1000.0) / max(r.num_rounds, 1), 2),
                "load1": round(load1, 2),
                "tokens": r.num_tokens,
                "token_ids": list(r.token_ids),
            }
        return out

    # Counterbalanced A, B, B, A for T=0.0
    t0_a_runs, t0_b_runs = [], []
    print("\n=== T=0.0 COUNTERBALANCED A/B/B/A (256 tok, 4 workloads) ===", flush=True)
    for idx, arm in enumerate(("A", "B", "B", "A")):
        res = run_t0_arm(arm)
        m = round(float(np.mean([v["tps"] for v in res.values()])), 2)
        mr = round(float(np.mean([v["ms_rd"] for v in res.values()])), 2)
        print(f"  pass {idx+1} [{arm}]: MEAN={m:6.2f} tok/s ({mr:5.2f} ms/rd) | "
              + " ".join(f"{k}={v['tps']:.1f}({v['ms_rd']:.1f}ms)" for k, v in res.items()), flush=True)
        (t0_a_runs if arm == "A" else t0_b_runs).append(res)

    # Check exact token match stats on T=0 (A vs B)
    t0_match_stats = {}
    for k in pids:
        a_toks = t0_a_runs[0][k]["token_ids"]
        b_toks = t0_b_runs[0][k]["token_ids"]
        fi = next((i for i, (x, y) in enumerate(zip(a_toks, b_toks)) if x != y), None)
        t0_match_stats[k] = {"first_diff_pos": fi, "exact_prefix": len(a_toks) if fi is None else fi}

    # Counterbalanced 5-seed [42, 137, 999, 2025, 7777] A/B interleaved for T=1.0
    seeds = (42, 137, 999, 2025, 7777)
    t1_a = {k: [] for k in pids}
    t1_b = {k: [] for k in pids}
    print("\n=== T=1.0 COUNTERBALANCED 5-SEED A/B INTERLEAVED (256 tok, 4 workloads) ===", flush=True)
    for si, seed in enumerate(seeds):
        order = ("A", "B") if (si % 2 == 0) else ("B", "A")
        for arm in order:
            os.environ["MLX_DSPARK_DCUT"] = "0" if arm == "A" else "1"
            os.environ["MLX_DSPARK_DCUT_TAU_T1"] = "0.12"
            d_obj = draft_bf16 if arm == "A" else draft_q8
            for pname, ids in pids.items():
                load1 = wait_quiet_host()
                gc.collect()
                r = dflash_generate(
                    tgt, tok, d_obj, prompt_ids=ids, max_new_tokens=256,
                    max_draft_tokens=7, temperature=1.0, top_p=1.0, top_k=0,
                    tree=0, seed=seed, lookup_drafts=False,
                )
                rec = {
                    "seed": seed,
                    "tps": round(r.decode_tokens_per_sec, 2),
                    "mean_accept": round(r.mean_accept_len, 3),
                    "ms_rd": round((r.decode_seconds * 1000.0) / max(r.num_rounds, 1), 2),
                    "load1": round(load1, 2),
                }
                (t1_a if arm == "A" else t1_b)[pname].append(rec)
        ma = round(float(np.mean([t1_a[k][-1]["tps"] for k in pids])), 2)
        mb = round(float(np.mean([t1_b[k][-1]["tps"] for k in pids])), 2)
        ra = round(float(np.mean([t1_a[k][-1]["ms_rd"] for k in pids])), 2)
        rb = round(float(np.mean([t1_b[k][-1]["ms_rd"] for k in pids])), 2)
        print(f"  seed={seed:4d}: A={ma:6.2f} tok/s ({ra:5.2f}ms/rd) | B={mb:6.2f} tok/s ({rb:5.2f}ms/rd)", flush=True)

    # Aggregate final summary
    t0_per = {}
    for k in pids:
        t0_per[k] = {
            "base_tps": round(float(np.mean([r[k]["tps"] for r in t0_a_runs])), 2),
            "turbo2_tps": round(float(np.mean([r[k]["tps"] for r in t0_b_runs])), 2),
            "base_ms_rd": round(float(np.mean([r[k]["ms_rd"] for r in t0_a_runs])), 2),
            "turbo2_ms_rd": round(float(np.mean([r[k]["ms_rd"] for r in t0_b_runs])), 2),
            "base_accept": t0_a_runs[0][k]["mean_accept"],
            "turbo2_accept": t0_b_runs[0][k]["mean_accept"],
            "gain_pct": round((float(np.mean([r[k]["tps"] for r in t0_b_runs])) /
                               float(np.mean([r[k]["tps"] for r in t0_a_runs])) - 1.0) * 100.0, 2),
        }
    t0_base_mean = round(float(np.mean([v["base_tps"] for v in t0_per.values()])), 2)
    t0_t2_mean = round(float(np.mean([v["turbo2_tps"] for v in t0_per.values()])), 2)

    t1_per = {}
    for k in pids:
        bt = float(np.mean([x["tps"] for x in t1_a[k]]))
        tt = float(np.mean([x["tps"] for x in t1_b[k]]))
        t1_per[k] = {
            "base_tps": round(bt, 2),
            "turbo2_tps": round(tt, 2),
            "base_ms_rd": round(float(np.mean([x["ms_rd"] for x in t1_a[k]])), 2),
            "turbo2_ms_rd": round(float(np.mean([x["ms_rd"] for x in t1_b[k]])), 2),
            "base_accept": round(float(np.mean([x["mean_accept"] for x in t1_a[k]])), 3),
            "turbo2_accept": round(float(np.mean([x["mean_accept"] for x in t1_b[k]])), 3),
            "gain_pct": round((tt / bt - 1.0) * 100.0, 2),
        }
    t1_base_mean = round(float(np.mean([v["base_tps"] for v in t1_per.values()])), 2)
    t1_t2_mean = round(float(np.mean([v["turbo2_tps"] for v in t1_per.values()])), 2)

    report = {
        "mlx_version": metadata.version("mlx"),
        "arch": mx.device_info().get("architecture"),
        "turbo": tgt.inkling_turbo,
        "parity": {
            "row_mask4_logits_max_abs": mask_max_abs,
            "row_mask4_fused_max_abs": fused_max_abs,
            "t0_match_stats": t0_match_stats,
        },
        "t0": {
            "base_mean_tps": t0_base_mean,
            "turbo2_mean_tps": t0_t2_mean,
            "gain_pct": round((t0_t2_mean / t0_base_mean - 1.0) * 100.0, 2),
            "base_mean_ms_rd": round(float(np.mean([v["base_ms_rd"] for v in t0_per.values()])), 2),
            "turbo2_mean_ms_rd": round(float(np.mean([v["turbo2_ms_rd"] for v in t0_per.values()])), 2),
            "per_prompt": t0_per,
        },
        "t1": {
            "seeds": list(seeds),
            "base_mean_tps": t1_base_mean,
            "turbo2_mean_tps": t1_t2_mean,
            "gain_pct": round((t1_t2_mean / t1_base_mean - 1.0) * 100.0, 2),
            "base_mean_ms_rd": round(float(np.mean([v["base_ms_rd"] for v in t1_per.values()])), 2),
            "turbo2_mean_ms_rd": round(float(np.mean([v["turbo2_ms_rd"] for v in t1_per.values()])), 2),
            "per_prompt": t1_per,
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    print("\n================ FINAL M3 MAX PAIRED REPORT ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
