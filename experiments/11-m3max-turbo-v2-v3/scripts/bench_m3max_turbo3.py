#!/Users/shriramsunder/.local/share/inkling-mlx/venv/bin/python
"""Final counterbalanced paired A/B/B/A benchmark on quiet uncontended M3 Max (mlx 0.32.5).
  Arm A (Turbo v2): FR-Spec OFF, Metal tree OFF, flat D-cut (tau_t0=0.25/g=1.0, tau_t1=0.12/g=1.0)
  Arm B (Turbo v3): Vein 1 (FR-Spec 65k + 1-launch Metal tree)
                  + Vein 2 (MegaMoE v3 rows 1..16 + non-MoE fusions)
                  + Vein 3 (Depth-dependent D-cut: T0 tau=0.35/g=0.80, T1 tau=0.08/g=1.35)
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
from mlx_dspark.tree import synthetic_tree, to_device

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_m3max_turbo2 import (
    DRAFTER_REPO,
    TARGET_REPO,
    build_throughput_prompts,
    format_prompt,
    wait_quiet_host,
)


def main():
    out_path = Path(__file__).resolve().parents[1] / "runs" / f"{time.time_ns()}-m3max_turbo3_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wait_quiet_host()

    tgt, tok = load_target(TARGET_REPO, require_tap=True, kv_bits=0, target_bits=0)
    assert tgt.tree_ready(), "tree_ready() selftest failed!"

    # 1. Verify bit-exact 48-visit verify_tree row_mask parity at W=8 and W=12
    tap = [1, 10, 20, 30]
    c_chk = tgt.make_cache()
    tgt.prefill(mx.array([list(range(100, 228))], dtype=mx.int32), c_chk, tap, want_logits=False)
    parity = {}
    for w_n, n_act in ((7, 4), (11, 6)):
        dt_chk = to_device(synthetic_tree(w_n, 7, anchor=100), conv_k=4)
        mx.eval(dt_chk.tokens, dt_chk.parent, dt_chk.depth, dt_chk.anc, dt_chk.bits, dt_chk.conv_idx)
        l_full, f_full = tgt.verify_tree(dt_chk, c_chk, tap)
        mx.eval(l_full, f_full)
        tgt._txn.abort(); tgt._txn = None
        rm = mx.array([1] * n_act + [0] * (w_n + 1 - n_act), dtype=mx.uint8)
        with T.row_mask_scope(rm):
            l_m, f_m = tgt.verify_tree(dt_chk, c_chk, tap)
            mx.eval(l_m, f_m)
        tgt._txn.abort(); tgt._txn = None
        lm = float(mx.abs(l_full[:, :n_act] - l_m[:, :n_act]).max().item())
        fm = float(mx.abs(f_full[:, :n_act].astype(mx.float32) - f_m[:, :n_act].astype(mx.float32)).max().item())
        parity[f"W{w_n+1}_act{n_act}"] = {"logits_max_abs": lm, "fused_max_abs": fm}
        print(f"[parity] W={w_n+1} act={n_act}: logits={lm} fused={fm}", flush=True)
        assert lm == 0.0 and fm == 0.0

    # 2. Load 8-bit packed + FR-Spec DFlash 2 drafter
    os.environ["MLX_DSPARK_DRAFTER_Q8"] = "1"
    os.environ["MLX_DSPARK_FRSPEC"] = "1"
    draft, _ = load_dflash(DRAFTER_REPO, quantize=False, bits=4)
    draft.bind(tgt.model)
    T.install_turbo_drafter(draft)

    apply_small_m(tgt, draft, target_repo=TARGET_REPO, drafter_repo=DRAFTER_REPO)
    apply_sdpa_split(tgt, target_repo=TARGET_REPO)
    apply_multirow_attn(tgt, draft)

    prompts = build_throughput_prompts()
    pids = {k: format_prompt(tok, v) for k, v in prompts.items()}

    def set_arm(arm: str):
        os.environ["MLX_DSPARK_DCUT"] = "1"
        os.environ["MLX_DSPARK_SMART_LOOKUP"] = "0"
        if arm == "A":  # Turbo v2
            os.environ["MLX_DSPARK_FRSPEC"] = "0"
            os.environ["MLX_DSPARK_METAL_TREE"] = "0"
            os.environ["MLX_DSPARK_DCUT_TAU_T0"] = "0.25"
            os.environ["MLX_DSPARK_DCUT_GAMMA_T0"] = "1.0"
            os.environ["MLX_DSPARK_DCUT_TAU_T1"] = "0.12"
            os.environ["MLX_DSPARK_DCUT_GAMMA_T1"] = "1.0"
        else:  # Turbo v3
            os.environ["MLX_DSPARK_FRSPEC"] = "1"
            os.environ["MLX_DSPARK_METAL_TREE"] = "1"
            os.environ["MLX_DSPARK_DCUT_TAU_T0"] = "0.20"
            os.environ["MLX_DSPARK_DCUT_GAMMA_T0"] = "1.0"
            os.environ["MLX_DSPARK_DCUT_TAU_T1"] = "0.08"
            os.environ["MLX_DSPARK_DCUT_GAMMA_T1"] = "1.35"

    # Warmup both arms
    warm_ids = format_prompt(tok, "Say hi in 10 words.")
    for arm in ("A", "B"):
        set_arm(arm)
        dflash_generate(tgt, tok, draft, prompt_ids=warm_ids, max_new_tokens=24,
                        max_draft_tokens=7, temperature=0.0, tree=0, lookup_drafts=False)
        dflash_generate(tgt, tok, draft, prompt_ids=warm_ids, max_new_tokens=24,
                        max_draft_tokens=7, temperature=1.0, tree=0, seed=42, lookup_drafts=False)
    mx.clear_cache()

    def run_t0_arm(arm: str) -> dict:
        set_arm(arm)
        out = {}
        for pname, ids in pids.items():
            load1 = wait_quiet_host()
            gc.collect()
            r = dflash_generate(
                tgt, tok, draft, prompt_ids=ids, max_new_tokens=256,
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
    print("\n=== T=0.0 COUNTERBALANCED A/B/B/A (Turbo v2 vs Turbo v3, 256 tok x 4) ===", flush=True)
    for idx, arm in enumerate(("A", "B", "B", "A")):
        res = run_t0_arm(arm)
        m = round(float(np.mean([v["tps"] for v in res.values()])), 2)
        mr = round(float(np.mean([v["ms_rd"] for v in res.values()])), 2)
        ma = round(float(np.mean([v["mean_accept"] for v in res.values()])), 3)
        print(f"  pass {idx+1} [{arm}]: MEAN={m:6.2f} tok/s ({mr:5.2f} ms/rd, acc={ma:.3f}) | "
              + " ".join(f"{k}={v['tps']:.1f}({v['ms_rd']:.1f}ms)" for k, v in res.items()), flush=True)
        (t0_a_runs if arm == "A" else t0_b_runs).append(res)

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
    print("\n=== T=1.0 COUNTERBALANCED 5-SEED A/B INTERLEAVED (Turbo v2 vs Turbo v3) ===", flush=True)
    for si, seed in enumerate(seeds):
        order = ("A", "B") if (si % 2 == 0) else ("B", "A")
        for arm in order:
            set_arm(arm)
            for pname, ids in pids.items():
                load1 = wait_quiet_host()
                gc.collect()
                r = dflash_generate(
                    tgt, tok, draft, prompt_ids=ids, max_new_tokens=256,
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
        print(f"  seed={seed:4d}: Turbo_v2={ma:6.2f} tok/s ({ra:5.2f}ms) | Turbo_v3={mb:6.2f} tok/s ({rb:5.2f}ms)", flush=True)

    # Aggregate final summary
    t0_per = {}
    for k in pids:
        va = float(np.mean([r[k]["tps"] for r in t0_a_runs]))
        vb = float(np.mean([r[k]["tps"] for r in t0_b_runs]))
        t0_per[k] = {
            "turbo2_tps": round(va, 2),
            "turbo3_tps": round(vb, 2),
            "turbo2_ms_rd": round(float(np.mean([r[k]["ms_rd"] for r in t0_a_runs])), 2),
            "turbo3_ms_rd": round(float(np.mean([r[k]["ms_rd"] for r in t0_b_runs])), 2),
            "turbo2_accept": t0_a_runs[0][k]["mean_accept"],
            "turbo3_accept": t0_b_runs[0][k]["mean_accept"],
            "gain_pct": round((vb / va - 1.0) * 100.0, 2),
        }

    t1_per = {}
    for k in pids:
        va = float(np.mean([x["tps"] for x in t1_a[k]]))
        vb = float(np.mean([x["tps"] for x in t1_b[k]]))
        t1_per[k] = {
            "turbo2_tps": round(va, 2),
            "turbo3_tps": round(vb, 2),
            "turbo2_ms_rd": round(float(np.mean([x["ms_rd"] for x in t1_a[k]])), 2),
            "turbo3_ms_rd": round(float(np.mean([x["ms_rd"] for x in t1_b[k]])), 2),
            "turbo2_accept": round(float(np.mean([x["mean_accept"] for x in t1_a[k]])), 3),
            "turbo3_accept": round(float(np.mean([x["mean_accept"] for x in t1_b[k]])), 3),
            "gain_pct": round((vb / va - 1.0) * 100.0, 2),
        }

    t0_a_mean = round(float(np.mean([v["turbo2_tps"] for v in t0_per.values()])), 2)
    t0_b_mean = round(float(np.mean([v["turbo3_tps"] for v in t0_per.values()])), 2)
    t0_a_ms = round(float(np.mean([v["turbo2_ms_rd"] for v in t0_per.values()])), 2)
    t0_b_ms = round(float(np.mean([v["turbo3_ms_rd"] for v in t0_per.values()])), 2)
    t1_a_mean = round(float(np.mean([v["turbo2_tps"] for v in t1_per.values()])), 2)
    t1_b_mean = round(float(np.mean([v["turbo3_tps"] for v in t1_per.values()])), 2)
    t1_a_ms = round(float(np.mean([v["turbo2_ms_rd"] for v in t1_per.values()])), 2)
    t1_b_ms = round(float(np.mean([v["turbo3_ms_rd"] for v in t1_per.values()])), 2)

    result = {
        "mlx_version": metadata.version("mlx"),
        "arch": mx.device_info().get("architecture"),
        "turbo": tgt.inkling_turbo,
        "parity": parity,
        "t0_summary": {
            "turbo2_tps": t0_a_mean,
            "turbo3_tps": t0_b_mean,
            "gain_pct": round((t0_b_mean / t0_a_mean - 1.0) * 100.0, 2),
            "turbo2_ms_rd": t0_a_ms,
            "turbo3_ms_rd": t0_b_ms,
            "per_workload": t0_per,
            "match_stats": t0_match_stats,
        },
        "t1_summary": {
            "seeds": list(seeds),
            "turbo2_tps": t1_a_mean,
            "turbo3_tps": t1_b_mean,
            "gain_pct": round((t1_b_mean / t1_a_mean - 1.0) * 100.0, 2),
            "turbo2_ms_rd": t1_a_ms,
            "turbo3_ms_rd": t1_b_ms,
            "per_workload": t1_per,
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_path.write_text(json.dumps(result, indent=2))
    print("\n=== FINAL SUMMARY (Turbo v2 vs Turbo v3) ===", flush=True)
    print(f"T=0.0: Turbo v2 = {t0_a_mean:6.2f} tok/s ({t0_a_ms:.2f} ms/rd) -> Turbo v3 = {t0_b_mean:6.2f} tok/s ({t0_b_ms:.2f} ms/rd) [{result['t0_summary']['gain_pct']:+.2f}%]", flush=True)
    for k, v in t0_per.items():
        print(f"   {k:15s}: {v['turbo2_tps']:6.2f} -> {v['turbo3_tps']:6.2f} tok/s ({v['gain_pct']:+5.2f}%) | acc {v['turbo2_accept']:.3f}->{v['turbo3_accept']:.3f}", flush=True)
    print(f"T=1.0: Turbo v2 = {t1_a_mean:6.2f} tok/s ({t1_a_ms:.2f} ms/rd) -> Turbo v3 = {t1_b_mean:6.2f} tok/s ({t1_b_ms:.2f} ms/rd) [{result['t1_summary']['gain_pct']:+.2f}%]", flush=True)
    for k, v in t1_per.items():
        print(f"   {k:15s}: {v['turbo2_tps']:6.2f} -> {v['turbo3_tps']:6.2f} tok/s ({v['gain_pct']:+5.2f}%) | acc {v['turbo2_accept']:.3f}->{v['turbo3_accept']:.3f}", flush=True)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
