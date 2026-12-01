#!/Users/shriramsunder/.local/share/inkling-mlx/venv/bin/python
"""Clean quiet-host M3 Max benchmark, verify-width profiler, and DFlash 2 D-cut telemetry
for Inkling-2-Mini + DFlash 2 on mlx-dspark.

Usage:
  bench_m3max_turbo2.py --mode baseline --out runs/baseline_$(date +%Y%m%d-%H%M%S).json
  bench_m3max_turbo2.py --mode bench --tag fused_moe --out ...
"""

from __future__ import annotations

import argparse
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
from mlx_dspark import inkling_kernels as K
from mlx_dspark import inkling_turbo as T
from mlx_dspark.calibrate import apply_multirow_attn, apply_sdpa_split, apply_small_m
from mlx_dspark.generate import dflash_generate
from mlx_dspark.load import load_dflash, load_target
from mlx_dspark.tree import device_tree, synthetic_tree, to_device
from mlx_dspark.tree_sampling import (
    SAMPLED_TREE_ALPHA,
    SAMPLED_TREE_MAX_BRANCH,
    SAMPLED_TREE_PROPOSAL_TEMP_SCALE,
    device_sampled_tree,
    verify_sampled_tree_sparse_gpu,
)

TARGET_REPO = "thinkingmachines/Inkling-2-Mini"
DRAFTER_REPO = "incoai/Inkling-2-Mini-DFlash2"


def build_throughput_prompts() -> dict[str, str]:
    worker_blocks = []
    for i in range(11):
        worker_blocks.append(
            f"""# services/worker_{i:02d}.py
from dataclasses import dataclass
from typing import Iterable, List, Dict

@dataclass
class BatchMetric_{i:02d}:
    worker_id: str
    request_count: int
    tokens_generated: int
    elapsed_sec: float
    errors: int
    queue_depth: int

def aggregate_worker_{i:02d}(samples: Iterable[BatchMetric_{i:02d}]) -> Dict[str, float]:
    total_req = 0
    total_tok = 0
    total_sec = 0.0
    total_err = 0
    max_q = 0
    for s in samples:
        total_req += s.request_count
        total_tok += s.tokens_generated
        total_sec += max(s.elapsed_sec, 1e-6)
        total_err += s.errors
        if s.queue_depth > max_q:
            max_q = s.queue_depth
    tps = total_tok / max(total_sec, 1e-6)
    err_rate = total_err / max(total_req, 1)
    return {{
        "worker": "worker_{i:02d}",
        "requests": float(total_req),
        "tokens": float(total_tok),
        "elapsed_sec": float(total_sec),
        "tps": float(tps),
        "error_rate": float(err_rate),
        "max_queue_depth": float(max_q),
        "healthy": 1.0 if (err_rate <= 0.02 and tps >= 80.0) else 0.0,
    }}

def format_worker_{i:02d}_summary(stats: Dict[str, float]) -> str:
    status = "OK" if stats["healthy"] > 0.5 else "DEGRADED"
    return (
        f"[worker_{i:02d}] status={{status}} tps={{stats['tps']:.2f}} "
        f"err={{stats['error_rate']:.4f}} req={{int(stats['requests'])}} q={{int(stats['max_queue_depth'])}}"
    )
"""
        )
    long_code = (
        "\n".join(worker_blocks)
        + "\nTask: Write a single consolidated Python module `services/router.py` that ingests metrics "
        "from any `worker_00`..`worker_10`, computes a weighted fleet throughput summary, detects "
        "workers whose `error_rate > 0.02` or `tps < 80.0`, and emits a sorted JSON report."
    )
    return {
        "short_code": (
            "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration "
            "(`LRUTTLCache`) supporting `get(key)`, `put(key, value, ttl_sec)`, `delete(key)`, and "
            "`purge_expired()`, using an O(1) doubly linked list + dict without `OrderedDict`. "
            "Include a short self-test block at the end."
        ),
        "long_code": long_code,
        "math_reasoning": (
            "Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. "
            "Show every algebraic step clearly, verify every solution, and state the complete set "
            "of solutions at the end."
        ),
        "chat_prose": (
            "Explain the roofline model for autoregressive LLM decoding on unified-memory Apple "
            "Silicon GPUs. Contrast memory-bandwidth-bound single-token decode with compute-bound "
            "prefill, and explain why speculative decoding can exceed the single-stream memory roofline."
        ),
    }


def wait_quiet_host(max_load: float = 12.0, timeout_s: float = 120.0) -> float:
    t0 = time.monotonic()
    while True:
        load1 = os.getloadavg()[0]
        if load1 <= max_load:
            return load1
        if time.monotonic() - t0 > timeout_s:
            print(f"[warn] host load still {load1:.2f} > {max_load:.1f} after {timeout_s:.0f}s; continuing", flush=True)
            return load1
        print(f"[wait] host loadavg_1m={load1:.2f} > {max_load:.1f}; sleeping 5s...", flush=True)
        time.sleep(5.0)


def format_prompt(tok, prompt: str) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return list(tok.encode(text))


def load_engine():
    t0 = time.perf_counter()
    tgt, tok = load_target(TARGET_REPO, require_tap=True, kv_bits=0, target_bits=0)
    draft, _ = load_dflash(DRAFTER_REPO, quantize=False, bits=4)
    draft.bind(tgt.model)
    if T.turbo_enabled() and T.install_turbo_drafter(draft):
        if getattr(tgt, "inkling_turbo", None) is not None:
            tgt.inkling_turbo["drafter_turbo"] = True
    apply_small_m(tgt, draft, target_repo=TARGET_REPO, drafter_repo=DRAFTER_REPO)
    apply_sdpa_split(tgt, target_repo=TARGET_REPO)
    apply_multirow_attn(tgt, draft)
    dt = time.perf_counter() - t0
    print(
        f"[load] loaded in {dt:.1f}s | mlx={metadata.version('mlx')} | "
        f"arch={mx.device_info().get('architecture')} | turbo={tgt.inkling_turbo} | "
        f"sdpa_split={G.SDPA_SPLIT_CFG is not None} | multirow={G.MULTIROW_CFG is not None}",
        flush=True,
    )
    return tgt, tok, draft


def measure_verify_ladder(tgt, draft, tok, ctx_len: int = 128) -> dict:
    """Measure verify(M) and verify_tree(M) for M=1..8 plus drafter & MegaMoE breakdown."""
    tap = draft.config.target_layer_ids
    ids = mx.array([list(range(100, 100 + ctx_len))], dtype=mx.int32)
    cache = tgt.make_cache()
    _, fused = tgt.prefill(ids, cache, tap, want_logits=True)
    mx.eval(fused)
    dcache = draft.make_cache()
    # warm drafter ctx
    block = mx.array([[100] + [draft.config.mask_token_id] * 7], dtype=mx.int32)
    cand_a, sc_a, _ = draft.select_lattice(block, fused, dcache, cap=7, anchor_id=100)
    mx.eval(cand_a, sc_a)

    ladder = {"ctx_len": ctx_len, "chain_ms": {}, "tree_ms": {}, "drafter_ms": {}, "components_m8_ms": {}}

    # 1. Drafter timing (with 4 new ctx rows, typical round)
    ctx_4 = mx.zeros((1, 4, fused.shape[-1]), dtype=fused.dtype)
    mx.eval(ctx_4)
    for w_cap in (3, 5, 7):
        blk = mx.array([[100] + [draft.config.mask_token_id] * (draft.draft_width(w_cap) - 1)], dtype=mx.int32)
        ts = []
        for it in range(12):
            dc_tmp = draft.make_cache()
            # seed 64 ctx rows
            draft.append_ctx(draft.project_ctx(fused[:, -64:, :]), dc_tmp)
            mx.eval([c.keys for c in dc_tmp if c.keys is not None])
            t0 = time.perf_counter()
            c_a, s_a, _ = draft.select_lattice(blk, ctx_4, dc_tmp, cap=w_cap, anchor_id=100)
            dt_obj = device_tree(c_a, s_a, w_cap, 100, 4)
            mx.eval(dt_obj.tokens, dt_obj.parent)
            if it >= 3:
                ts.append((time.perf_counter() - t0) * 1000)
        ts.sort()
        ladder["drafter_ms"][str(w_cap)] = round(ts[len(ts) // 2], 3)

    # 2. Target verify ladder M=1..8 (chain and tree; run M=2..8 first with txn.abort, M=1 last)
    for M in (2, 3, 4, 5, 6, 7, 8, 1):
        # Chain verify
        v_ids = mx.array([[100 + i for i in range(M)]], dtype=mx.int32)
        ts_c = []
        for it in range(10):
            t0 = time.perf_counter()
            v_log, v_f = tgt.verify(v_ids, cache, tap)
            mx.eval(v_log, v_f)
            dt_ms = (time.perf_counter() - t0) * 1000
            if M >= 2 and getattr(tgt, "_txn", None) is not None:
                tgt._txn.abort()
                tgt._txn = None
            if it >= 3:
                ts_c.append(dt_ms)
        ts_c.sort()
        ladder["chain_ms"][str(M)] = round(ts_c[len(ts_c) // 2], 3)

        # Tree verify (M >= 2)
        if M >= 2:
            st = synthetic_tree(M - 1, slots=min(7, M - 1), anchor=100)
            dt_obj = to_device(st, conv_k=4)
            mx.eval(dt_obj.tokens, dt_obj.parent, dt_obj.depth, dt_obj.anc, dt_obj.bits, dt_obj.conv_idx)
            ts_t = []
            for it in range(10):
                t0 = time.perf_counter()
                v_log, v_f = tgt.verify_tree(dt_obj, cache, tap)
                mx.eval(v_log, v_f)
                dt_ms = (time.perf_counter() - t0) * 1000
                if getattr(tgt, "_txn", None) is not None:
                    tgt._txn.abort()
                    tgt._txn = None
                if it >= 3:
                    ts_t.append(dt_ms)
            ts_t.sort()
            ladder["tree_ms"][str(M)] = round(ts_t[len(ts_t) // 2], 3)

    # 3. Isolated component breakdown at M=8 across all 48 layer visits
    lm = tgt.model.language_model
    layers = lm.model.layers
    # Check loop structure (12 unique layers visited in 48 visits? Let's inspect actual visits)
    visit_seq = []
    # Replicate inkling2 visit count: check lm.model.config
    cfg = lm.config
    # Measure 12 layers x 4 (=48 visits) for MegaMoE, Router, Head using REAL correlated hidden rows
    mega_layers = T._build_mega_moe_layers(layers, slots_cap=32)
    # Grab 8 real correlated token hidden states from fused[0, -8:, :2304]
    x_m8 = fused[0, -8:, :2304].astype(mx.bfloat16)
    res_m8 = mx.zeros((1, 8, 2304), dtype=mx.float32)
    st_m8 = mx.zeros((1, 3, 2304), dtype=mx.float32)
    mx.eval(x_m8, res_m8, st_m8)

    if mega_layers is not None:
        # Realistic visit count = 48 (4x over 12 layers, or exact len)
        n_layers = len(layers)
        reps = max(1, 48 // n_layers)
        gates = [K._gate_f32(l.mlp) for l in layers]
        # A. External router + MegaMoE x48
        def _run_moe(use_internal: bool, M_rows: int):
            xr = x_m8[:M_rows]
            rr = res_m8[:, :M_rows, :]
            ts = []
            for it in range(10):
                t0 = time.perf_counter()
                cur = xr
                for _ in range(reps):
                    for li, ml in enumerate(mega_layers):
                        if use_internal:
                            out, _ = ml.forward(cur, st_m8, rr, logits=None, cidx=None, concurrent_ug=False)
                        else:
                            lg = (gates[li] @ cur.astype(mx.float32).reshape(M_rows, 2304, 1)).reshape(M_rows, 128)
                            out, _ = ml.forward(cur, st_m8, rr, logits=lg, cidx=None, concurrent_ug=False)
                        cur = out.reshape(M_rows, 2304)
                mx.eval(cur)
                if it >= 3:
                    ts.append((time.perf_counter() - t0) * 1000)
            ts.sort()
            return round(ts[len(ts) // 2], 3)

        for mr in (1, 2, 3, 4, 5, 6, 7, 8):
            ladder["components_m8_ms"][f"moe48_extrouter_M{mr}"] = _run_moe(False, mr)
        ladder["components_m8_ms"]["moe48_introuter_M8"] = _run_moe(True, 8)

        # B. Isolated external fp32 router x48 at M=8
        ts_r = []
        for it in range(10):
            t0 = time.perf_counter()
            acc = None
            for _ in range(reps):
                for li in range(n_layers):
                    lg = (gates[li] @ x_m8.astype(mx.float32).reshape(8, 2304, 1)).reshape(8, 128)
                    acc = lg if acc is None else (acc + lg)
            mx.eval(acc)
            if it >= 3:
                ts_r.append((time.perf_counter() - t0) * 1000)
        ts_r.sort()
        ladder["components_m8_ms"]["router48_ext_f32_M8"] = round(ts_r[len(ts_r) // 2], 3)

    # C. lm_head at M=1,4,8
    h_head = mx.random.normal((1, 8, 2304)).astype(mx.bfloat16) * 0.1
    mx.eval(h_head)
    for mr in (1, 4, 6, 8):
        ts_h = []
        for it in range(12):
            t0 = time.perf_counter()
            lg = lm._logits_from_norm(h_head[:, :mr, :])
            mx.eval(lg)
            if it >= 3:
                ts_h.append((time.perf_counter() - t0) * 1000)
        ts_h.sort()
        ladder["components_m8_ms"][f"lm_head_M{mr}"] = round(ts_h[len(ts_h) // 2], 3)

    return ladder


def _get_eos_ids(tok) -> list[int]:
    raw = getattr(tok, "eos_token_ids", None)
    if raw is None:
        raw = getattr(tok, "eos_token_id", None)
    if raw is None:
        return []
    if isinstance(raw, int):
        return [raw]
    return [int(x) for x in raw]


def run_benchmark(tgt, tok, draft, prompts: dict[str, str], *, max_new_tokens: int = 256,
                  t0_passes: int = 2, t1_seeds: tuple[int, ...] = (42, 137, 999)) -> dict:
    res = {"t0": {}, "t1": {}, "golden_t0_tokens": {}}

    # Warmup once
    warm_ids = format_prompt(tok, "Say hi in 10 words.")
    dflash_generate(tgt, tok, draft, prompt_ids=warm_ids, max_new_tokens=32,
                    max_draft_tokens=7, temperature=0.0, tree=0, lookup_drafts=False)
    mx.clear_cache()

    # T = 0.0 (tree=0, equal-width best-first tree — exact live server mode!)
    t0_means = []
    for pname, ptext in prompts.items():
        ids = format_prompt(tok, ptext)
        runs = []
        toks_ref = None
        for p in range(t0_passes):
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
            ms_round = (r.decode_seconds * 1000.0) / max(r.num_rounds, 1)
            runs.append({
                "pass": p,
                "tps": round(r.decode_tokens_per_sec, 2),
                "e2e_tps": round(r.tokens_per_sec, 2),
                "tokens": r.num_tokens,
                "rounds": r.num_rounds,
                "mean_accept": round(r.mean_accept_len, 3),
                "ms_per_round": round(ms_round, 2),
                "prefill_ms": round(r.prefill_seconds * 1000.0, 1),
                "load1": round(load1, 2),
            })
            if toks_ref is None:
                toks_ref = list(r.token_ids)
            else:
                assert list(r.token_ids) == toks_ref, f"T=0 non-determinism on {pname}!"
        best_tps = max(x["tps"] for x in runs)
        med_tps = float(np.median([x["tps"] for x in runs]))
        t0_means.append(med_tps)
        res["t0"][pname] = {
            "prompt_tokens": len(ids),
            "median_tps": round(med_tps, 2),
            "best_tps": round(best_tps, 2),
            "mean_accept": runs[0]["mean_accept"],
            "ms_per_round": round(float(np.median([x["ms_per_round"] for x in runs])), 2),
            "runs": runs,
        }
        res["golden_t0_tokens"][pname] = toks_ref
        print(
            f"[T=0] {pname:15s}: {med_tps:6.2f} tok/s (best {best_tps:6.2f}) | "
            f"accept={runs[0]['mean_accept']:.2f} | {res['t0'][pname]['ms_per_round']:.1f} ms/rd | "
            f"load={runs[-1]['load1']:.1f}",
            flush=True,
        )
    res["t0_mean_tps"] = round(float(np.mean(t0_means)), 2)
    print(f"[T=0] MEAN: {res['t0_mean_tps']:.2f} tok/s", flush=True)

    # T = 1.0 (ONE-SYNC Sampled Tree, 3 seeds)
    t1_means = []
    for pname, ptext in prompts.items():
        ids = format_prompt(tok, ptext)
        runs = []
        for seed in t1_seeds:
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
            ms_round = (r.decode_seconds * 1000.0) / max(r.num_rounds, 1)
            runs.append({
                "seed": seed,
                "tps": round(r.decode_tokens_per_sec, 2),
                "e2e_tps": round(r.tokens_per_sec, 2),
                "tokens": r.num_tokens,
                "rounds": r.num_rounds,
                "mean_accept": round(r.mean_accept_len, 3),
                "ms_per_round": round(ms_round, 2),
                "load1": round(load1, 2),
            })
        mean_tps = float(np.mean([x["tps"] for x in runs]))
        t1_means.append(mean_tps)
        res["t1"][pname] = {
            "prompt_tokens": len(ids),
            "mean_tps": round(mean_tps, 2),
            "mean_accept": round(float(np.mean([x["mean_accept"] for x in runs])), 3),
            "ms_per_round": round(float(np.mean([x["ms_per_round"] for x in runs])), 2),
            "runs": runs,
        }
        print(
            f"[T=1] {pname:15s}: {mean_tps:6.2f} tok/s | "
            f"accept={res['t1'][pname]['mean_accept']:.2f} | "
            f"{res['t1'][pname]['ms_per_round']:.1f} ms/rd | load={runs[-1]['load1']:.1f}",
            flush=True,
        )
    res["t1_mean_tps"] = round(float(np.mean(t1_means)), 2)
    print(f"[T=1] MEAN: {res['t1_mean_tps']:.2f} tok/s", flush=True)
    return res


def _compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # tie-handling via average rank
    s_sorted = scores[order]
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n1 = float(len(pos))
    n0 = float(len(neg))
    u = ranks[labels == 1].sum() - n1 * (n1 + 1.0) / 2.0
    return float(u / (n1 * n0))


def collect_dcut_telemetry(tgt, tok, draft, prompts: dict[str, str], ladder: dict,
                           max_new_tokens: int = 160) -> dict:
    """Log per-round tree node reach probabilities vs actual target acceptance at T=0 and T=1,
    compute exact ROC-AUC, and simulate lossless D-cut (both zero-sync GPU MoE mask and host-synced
    width truncation) using the real measured M3 Max latency ladder!"""
    eos_ids = set(_get_eos_ids(tok))
    tap = draft.config.target_layer_ids
    mask_id = draft.config.mask_token_id
    conv_k = 4
    cap = 7

    def _run_trace(temperature: float) -> list[dict]:
        records = []
        for pname, ptext in prompts.items():
            ids = format_prompt(tok, ptext)
            mx.random.seed(42)
            sampled_rng = np.random.default_rng(42)
            cache = tgt.make_cache()
            dcache = draft.make_cache()
            # Chunked prefill like dflash_generate
            fused_parts = []
            logits = None
            chunk_sz = 512
            for off in range(0, len(ids), chunk_sz):
                sl = ids[off : off + chunk_sz]
                is_last = (off + chunk_sz) >= len(ids)
                lg_c, f_c = tgt.prefill(
                    mx.array([sl], dtype=mx.int32), cache, tap, want_logits=is_last
                )
                fused_parts.append(f_c)
                if is_last:
                    logits = lg_c
            fused = fused_parts[0] if len(fused_parts) == 1 else mx.concatenate(fused_parts, axis=1)
            if temperature == 0.0:
                first_tok = int(mx.argmax(logits[0, -1]).item())
            else:
                p0 = mx.softmax(logits[0, -1].astype(mx.float32) / temperature, axis=-1)
                p0_np = np.asarray(p0)
                first_tok = int(sampled_rng.choice(len(p0_np), p=p0_np / p0_np.sum()))
            out_ids = [first_tok]
            pending = first_tok
            pending_ctx = fused
            while len(out_ids) < max_new_tokens and pending not in eos_ids:
                blk = mx.array([[pending] + [mask_id] * 7], dtype=mx.int32)
                cand_a, sc_a, _ = draft.select_lattice(blk, pending_ctx, dcache, cap=cap, anchor_id=pending)
                if temperature == 0.0:
                    dtree = device_tree(cand_a, sc_a, cap, pending, conv_k)
                    v_logits, v_fused = tgt.verify_tree(dtree, cache, tap)
                    tt_arr = mx.argmax(v_logits[0], axis=-1)
                    mx.eval(tt_arr, dtree.tokens, dtree.parent, cand_a, sc_a)
                    htree = dtree.to_host()
                    tree_path, bonus = htree.walk(tt_arr.tolist())
                    # Compute exact path cumulative softmax probability for each node in tree
                    sc_np = np.asarray(sc_a.astype(mx.float32))
                    cand_np = np.asarray(cand_a)
                    # log-softmax over K
                    def _sm(v):
                        m = v.max(axis=-1, keepdims=True)
                        e = np.exp(v - m)
                        return e / e.sum(axis=-1, keepdims=True)
                    p0_s = _sm(sc_np[0, 0])
                    p_tr = _sm(sc_np)
                    W = len(htree.tokens)
                    node_prob = [1.0] * W
                    node_cidx = [-1] * W
                    depth = htree.depth
                    for r in range(1, W):
                        d = depth[r]
                        pr = htree.parent[r]
                        # find candidate index matching token
                        matches = np.where(cand_np[d - 1] == htree.tokens[r])[0]
                        ci = int(matches[0]) if len(matches) else 0
                        node_cidx[r] = ci
                        edge_p = float(p0_s[ci]) if d == 1 else float(p_tr[d - 1, node_cidx[pr], ci])
                        node_prob[r] = node_prob[pr] * edge_p
                    parent_list = list(htree.parent)
                    tokens_list = list(htree.tokens)
                else:
                    dtree, child_q, child_cidx, parent_cand = device_sampled_tree(
                        cand_a, sc_a, cap, pending, temperature, conv_k=conv_k
                    )
                    v_logits, v_fused = tgt.verify_tree(dtree, cache, tap)
                    p_gpu = mx.softmax(v_logits[0].astype(mx.float32) / temperature, axis=-1)
                    p_at_cand = mx.take_along_axis(p_gpu, parent_cand, axis=-1)
                    mx.eval(p_at_cand, dtree.tokens, dtree.parent, child_q, child_cidx, parent_cand)
                    tokens_list = dtree.tokens.tolist()
                    parent_list = dtree.parent.tolist()
                    cq_np = np.asarray(child_q)
                    ci_np = np.asarray(child_cidx)
                    tree_path, bonus = verify_sampled_tree_sparse_gpu(
                        p_gpu, np.asarray(p_at_cand), tokens_list, parent_list,
                        cq_np, ci_np, np.asarray(parent_cand), sampled_rng
                    )
                    # Cumulative survival probability along tree edges using realized q_j[c_j]
                    W = len(tokens_list)
                    node_prob = [1.0] * W
                    for r in range(1, W):
                        pr = parent_list[r]
                        node_prob[r] = node_prob[pr] * float(cq_np[r, int(ci_np[r])])

                tgt.commit_tree(cache, tree_path)
                pending_ctx = v_fused[:, mx.array(tree_path), :]
                committed = [tokens_list[r] for r in tree_path[1:]] + [bonus]
                records.append({
                    "prompt": pname,
                    "parent": parent_list,
                    "node_prob": node_prob,
                    "accepted_path": list(tree_path),
                })
                for tk in committed:
                    out_ids.append(tk)
                    if tk in eos_ids or len(out_ids) >= max_new_tokens:
                        break
                pending = out_ids[-1]
        return records

    out = {}
    # Extract M3 Max latency curves from ladder
    base_draft_ms = float(ladder["drafter_ms"]["7"])
    tree_ms = {int(k): float(v) for k, v in ladder["tree_ms"].items()}
    tree_ms[1] = float(ladder["chain_ms"]["1"])
    moe_ms = {int(k.split("_M")[1]): float(v) for k, v in ladder["components_m8_ms"].items() if k.startswith("moe48_extrouter_M")}
    moe_m8 = moe_ms.get(8, 22.0)

    for label, temp in (("t0", 0.0), ("t1", 1.0)):
        recs = _run_trace(temp)
        all_p, all_y = [], []
        for r in recs:
            acc_set = set(r["accepted_path"])
            for node in range(1, len(r["node_prob"])):
                all_p.append(r["node_prob"][node])
                all_y.append(1 if node in acc_set else 0)
        auc = _compute_auc(np.array(all_p), np.array(all_y))

        # Sweep tau for both Option A (Zero-Sync GPU MoE mask) and Option B (Host-Synced truncate)
        sweep = []
        for tau in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
            tot_comm_a = 0
            tot_ms_a = 0.0
            tot_active_a = 0
            tot_comm_b = 0
            tot_ms_b = 0.0
            for r in recs:
                W = len(r["node_prob"])
                par = r["parent"]
                # Prefix-closed active mask: keep node 0 and node 1 always; node r active iff parent active and prob >= tau
                active = [True] * W
                for i in range(2, W):
                    active[i] = active[par[i]] and (r["node_prob"][i] >= tau)
                n_act = sum(active)
                tot_active_a += n_act
                # Lossless committed tokens: walk accepted_path while node is active!
                kept_path = [0]
                for node in r["accepted_path"][1:]:
                    if active[node]:
                        kept_path.append(node)
                    else:
                        break
                comm = len(kept_path)  # accepted draft tokens + 1 bonus token from last kept node
                tot_comm_a += comm
                # Option A latency: base_draft_ms + tree_ms[8] - (moe_m8 - moe_ms[n_act]) (0 extra sync!)
                saved_moe = max(0.0, moe_m8 - moe_ms.get(n_act, moe_m8))
                tot_ms_a += base_draft_ms + tree_ms[8] - saved_moe

                # Option B latency: truncate tree to n_act rows + 0.5 ms extra sync cost
                tot_comm_b += comm
                sync_cost = 0.0 if tau == 0.0 else 0.5
                tot_ms_b += base_draft_ms + sync_cost + tree_ms[n_act]

            tps_a = tot_comm_a / (tot_ms_a / 1000.0)
            tps_b = tot_comm_b / (tot_ms_b / 1000.0)
            sweep.append({
                "tau": tau,
                "mean_active_rows": round(tot_active_a / max(len(recs), 1), 2),
                "mean_committed": round(tot_comm_a / max(len(recs), 1), 3),
                "sim_tps_gpu_mask": round(tps_a, 2),
                "sim_tps_host_trunc": round(tps_b, 2),
            })

        base_tps = sweep[0]["sim_tps_gpu_mask"]
        for row in sweep:
            row["gain_gpu_mask_pct"] = round((row["sim_tps_gpu_mask"] / base_tps - 1.0) * 100.0, 2)
            row["gain_host_trunc_pct"] = round((row["sim_tps_host_trunc"] / base_tps - 1.0) * 100.0, 2)
        out[label] = {
            "rounds": len(recs),
            "node_accept_auc": round(auc, 4),
            "sweep": sweep,
        }
        print(f"[D-cut {label}] rounds={len(recs)} AUC={auc:.4f}", flush=True)
        for row in sweep:
            print(
                f"  tau={row['tau']:5.3f} | rows={row['mean_active_rows']:4.2f} | "
                f"comm={row['mean_committed']:4.2f} | "
                f"GPU-mask={row['sim_tps_gpu_mask']:6.2f} ({row['gain_gpu_mask_pct']:+5.2f}%) | "
                f"Host-trunc={row['sim_tps_host_trunc']:6.2f} ({row['gain_host_trunc_pct']:+5.2f}%)",
                flush=True,
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "bench", "ladder", "dcut"], default="baseline")
    ap.add_argument("--tag", default="baseline_0325")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--t0-passes", type=int, default=2)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompts = build_throughput_prompts()
    wait_quiet_host()
    tgt, tok, draft = load_engine()

    result = {
        "tag": args.tag,
        "mlx_version": metadata.version("mlx"),
        "arch": mx.device_info().get("architecture"),
        "turbo": tgt.inkling_turbo,
        "sdpa_split": G.SDPA_SPLIT_CFG is not None,
        "multirow_attn": G.MULTIROW_CFG is not None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if args.mode in ("baseline", "ladder", "dcut"):
        result["ladder_ctx128"] = measure_verify_ladder(tgt, draft, tok, ctx_len=128)
        print("[ladder ctx128]", json.dumps(result["ladder_ctx128"], indent=2), flush=True)

    if args.mode in ("baseline", "bench"):
        result["bench"] = run_benchmark(
            tgt, tok, draft, prompts, max_new_tokens=args.max_tokens, t0_passes=args.t0_passes
        )

    if args.mode in ("baseline", "dcut"):
        result["dcut_telemetry"] = collect_dcut_telemetry(
            tgt, tok, draft, prompts, result["ladder_ctx128"], max_new_tokens=160
        )

    out_path.write_text(json.dumps(result, indent=2))
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
