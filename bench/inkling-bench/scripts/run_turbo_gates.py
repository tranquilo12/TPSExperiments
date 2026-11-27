"""Run Airtight Tier 1, Tier 2, and Tier 3 Quality Verification Gates for Turbo Candidates A, B, C.

Every candidate is judged STRICTLY against the unmodified stock mlx-vlm forward on released bf16 weights:
  - Tier 1: inkling_fused.selftest + tree_selftest + 48-visit bit-exact check (M=1,4,8,TREE)
  - Tier 2: Full-vocab KL(P_stock || P_cand), rel PPL delta, and 0 large-margin mismatches across M=1,4,8
  - Tier 3a: SpecPilot §3.3 token_force across short_code, math_reasoning, chat_prose (max_new_tokens=192)
  - Tier 3b: T=1.0 Sampled Tree vs Stock Chain pooled stock-NLL non-inferiority across 4 prompts x 3 seeds
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_dspark import inkling_fused as F, inkling_kernels as K
from mlx_dspark.generate import dflash_generate, encode_messages, encode_prompt, greedy_generate
from mlx_dspark.token_force import force_stats, gate, score_forced
from mlx_dspark.tree import DraftTree, to_device
from mlx_vlm.speculative.cache_state import start_speculative_cache

from inkling_bench import turbo_kernels as TK
from inkling_bench.cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
from inkling_bench.quality import (
    _compare_logit_blocks,
    _teacher_force_logits,
    run_tier1_selftest,
)
from inkling_bench.tasks import PPL_TEXTS, THROUGHPUT_PROMPTS
from inkling_bench.tree_sampling import dflash_generate_sampled_tree


@contextlib.contextmanager
def precision_scope(lm, mode: str):
    """Apply Candidate B (`head_only`) or Candidate C (`head_qvgo`) weights and restore exact bf16 on exit."""
    if mode == "bf16":
        yield
        return

    saved_head_fn = lm._logits_from_norm
    saved_dense_head = lm.__dict__.get(K._DENSE_HEAD, None)
    saved_dflash_head = lm.__dict__.get("_mlx_dspark_dflash_head", None)
    saved_projs: list[tuple[object, str, object]] = []

    try:
        # Quantize lm_head to affine 8-bit gs64 (fp32 scales/biases), shared with drafter
        qh = nn.QuantizedLinear.from_linear(lm.lm_head, group_size=64, bits=8)
        qh.scales = qh.scales.astype(mx.float32)
        qh.biases = qh.biases.astype(mx.float32)
        mx.eval(qh.parameters())
        lm.__dict__[K._DENSE_HEAD] = qh
        lm.__dict__["_mlx_dspark_dflash_head"] = (8, qh, lm.lm_head.weight)

        def _logits_fn(self, h):
            dtype = self.model.embed_norm.weight.dtype
            rows = 1
            for d in h.shape[:-1]:
                rows *= int(d)
            if rows <= K.HEAD_WIDE_ROWS and dtype == mx.bfloat16:
                logits = K.quantized_head_rows(
                    h.astype(dtype).reshape(rows, h.shape[-1]), qh
                ).reshape(*h.shape[:-1], -1)
            else:
                logits = qh(h.astype(mx.float32)).astype(mx.float32)
            cap_v = self.config.final_logit_softcapping
            if cap_v:
                logits = mx.tanh(logits / cap_v) * cap_v
            return logits[..., : self.config.unpadded_vocab_size]

        lm._logits_from_norm = types.MethodType(_logits_fn, lm)

        if mode == "head_qvgo":
            for layer in lm.model.layers:
                attn = layer.self_attn
                for nm in ("q_proj", "v_proj", "gate_proj", "o_proj"):
                    orig = getattr(attn, nm)
                    saved_projs.append((attn, nm, orig))
                    ql = nn.QuantizedLinear.from_linear(orig, group_size=32, bits=8)
                    mx.eval(ql.parameters())
                    setattr(attn, nm, ql)

        mx.clear_cache()
        yield
    finally:
        for attn, nm, orig in saved_projs:
            setattr(attn, nm, orig)
        lm._logits_from_norm = saved_head_fn
        if saved_dense_head is None:
            lm.__dict__.pop(K._DENSE_HEAD, None)
        else:
            lm.__dict__[K._DENSE_HEAD] = saved_dense_head
        if saved_dflash_head is None:
            lm.__dict__.pop("_mlx_dspark_dflash_head", None)
        else:
            lm.__dict__["_mlx_dspark_dflash_head"] = saved_dflash_head
        mx.clear_cache()


def run_tier2_with_cached_ref(target, ref_by_sample, samples, widths=(1, 4, 8), kl_gate=5e-3, ppl_gate=0.5):
    by_width = {}
    all_passed = True
    for w in widths:
        per_sample = {}
        total_pos = 0
        w_kl = w_ref_nll = w_cand_nll = 0.0
        max_kl = max_margin = 0.0
        tot_mism = tot_large = 0
        for name, ids in samples:
            cand_logits = _teacher_force_logits(target, ids, width=w)
            st = _compare_logit_blocks(ref_by_sample[name], cand_logits, ids[1:])
            per_sample[name] = st
            n = st["positions"]
            total_pos += n
            w_kl += st["kl_mean"] * n
            w_ref_nll += st["ref_nll"] * n
            w_cand_nll += st["cand_nll"] * n
            max_kl = max(max_kl, st["kl_max"])
            max_margin = max(max_margin, st["max_disagree_margin"])
            tot_mism += st["top1_mismatches"]
            tot_large += st["large_margin_mismatches"]
            del cand_logits
            mx.clear_cache()
        kl_mean = w_kl / max(total_pos, 1)
        dnll = (w_cand_nll - w_ref_nll) / max(total_pos, 1)
        rel_ppl = (math.exp(dnll) - 1.0) * 100.0
        w_pass = (kl_mean <= kl_gate) and (abs(rel_ppl) <= ppl_gate) and (tot_large == 0)
        if not w_pass:
            all_passed = False
        by_width[f"M={w}"] = {
            "passed": w_pass,
            "positions": total_pos,
            "kl_mean": round(kl_mean, 7),
            "kl_max": round(max_kl, 6),
            "ref_ppl": round(math.exp(w_ref_nll / max(total_pos, 1)), 4),
            "cand_ppl": round(math.exp(w_cand_nll / max(total_pos, 1)), 4),
            "rel_ppl_delta_pct": round(rel_ppl, 4),
            "top1_agree_rate": round(1.0 - tot_mism / max(total_pos, 1), 5),
            "top1_mismatches": tot_mism,
            "large_margin_mismatches": tot_large,
            "max_disagree_margin": round(max_margin, 5),
        }
    return {"passed": all_passed, "by_width": by_width}


def score_sequence_nll_stock(target, prompt_ids: list[int], gen_ids: list[int]) -> float:
    """Compute exact stock bf16 mean NLL over `gen_ids` conditioned on `prompt_ids`."""
    if not gen_ids:
        return 0.0
    full = prompt_ids + gen_ids
    cache = target.make_cache()
    logits, _ = target.prefill(mx.array([full[:-1]]), cache, None, want_logits=True, head_last_row=False)
    p_len = len(prompt_ids)
    # logits[0, p_len-1 : p_len-1+len(gen_ids)] predicts gen_ids[0:]
    sub = logits[0, p_len - 1 : p_len - 1 + len(gen_ids)].astype(mx.float32)
    lse = mx.logsumexp(sub, axis=-1, keepdims=True)
    logp = sub - lse
    tgt = mx.array(gen_ids, dtype=mx.int32)[:, None]
    nll = -mx.take_along_axis(logp, tgt, axis=-1)[:, 0]
    val = float(mx.mean(nll).item())
    del cache, logits, sub, lse, logp, nll
    mx.clear_cache()
    return val


def main():
    tps_root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=tps_root / "experiments" / "06-turbo-megamoe-qvgo8" / "runs" / "turbo_quality_gates.json",
    )
    args = ap.parse_args()

    t_start = time.time()
    _, target, tok, drafter, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
    lm = target.model.language_model
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "candidates": {}}

    # ===================================================================== TIER 1
    print("=== TIER 1: Unit Selftest + 48-Visit Bit-Exact Check ===", flush=True)
    t1 = run_tier1_selftest(target)
    real_ids = tok.encode(THROUGHPUT_PROMPTS["chat_prose"])
    taps = list(drafter.config.target_layer_ids)
    p_chat = encode_messages(tok, [{"role": "user", "content": THROUGHPUT_PROMPTS["chat_prose"]}], reasoning_effort="none")
    c_base = target.make_cache()
    target.prefill(mx.array([p_chat + real_ids[:128]]), c_base, None, want_logits=False)
    mx.eval([a for e in c_base for p in e.caches for a in (p.state if isinstance(p.state, (list, tuple)) else [p.state]) if isinstance(a, mx.array)])
    F.set_packed(lm, True, min_keys=64)
    refs_48 = {}
    for m in (1, 4, 8):
        xv = mx.array([real_ids[20 : 20 + m]])
        txn = start_speculative_cache(c_base, m)
        h, _ = lm.model(xv, cache=c_base, capture_layer_ids=taps)
        lg = lm._logits_from_norm(h); mx.eval(lg); txn.abort()
        refs_48[m] = lg
    dtree = to_device(DraftTree(tokens=real_ids[20:28], parent=[-1, 0, 1, 2, 0, 4, 1, 6]), 4)
    vt_ref, _ = target.verify_tree(dtree, c_base, taps); mx.eval(vt_ref); target.reset_spec()

    bit_exact_48 = {}
    with TK.turbo_scope(target, drafter, mega_moe=True, mega_internal_router=False):
        for m in (1, 4, 8):
            xv = mx.array([real_ids[20 : 20 + m]])
            txn = start_speculative_cache(c_base, m)
            h, _ = lm.model(xv, cache=c_base, capture_layer_ids=taps)
            lg = lm._logits_from_norm(h); mx.eval(lg); txn.abort()
            bit_exact_48[f"M={m}"] = {
                "bit_eq": bool(mx.array_equal(refs_48[m], lg)),
                "max_abs": float(mx.max(mx.abs(refs_48[m] - lg))),
            }
        vt_g, _ = target.verify_tree(dtree, c_base, taps); mx.eval(vt_g); target.reset_spec()
        bit_exact_48["TREE"] = {
            "bit_eq": bool(mx.array_equal(vt_ref, vt_g)),
            "max_abs": float(mx.max(mx.abs(vt_ref - vt_g))),
        }
    del c_base, refs_48, vt_ref, vt_g
    mx.clear_cache()
    t1["turbo_48visit_bit_exact"] = bit_exact_48
    t1["passed"] = bool(t1["passed"] and all(v["bit_eq"] for v in bit_exact_48.values()))
    report["tier1"] = t1
    print(f"  Tier 1 passed={t1['passed']} | 48-visit bit_exact={bit_exact_48}", flush=True)

    # ===================================================================== TIER 2 Reference
    print("\n=== TIER 2: Computing Unmodified Stock bf16 Reference Logits ===", flush=True)
    tok_raw = getattr(tok, "tokenizer", tok)
    samples = []
    for name, text in PPL_TEXTS.items():
        ids = tok_raw.encode(text)[:160]
        if len(ids) >= 16:
            samples.append((name, ids))
    ref_by_sample = {}
    with F.stock(lm):
        for name, ids in samples:
            ref_by_sample[name] = _teacher_force_logits(target, ids, width=1)

    # ===================================================================== TIER 3 Reference
    print("\n=== TIER 3a: Computing Unmodified Stock bf16 Greedy Reference (token_force) ===", flush=True)
    tf_keys = ("short_code", "math_reasoning", "chat_prose")
    tf_prompts = {k: encode_prompt(tok, THROUGHPUT_PROMPTS[k], use_chat=True) for k in tf_keys}
    ref_gens = {}
    ref_scores = []
    with F.stock(lm):
        for k in tf_keys:
            g = greedy_generate(target, tok, prompt_ids=tf_prompts[k], max_new_tokens=192, temperature=0.0)
            ref_gens[k] = g.token_ids
            ref_scores.append(score_forced(target, tf_prompts[k], g.token_ids))
    ref_st = force_stats(ref_scores)
    print(f"  Stock bf16 ref token_force: { {k: v for k, v in ref_st.to_dict().items() if k != 'list'} }", flush=True)

    # ===================================================================== EVAL CANDIDATES A, B, C
    cand_specs = [
        ("A_bf16_turbo", "bf16", dict(mega_moe=True, mega_internal_router=False, fuse_qrsg=True)),
        ("B_head8_gs64_turbo", "head_only", dict(mega_moe=True, mega_internal_router=False, fuse_qrsg=True)),
        ("C_head_qvgo8_gs32_turbo", "head_qvgo", dict(mega_moe=True, mega_internal_router=False, fuse_qrsg=True)),
    ]
    for cname, pmode, tkw in cand_specs:
        print(f"\n=== Evaluating {cname} (precision={pmode}) ===", flush=True)
        # Step 1: Tier 2 + Candidate Tier 3 generations under precision_scope + turbo_scope
        cand_gens = {}
        cand_meta = []
        with precision_scope(lm, pmode):
            with TK.turbo_scope(target, drafter, **tkw):
                t2 = run_tier2_with_cached_ref(target, ref_by_sample, samples, widths=(1, 4, 8))
                for k in tf_keys:
                    cg = dflash_generate(
                        target, tok, drafter,
                        prompt_ids=tf_prompts[k],
                        max_new_tokens=192,
                        max_draft_tokens=7,
                        tree=0,
                        temperature=0.0,
                    )
                    cand_gens[k] = cg.token_ids
                    first_diff = next(
                        (i for i, (a, b) in enumerate(zip(ref_gens[k], cg.token_ids)) if a != b),
                        min(len(ref_gens[k]), len(cg.token_ids)),
                    )
                    cand_meta.append({
                        "prompt": k,
                        "cand_tokens": len(cg.token_ids),
                        "exact_prefix_match": first_diff,
                        "decode_tps": round(cg.decode_tokens_per_sec, 1),
                        "accept_len": round(cg.mean_accept_len, 2),
                    })
        # Step 2: Judge candidate generations STRICTLY on unmodified stock bf16!
        cand_scores = []
        with F.stock(lm):
            for k in tf_keys:
                cand_scores.append(score_forced(target, tf_prompts[k], cand_gens[k]))
        cand_st = force_stats(cand_scores)
        verdict = gate(cand_st, ref_st)
        t3 = {
            "passed": verdict.passed,
            "verdict": verdict.to_dict(),
            "reference": {k: v for k, v in ref_st.to_dict().items() if k != "list"},
            "candidate": {k: v for k, v in cand_st.to_dict().items() if k != "list"},
            "candidate_mismatches_sample": cand_st.to_dict()["list"][:10],
            "prompts": cand_meta,
        }
        report["candidates"][cname] = {"tier2": t2, "tier3_token_force": t3}
        print(f"  [{cname}] Tier 2 passed={t2['passed']} | { {w: (v['kl_mean'], v['rel_ppl_delta_pct'], v['top1_mismatches'], v['large_margin_mismatches'], v['max_disagree_margin']) for w, v in t2['by_width'].items()} }", flush=True)
        print(f"  [{cname}] Tier 3 passed={t3['passed']} | verdict={t3['verdict']} | cand={t3['candidate']}", flush=True)

    ref_by_sample.clear()
    mx.clear_cache()

    # ===================================================================== TIER 3b: T=1.0 Sampled Tree NLL Gate
    print("\n=== TIER 3b: T=1.0 Sampled Tree Non-Inferiority Check (4 prompts x 3 seeds = 12 rollouts) ===", flush=True)
    t1_prompts = {
        k: encode_messages(tok, [{"role": "user", "content": v}], reasoning_effort="none")
        for k, v in THROUGHPUT_PROMPTS.items()
    }
    seeds = (42, 137, 999)
    chain_seqs, tree_seqs = [], []
    F.set_packed(lm, True, min_keys=1024)
    for k, pids in t1_prompts.items():
        for sd in seeds:
            rc = dflash_generate(target, tok, drafter, prompt_ids=pids, max_new_tokens=128, max_draft_tokens=7, temperature=1.0, seed=sd)
            chain_seqs.append((k, sd, pids, rc.token_ids))
    with TK.turbo_scope(target, drafter, mega_moe=True, mega_internal_router=False):
        for k, pids in t1_prompts.items():
            for sd in seeds:
                rt = dflash_generate_sampled_tree(
                    target, tok, drafter, prompt_ids=pids,
                    max_new_tokens=128, max_draft_tokens=7, n_tree_nodes=7,
                    max_branch=3, branch_alpha=0.72, proposal_temp_scale=0.85,
                    temperature=1.0, seed=sd,
                )
                tree_seqs.append((k, sd, pids, rt.token_ids))

    chain_nlls, tree_nlls = [], []
    with F.stock(lm):
        for (_, _, pids, tids) in chain_seqs:
            chain_nlls.append(score_sequence_nll_stock(target, pids, tids))
        for (_, _, pids, tids) in tree_seqs:
            tree_nlls.append(score_sequence_nll_stock(target, pids, tids))
    diffs = [t - c for c, t in zip(chain_nlls, tree_nlls)]
    mean_c = statistics.mean(chain_nlls)
    mean_t = statistics.mean(tree_nlls)
    mean_d = statistics.mean(diffs)
    se_d = statistics.stdev(diffs) / math.sqrt(len(diffs))
    z_stat = abs(mean_d) / max(se_d, 1e-9)
    # Non-inferiority: no statistically significant degradation (z < 2.0 or |delta| < 0.05 nats)
    t3b = {
        "passed": bool(z_stat < 2.0 or abs(mean_d) < 0.05),
        "n_rollouts": len(diffs),
        "chain_mean_nll": round(mean_c, 4),
        "tree_mean_nll": round(mean_t, 4),
        "delta_nll": round(mean_d, 4),
        "se_delta": round(se_d, 4),
        "z_stat": round(z_stat, 3),
        "chain_nlls": [round(x, 4) for x in chain_nlls],
        "tree_nlls": [round(x, 4) for x in tree_nlls],
    }
    report["tier3b_sampled_tree_nll"] = t3b
    report["elapsed_seconds"] = round(time.time() - t_start, 1)
    print(f"  Tier 3b Sampled Tree NLL: chain={mean_c:.4f}, tree={mean_t:.4f}, delta={mean_d:+.4f} +/- {se_d:.4f} (z={z_stat:.2f}) -> passed={t3b['passed']}", flush=True)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
