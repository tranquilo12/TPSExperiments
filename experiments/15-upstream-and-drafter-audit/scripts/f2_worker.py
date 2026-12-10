"""Gate F2: real DFlash 2 drafter top-16 candidate agreement, full head vs shortlist heads (GPU).

Usage: venv python -B f2_worker.py <run> <tree> <target_key> <mode>
  mode s1   : Exp 14 sealed teacher-cache rollouts of <target_key> (stored target taps)
  mode gens : S2 code+math and S3 multilingual sequences (base target; taps from a tapped prefill)

Runs with MLX_DSPARK_FRSPEC=0, so drafter._lattice is the stock full-head path. Along ONE
greedy-chain replay per span (anchor advances by the chain's accepted length + 1 against the
recorded tokens), every head is scored on the same drafter hidden rows:
  full      : candidate ids from the original _lattice (lm_head over 200,058 rows, topk_ids)
  <list>    : the runtime FR-Spec path on the same hidden: quantized_head_rows(sub head)
              + prompt extras via quantized_matmul (sorted, first 2048), topk_ids, id map;
              a prompt with >5% non-ASCII ids takes the full head (fallback).
Bit-exactness of sub-head and extra logits vs the full-head logits is checked every 16th anchor.
"""

# ruff: noqa: E402
from collections import defaultdict
import json
import os
from pathlib import Path
import struct
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN, TREE, KEY, MODE = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
assert os.environ.get("MLX_DSPARK_FRSPEC") == "0"

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from engine_stack import load_stack

V = 200058
K16 = 16
CAP = 7


def lists():
    d = RUN / "shortlists"
    chosen = C.read(RUN / "f1_dev_selection.json")["chosen"]
    order = np.load(d / f"empirical_{chosen}_rank.npy")
    out = {f"stock_frspec_{v}": np.load(d / f"stock_frspec_{v}.npy") for v in (32768, 49152, 65536)}
    for s in (24576, 32768, 49152):
        out[f"empirical_{s}"] = np.sort(order[:s]).astype(np.int32)
    return out, np.load(d / "is_ascii.npy"), chosen


def load_s1():
    man = C.read(C.E14_RUN2 / "corpus_manifest.json")
    rows = {r["id"]: r for r in man["rows"]}
    for rid, rec in man["cache"].items():
        row = rows[rid]
        if row["target"] != KEY:
            continue
        yield dict(id=rid, set="S1", kind=row["category"], file=C.E14_RUN2 / rec["file"],
                   spans=[tuple(s) for s in rec["spans"]])


def load_gens():
    import gzip

    t4 = C.E11 / "runs/20261130T1745Z-v3-quality/tier4-generations.jsonl.gz"
    for line in gzip.open(t4):
        r = json.loads(line)
        kind = r["id"].split("_")[0]
        if kind in ("code", "math", "struct"):
            t = r["prompt_ids"] + r["ids"]
            yield dict(id="e11-" + r["id"], set="S2", kind=kind, tokens=t, spans=[(len(r["prompt_ids"]), len(t))])
    rp = json.load(gzip.open(C.E11 / "runs/20261130T1740Z-code-replay.json.gz"))
    for r in rp["rows"]:
        if r["arm"] == "v3":
            t = r["prompt_ids"] + r["ids"]
            yield dict(id="e11-replay-" + r["workload"], set="S2", kind="code", tokens=t,
                       spans=[(len(r["prompt_ids"]), len(t))])
    for r in C.read(RUN / "gen_outputs.json")["rows"]:
        if r["split"] in ("heldout_codemath", "heldout_multi"):
            t = r["prompt_ids"] + r["ids"]
            if r["split"] == "heldout_codemath":
                kind = "math" if ("MATH" in r["source"] or "gsm8k" in r["source"]) else "code"
                st = "S2"
            else:
                kind = "native" if "MMMLU" in r["source"] else "ascii_prompt"
                st = "S3"
            yield dict(id=r["id"], set=st, kind=kind, tokens=t, spans=[(len(r["prompt_ids"]), len(t))])


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    os.environ["EXP15F_ENV_OVERRIDE"] = "MLX_DSPARK_FRSPEC"
    target, tok, draft, engine_file = load_stack(RUN, KEY, TREE)
    from mlx_dspark import inkling_kernels as K
    from mlx_dspark.dflash_model import skip_ctx, topk_ids, walk_greedy
    from mlx_dspark.generate import _make_target_cache, _prefill_tapped

    assert draft.__dict__.get("_turbo_frspec") is None, "FR-Spec must be off for the reference path"
    qh = draft.lm_head._qh
    assert qh is not None and int(draft.vocab_out) == V
    cfg = draft.config
    tap = list(cfg.target_layer_ids)
    mask_id = int(cfg.mask_token_id)
    lt = tuple(getattr(cfg, "layer_types", ()) or ())
    keep_ctx = (int(cfg.sliding_window) - 1 if lt and cfg.sliding_window
                and all(t == "sliding_attention" for t in lt) else None)
    L, is_ascii, chosen = lists()
    heads = {}
    for name, ids in L.items():
        sids = mx.array(ids, dtype=mx.int32)
        sub = nn.QuantizedLinear(int(qh.scales.shape[1] * qh.group_size), int(len(ids)), bias=False,
                                 group_size=int(qh.group_size), bits=int(qh.bits))
        sub.weight = mx.contiguous(qh.weight[sids])
        sub.scales = mx.contiguous(qh.scales[sids])
        sub.biases = mx.contiguous(qh.biases[sids])
        mx.eval(sids, sub.weight, sub.scales, sub.biases)
        member = np.zeros(V, dtype=bool)
        member[ids] = True
        heads[name] = dict(sids=sids, sub=sub, member=member)

    agg = defaultdict(lambda: defaultdict(lambda: dict(rows=0, exact=0, contained=0, miss=0, other=0,
                                                       fallback_rows=0)))
    bitx = defaultdict(lambda: dict(checks=0, sub_equal=0, sub_maxabs=0.0, extra_checks=0, extra_equal=0,
                                    extra_maxabs=0.0))
    meta = dict(anchors=0, rows=0, accepted=0, spans=0, sequences=0)
    validation = {}
    if MODE == "gens":
        # Replay check: the first _lattice call of a real dflash_generate (FRSPEC=0) on one held-out
        # greedy prompt must give the replay's first-anchor candidate sets.
        from mlx_dspark.generate import dflash_generate

        vrow = next(r for r in C.read(RUN / "gen_outputs.json")["rows"]
                    if r["split"] == "heldout_codemath" and r["temperature"] == 0.0)
        captured = []
        orig = draft._lattice

        def hook(block, target_hidden, cache, cap, anchor_id):
            res = orig(block, target_hidden, cache, cap, anchor_id)
            if not captured:
                mx.eval(res[0])
                captured.append(np.asarray(res[0]))
            return res

        object.__setattr__(draft, "_lattice", hook)
        try:
            vres = dflash_generate(target, tok, draft, prompt_ids=vrow["prompt_ids"], max_new_tokens=16,
                                   temperature=0.0, tree=0, max_draft_tokens=CAP, top_p=1.0, top_k=0,
                                   lookup_drafts=False)
        finally:
            object.__delattr__(draft, "_lattice")
        validation = dict(id=vrow["id"], real_first_ids=list(vres.token_ids)[:16],
                          recorded_first_ids=vrow["ids"][:16], real_cand=captured[0].tolist())
    t_start = time.time()
    source = load_s1() if MODE == "s1" else load_gens()
    for seq in source:
        if MODE == "s1":
            w = mx.load(str(seq["file"]))
            tokens = np.asarray(w["tokens"]).astype(np.int64)
            fused = w["fused_hidden"]                                  # [n, 9216] bf16, row i = position i
        else:
            tokens = np.asarray(seq["tokens"], dtype=np.int64)
            cache = _make_target_cache(target)
            target.reset_spec()
            _, fused = _prefill_tapped(target, tokens[:-1].tolist(), cache, tap)
            fused = fused[0]
            mx.eval(fused)
            del cache
        assert fused.shape[0] == tokens.size - 1, (seq["id"], fused.shape, tokens.size)
        dcache = draft.make_cache()
        ctx_from = 0
        first = True
        meta["sequences"] += 1
        for a, b in seq["spans"]:
            meta["spans"] += 1
            prompt = tokens[:a]
            prompt = prompt[(prompt >= 0) & (prompt < V)]
            fallback = int((~is_ascii[prompt]).sum()) * 20 > len(prompt)
            pset = np.unique(prompt)
            extras = {}
            for name, h in heads.items():
                ex = pset[~h["member"][pset]][:2048]
                if fallback or ex.size == 0:
                    extras[name] = None
                    continue
                ex_mx = mx.array(ex.astype(np.int32))
                ew, es, eb = (mx.contiguous(qh.weight[ex_mx]), mx.contiguous(qh.scales[ex_mx]),
                              mx.contiguous(qh.biases[ex_mx]))
                mx.eval(ex_mx, ew, es, eb)
                extras[name] = (ex_mx, ew, es, eb, ex)
            pos = a
            while pos < b - 1:                                         # anchor = generated token at pos
                ctx = fused[ctx_from:pos]
                if first and keep_ctx is not None and ctx.shape[0] > keep_ctx:
                    drop = ctx.shape[0] - keep_ctx
                    for c in dcache:
                        skip_ctx(c, drop)
                    ctx = ctx[drop:]
                first = False
                anchor = int(tokens[pos])
                block = mx.array([[anchor] + [mask_id] * CAP], dtype=mx.int32)
                cand, scores, hidden = draft._lattice(block, ctx[None], dcache, CAP, anchor)
                chain = walk_greedy(scores, cand)
                h_bf = hidden.astype(mx.bfloat16)
                outs = {}
                subs = {}
                for name, h in heads.items():
                    ls = K.quantized_head_rows(h_bf, h["sub"])
                    subs[name] = ls
                    e = extras[name]
                    if e is not None:
                        le = mx.quantized_matmul(h_bf.astype(mx.float32), e[1], e[2], e[3], transpose=True,
                                                 group_size=int(qh.group_size), bits=int(qh.bits)).astype(mx.float32)
                        la = mx.concatenate([ls, le], axis=-1)
                        idm = mx.concatenate([h["sids"], e[0]], axis=0)
                    else:
                        la, idm = ls, h["sids"]
                    outs[name] = idm[topk_ids(la, K16)]
                check = meta["anchors"] % 16 == 0
                if check:
                    full_logits = draft.lm_head(hidden)[..., :V].astype(mx.float32)
                mx.eval(cand, chain, *outs.values(), *(subs.values() if check else ()),
                        *([full_logits] if check else []))
                cand_np = np.asarray(cand)
                chain_np = np.asarray(chain)
                if validation and seq["id"] == validation["id"] and "replay_rows_equal" not in validation:
                    real = np.asarray(validation["real_cand"])
                    validation["replay_rows_equal"] = int(sum(set(real[j].tolist()) == set(cand_np[j].tolist())
                                                              for j in range(CAP)))
                    validation["replay_overlap"] = [len(set(real[j].tolist()) & set(cand_np[j].tolist()))
                                                    for j in range(CAP)]
                n_acc = 0
                while n_acc < CAP and pos + 1 + n_acc < b and chain_np[n_acc] == tokens[pos + 1 + n_acc]:
                    n_acc += 1
                rows = [j for j in range(CAP) if pos + 1 + j < b]
                for name, o in outs.items():
                    o_np = np.asarray(o)
                    A = agg[(seq["set"], seq["kind"])][name]
                    T = agg[(seq["set"], "ALL")][name]
                    mem = heads[name]["member"]
                    ex = extras[name][4] if extras[name] is not None else None
                    for j in rows:
                        fs = set(cand_np[j].tolist())
                        if fallback:
                            ok = cont = True
                        else:
                            ok = fs == set(o_np[j].tolist())
                            inl = mem[cand_np[j]]
                            if ex is not None:
                                inl = inl | np.isin(cand_np[j], ex)
                            cont = bool(inl.all())
                        for X in (A, T):
                            X["rows"] += 1
                            X["exact"] += ok
                            X["contained"] += cont
                            X["miss"] += not cont
                            X["other"] += cont and not ok
                            X["fallback_rows"] += fallback
                    if check and not fallback:
                        fl = np.asarray(full_logits)
                        sl = np.asarray(subs[name])
                        ids = L[name]
                        bx = bitx[name]
                        bx["checks"] += 1
                        d = np.abs(fl[:, ids] - sl)
                        bx["sub_equal"] += bool((d == 0).all())
                        bx["sub_maxabs"] = max(bx["sub_maxabs"], float(d.max()))
                        if extras[name] is not None:
                            e = extras[name]
                            le = np.asarray(mx.quantized_matmul(h_bf.astype(mx.float32), e[1], e[2], e[3], transpose=True,
                                                                group_size=int(qh.group_size), bits=int(qh.bits)))
                            de = np.abs(fl[:, e[4]] - le)
                            bx["extra_checks"] += 1
                            bx["extra_equal"] += bool((de == 0).all())
                            bx["extra_maxabs"] = max(bx["extra_maxabs"], float(de.max()))
                meta["anchors"] += 1
                meta["rows"] += len(rows)
                meta["accepted"] += n_acc
                ctx_from = pos
                pos = pos + n_acc + 1
            # the next span's first call appends everything up to its anchor (follow-up prompt rows)
        if meta["sequences"] % 25 == 0:
            print(MODE, KEY, meta, f"{time.time() - t_start:.0f}s", flush=True)
    res = dict(mode=MODE, key=KEY, tree=C.tree_state(TREE), engine_file=engine_file, chosen_config=chosen,
               lists={n: int(len(v)) for n, v in L.items()}, meta=meta, seconds=time.time() - t_start,
               keep_ctx=keep_ctx, cap=CAP, top_k=K16,
               groups={f"{s}|{k}": {n: dict(v, exact_rate=v["exact"] / max(v["rows"], 1),
                                            contained_rate=v["contained"] / max(v["rows"], 1))
                                    for n, v in d.items()} for (s, k), d in agg.items()},
               bit_exact=dict(bitx), validation=validation,
               mean_accepted_per_anchor=meta["accepted"] / max(meta["anchors"], 1))
    C.save(RUN / f"f2-{MODE}-{KEY}.json", res)
    for g, d in sorted(res["groups"].items()):
        if g.endswith("ALL"):
            print(g, {n: round(100 * v["exact_rate"], 3) for n, v in d.items()})
    print(json.dumps(res["bit_exact"]), meta)


if __name__ == "__main__":
    main()
