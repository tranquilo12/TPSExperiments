"""Isolated drafter select_lattice latency: full 200k head vs stock FR-Spec 65k vs empirical lists.

Usage: venv python -B lattice_microbench.py <run> <tree>   (tree on branch exp15f-shortlist)

One process, one bound drafter, one drafter cache. The cache is first filled past the 2,047-row
sliding window with real target taps (Exp 14 teacher-cache shards), so every timed call attends
the same window. Each timed call appends 4 new context rows (as a decode round does) and drafts
one 8-row block. Arms rotate call by call (A B C D, B C D A, ...). Per-arm prompt extras come
from one real held-out prompt via prepare_frspec_prompt.
"""

# ruff: noqa: E402
import json
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN, TREE = Path(sys.argv[1]), sys.argv[2]
ARMS = {"stock_frspec_65536": ("stock", 65536), "empirical_49152": ("empirical", 49152),
        "empirical_32768": ("empirical", 32768)}
N = 400
WARM = 40


def main():
    import mlx.core as mx
    import numpy as np

    from engine_stack import load_stack
    from frspec_states import build_states, sids_sha, use

    target, tok, draft, engine_file = load_stack(RUN, "base", TREE)
    states = build_states(draft, ARMS)
    shas = {n: sids_sha(s) for n, s in states.items()}
    man = C.read(C.E14_RUN2 / "corpus_manifest.json")
    rows = []
    for rid, rec in list(man["cache"].items())[:12]:
        w = mx.load(str(C.E14_RUN2 / rec["file"]))
        rows.append(w["fused_hidden"])
        toks = np.asarray(w["tokens"])
    fused = mx.concatenate(rows, axis=0)
    mx.eval(fused)
    assert fused.shape[0] > 2600, fused.shape
    # Fallback identity on the wired branch: per-prompt prepare_frspec_prompt decisions, every state.
    fallback = {}
    for r in C.read(RUN / "gen_outputs.json")["rows"]:
        if r["split"] == "heldout_multi":
            dec = {}
            for name in states:
                use(draft, states, name)
                draft.prepare_frspec_prompt(r["prompt_ids"])
                dec[name] = bool(states[name]["prompt_active"])
            fallback[r["id"]] = dict(source=r["source"], active=dec)
    fallback_identical = all(len(set(v["active"].values())) == 1 for v in fallback.values())
    gen = next(r for r in C.read(RUN / "gen_outputs.json")["rows"] if r["split"] == "heldout_codemath")
    for name in states:
        use(draft, states, name)
        draft.prepare_frspec_prompt(gen["prompt_ids"])
    cfg = draft.config
    mask_id = int(cfg.mask_token_id)
    dcache = draft.make_cache()
    use(draft, states, "stock_frspec_65536")
    from mlx_dspark.dflash_model import skip_ctx

    keep = int(cfg.sliding_window) - 1                # as dflash_generate bounds the first append
    first = fused[2100 - keep: 2100]
    for c in dcache:
        skip_ctx(c, 2100 - keep)
    anchor = int(toks[5])
    block = mx.array([[anchor] + [mask_id] * 7], dtype=mx.int32)
    out = draft.select_lattice(block, first[None], dcache, cap=7, anchor_id=anchor)
    mx.eval(*out)
    pool = fused[2100:]
    names = ["full", *ARMS]
    times = {n: [] for n in names}
    pos = 0
    for i in range(WARM + N):
        order = names[i % len(names):] + names[: i % len(names)]
        for n in order:
            use(draft, states, n)
            ctx = pool[pos: pos + 4]
            pos = (pos + 4) % (pool.shape[0] - 4)
            a = int(toks[(i * 7 + pos) % len(toks)])
            blk = mx.array([[a] + [mask_id] * 7], dtype=mx.int32)
            mx.synchronize()
            t0 = time.perf_counter()
            res = draft.select_lattice(blk, ctx[None], dcache, cap=7, anchor_id=a)
            mx.eval(*res)
            dt = time.perf_counter() - t0
            if i >= WARM:
                times[n].append(1000 * dt)
    use(draft, states, "stock_frspec_65536")
    res = dict(tree=C.tree_state(TREE), engine_file=engine_file, n=N, warmup=WARM, sids_sha256=shas,
               v_short={n: int(s["v_short"]) for n, s in states.items()},
               extras={n: (0 if s["extra_ids"] is None else int(s["extra_ids"].shape[0])) for n, s in states.items()},
               fallback_identical=fallback_identical,
               fallback_fired={n: sum(not v["active"][n] for v in fallback.values()) for n in states},
               fallback=fallback, arms={})
    base = statistics.median(times["stock_frspec_65536"])
    for n, t in times.items():
        t = sorted(t)
        trim = t[int(0.1 * len(t)): int(0.9 * len(t))]
        res["arms"][n] = dict(median_ms=statistics.median(t), trimmed_mean_ms=statistics.fmean(trim),
                              p10_ms=t[int(0.1 * len(t))], p90_ms=t[int(0.9 * len(t))],
                              median_delta_vs_stock65k_ms=statistics.median(t) - base)
    # Paired per-iteration deltas vs stock 65k (same rotation round).
    for n in names:
        if n == "stock_frspec_65536":
            continue
        d = sorted(x - y for x, y in zip(times[n], times["stock_frspec_65536"]))
        res["arms"][n]["paired_median_delta_ms"] = statistics.median(d)
        res["arms"][n]["paired_delta_iqr_ms"] = [d[len(d) // 4], d[3 * len(d) // 4]]
    C.save(RUN / "lattice_microbench.json", res)
    print(json.dumps(res["arms"], indent=1), shas)


if __name__ == "__main__":
    main()
