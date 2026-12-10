"""F3 in-process paired run on exp15f-shortlist: stock 65k state vs empirical state, S E E S per unit.

Usage: venv python -B inproc_worker.py <run> <tree> <target_key> <blocks> <empirical_V>
Units: the f3-<target_key> schedule of bench_worker.py (Exp 11 anchor T1 x3 seeds, Exp 14
held-out T0, held-out T1 seed 137). Output: <run>/f3-inproc-<target_key>.json
"""

# ruff: noqa: E402
import gc
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN, TREE, KEY, BLOCKS, EV = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
LIVE_65K_SHA = "f473cac2f5cbeaac5a9b68f46be0811c10762fc5ebc171d4df3642a01d7dc0a1"
LEGACY = ("short_code", "long_code", "math_reasoning", "chat_prose")


def units():
    archive = C.read(C.E14_RUN1 / f"stock-{KEY}.json")
    cases = {(p["suite"], p["workload"]): p["ids"] for p in archive["prompts"]}
    held = list(cases)
    if KEY == "base":
        rows = [("anchor", w, s) for w in LEGACY for s in (42, 137, 999)]
        rows += [(s, w, None) for s, w in held] + [(s, w, 137) for s, w in held if s != "anchor"]
    else:
        rows = [(s, w, None) for s, w in held] + [(s, w, 137) for s, w in held]
    return cases, rows


def main():
    import mlx.core as mx
    from mlx_dspark.generate import dflash_generate

    from engine_stack import load_stack
    from frspec_states import build_states, sids_sha, use

    target, tok, draft, engine_file = load_stack(RUN, KEY, TREE)
    S, E = "stock_frspec_65536", f"empirical_{EV}"
    states = build_states(draft, {S: ("stock", 65536), E: ("empirical", EV)})
    shas = {n: sids_sha(s) for n, s in states.items()}
    assert shas[S] == LIVE_65K_SHA, shas
    cases, rows = units()

    def gen(ids, seed):
        return dflash_generate(target, tok, draft, prompt_ids=ids, seed=seed, temperature=float(seed is not None),
                               tree=0, max_new_tokens=256, max_draft_tokens=7, top_p=1.0, top_k=0, lookup_drafts=False)

    keys = list(cases)
    for arm in (S, E):
        use(draft, states, arm)
        for i, seed in [(3, None), (3, 137), (4, None)]:
            gen(cases[keys[i]], seed)
    mx.synchronize()
    mx.clear_cache()
    gc.collect()
    out = dict(key=KEY, tree=C.tree_state(TREE), engine_file=engine_file, sids_sha256=shas,
               v_short={n: int(s["v_short"]) for n, s in states.items()}, turbo=target.inkling_turbo,
               design="per unit S E E S; blocks = full passes over the units", blocks=BLOCKS, start=C.utc(), rows=[])
    for b in range(BLOCKS):
        for suite, name, seed in rows:
            for slot, arm in enumerate((S, E, E, S)):
                use(draft, states, arm)
                mx.synchronize()
                t0 = time.time()
                r = gen(cases[(suite, name)], seed)
                st = draft.__dict__["_turbo_frspec"]
                out["rows"].append(dict(
                    block=b, slot=slot, arm=arm, suite=suite, workload=name, seed=seed,
                    temperature=float(seed is not None), wall=t0, tokens=r.num_tokens, rounds=r.num_rounds,
                    ids=list(r.token_ids), commits=list(r.accept_lengths), decode_s=r.decode_seconds,
                    tok_s=r.decode_tokens_per_sec, accept_rd=r.mean_accept_len,
                    ms_rd=1000 * r.decode_seconds / r.num_rounds, prompt_active=bool(st["prompt_active"]),
                    extra=None if st["extra_ids"] is None else int(st["extra_ids"].shape[0])))
            C.save(RUN / f"f3-inproc-{KEY}.json", out)
        print(KEY, "block", b, "done", flush=True)
    use(draft, states, S)
    out.update(end=C.utc(), complete=True)
    C.save(RUN / f"f3-inproc-{KEY}.json", out)


if __name__ == "__main__":
    main()
