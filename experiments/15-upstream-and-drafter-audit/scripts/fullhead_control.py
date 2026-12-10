"""Full-head control: live stock FR-Spec 65k vs the full 200,058-row head (MLX_DSPARK_FRSPEC=0), T=0.

Usage: venv python -B fullhead_control.py <run> <tree> <target_key>   (tree = exp15f-shortlist)
Informs the reviewer only (fullhead_control_intent.json); it does not change any gate.
"""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN, TREE, KEY = Path(sys.argv[1]), sys.argv[2], sys.argv[3]


def main():
    import mlx.core as mx

    from engine_stack import load_stack
    from frspec_states import build_states, use
    from tie_audit import replay

    target, tok, draft, _ = load_stack(RUN, KEY, TREE)
    states = build_states(draft, {"S": ("stock", 65536)})
    prompts = {(p["suite"], p["workload"]): p["ids"] for p in C.read(C.E14_RUN1 / f"stock-{KEY}.json")["prompts"]}
    from mlx_dspark.generate import dflash_generate

    def gen(ids):
        return list(dflash_generate(target, tok, draft, prompt_ids=ids, temperature=0.0, seed=None, tree=0,
                                    max_new_tokens=256, max_draft_tokens=7, top_p=1.0, top_k=0,
                                    lookup_drafts=False).token_ids)

    outs = {}
    for k, ids in prompts.items():
        use(draft, states, "S")
        s = gen(ids)
        use(draft, states, "full")
        f = gen(ids)
        outs[k] = (s, f)
    use(draft, states, "S")
    diffs = []
    for k, (s, f) in outs.items():
        if s == f:
            continue
        p = next((i for i, (x, y) in enumerate(zip(s, f)) if x != y), min(len(s), len(f)))
        rec = dict(unit=list(k), position=p)
        if p < min(len(s), len(f)):
            rec.update(stock_text=tok.decode([s[p]]), full_text=tok.decode([f[p]]))
            for arm, own, peer in (("S", s, f[p]), ("full", f, s[p])):
                use(draft, states, arm)
                same, obs = replay(mx, target, tok, draft, prompts[k], own, p, peer)
                rec[arm] = dict(reproduced=same, **(obs or {}))
            use(draft, states, "S")
            rec["gap_ulps"] = {a: rec[a]["gap"] / rec[a]["bf16_ulp"] for a in ("S", "full")}
            rec["verified_tie"] = all(rec[a]["reproduced"] and rec[a]["within_one_bf16_ulp"] for a in ("S", "full"))
        diffs.append(rec)
        print(rec["unit"], p, rec.get("stock_text"), "|", rec.get("full_text"), rec.get("gap_ulps"), flush=True)
    g1 = C.read(RUN / ("g1-B1.json" if KEY == "base" else "g1-Bu.json"))
    hard = {(r["suite"], r["workload"]): r["ids"] for r in g1["rows"] if r["seed"] is None}
    C.save(RUN / f"fullhead-control-{KEY}.json", dict(
        key=KEY, units=len(outs), differing_units=len(diffs),
        verified_one_ulp_ties=sum(d.get("verified_tie", False) for d in diffs),
        stock_equals_g1_hardening=sum(outs[k][0] == hard[k] for k in outs if k in hard),
        differences=diffs))
    print(KEY, "differing", len(diffs), "/", len(outs), flush=True)


if __name__ == "__main__":
    main()
