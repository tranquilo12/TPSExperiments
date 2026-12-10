"""Greedy divergence audit for F3 (method and criterion of Exp 14 scripts/greedy_audit.py).

Usage: venv python -B tie_audit.py <run> <tree> <target_key> <empirical_V>   (tree = exp15f-shortlist)

For every T=0 unit whose tokens differ between the stock-65k arm and the empirical arm (from the
F3 branch ABBA passes), replay each arm in-process (frspec_states: stock state reproduces the
hardening branch, empirical state the shortlist branch), hook the live verifier and read the
target logits at the first differing position. Criterion (Exp 14): each live verifier selects its
own argmax, and the peer token lies within one bf16 ULP of it, in both replays.
"""

# ruff: noqa: E402
from contextlib import ExitStack
from importlib import import_module
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN = TREE = KEY = EV = None


def margin(mx, logits, own, peer):
    a, b = float(logits[own].item()), float(logits[peer].item())
    actual = int(mx.argmax(logits).item())
    ulp = 2.0 ** (math.floor(math.log2(max(abs(a), abs(b), 2.0 ** -126))) - 7)
    return dict(token=own, other=peer, target_argmax=actual, logit=a, other_logit=b, gap=a - b, bf16_ulp=ulp,
                within_one_bf16_ulp=actual == own and 0 <= a - b <= ulp)


def replay(mx, target, tok, draft, prompt, expected, pos_req, peer):
    gen = import_module("mlx_dspark.generate")
    ts = import_module("mlx_dspark.tree_sampling")
    original_verify, original_walk, original_pick = target.verify_tree, ts.walk_masked, gen._pick
    state = dict(position=1, pending=None, obs=None)

    def inspect_at(pos, chosen, logits):
        if pos == pos_req:
            assert expected[pos] == chosen
            state["obs"] = margin(mx, logits, chosen, peer)

    def pick(logits, *a, **k):
        chosen = original_pick(logits, *a, **k)
        inspect_at(0, chosen, logits)
        return chosen

    def verify(*a, **k):
        out = original_verify(*a, **k)
        state["pending"] = out[0][0]
        return out

    def walk(tree, targets, mask):
        path, bonus = original_walk(tree, targets, mask)
        emitted = [tree.tokens[r] for r in path[1:]] + [bonus]
        for j, t in zip(path, emitted, strict=True):
            inspect_at(state["position"], t, state["pending"][j])
            state["position"] += 1
        return path, bonus

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(target, "verify_tree", verify))
        ctx.enter_context(patch.object(ts, "walk_masked", walk))
        ctx.enter_context(patch.object(gen, "_pick", pick))
        res = gen.dflash_generate(target, tok, draft, prompt_ids=prompt, temperature=0.0, seed=None, tree=0,
                                  max_new_tokens=256, max_draft_tokens=7, top_p=1.0, top_k=0, lookup_drafts=False)
    return list(res.token_ids) == expected, state["obs"]


def main():
    global RUN, TREE, KEY, EV
    RUN, TREE, KEY, EV = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    import mlx.core as mx

    from engine_stack import load_stack
    from frspec_states import build_states, use

    labels = (["A1", "A2", "A3", "A4"], ["B1", "B2", "B3", "B4"]) if KEY == "base" else (["Au1", "Au2"], ["Bu1", "Bu2"])
    arms = {}
    for arm, labs in zip(("S", "E"), labels, strict=True):
        for lab in labs:
            for r in C.read(RUN / f"f3-{lab}.json")["rows"]:
                if r["seed"] is None:
                    arms.setdefault(arm, {}).setdefault((r["suite"], r["workload"]), set()).add(tuple(r["ids"]))
    prompts = {(p["suite"], p["workload"]): p["ids"] for p in C.read(C.E14_RUN1 / f"stock-{KEY}.json")["prompts"]}
    units = []
    for k in sorted(arms["S"]):
        s_set, e_set = arms["S"][k], arms["E"][k]
        assert len(s_set) == 1 and len(e_set) == 1, ("greedy repeat differs within one arm", k)
        s, e = list(next(iter(s_set))), list(next(iter(e_set)))
        if s != e:
            p = next((i for i, (x, y) in enumerate(zip(s, e)) if x != y), min(len(s), len(e)))
            units.append(dict(unit=list(k), position=p, stock_ids=s, emp_ids=e))
    target, tok, draft, _ = load_stack(RUN, KEY, TREE)
    states = build_states(draft, {"S": ("stock", 65536), "E": ("empirical", EV)})
    out = []
    for u in units:
        k = tuple(u["unit"])
        p = u["position"]
        rec = dict(unit=u["unit"], position=p)
        if p >= min(len(u["stock_ids"]), len(u["emp_ids"])):
            rec["reason"] = "length differs after an identical prefix"
            out.append(rec)
            continue
        rec.update(stock_token=u["stock_ids"][p], emp_token=u["emp_ids"][p],
                   stock_text=tok.decode([u["stock_ids"][p]]), emp_text=tok.decode([u["emp_ids"][p]]))
        for arm, own, peer in (("S", u["stock_ids"], u["emp_ids"][p]), ("E", u["emp_ids"], u["stock_ids"][p])):
            use(draft, states, arm)
            same, obs = replay(mx, target, tok, draft, prompts[k], own, p, peer)
            rec[arm] = dict(reproduced=same, **(obs or {}))
        rec["verified_tie"] = all(rec[a].get("reproduced") and rec[a].get("within_one_bf16_ulp") for a in ("S", "E"))
        out.append(rec)
        print(rec["unit"], p, rec["stock_text"], "|", rec["emp_text"], "tie", rec["verified_tie"],
              {a: (round(rec[a].get("gap", float("nan")), 4), rec[a].get("bf16_ulp")) for a in ("S", "E")}, flush=True)
    use(draft, states, "S")
    C.save(RUN / f"f3-greedy-tie-audit-{KEY}.json", dict(
        criterion="Exp 14: both live verifiers select their own argmax; the peer token lies within one bf16 ULP of it in both replays",
        units_compared=len(arms["S"]), differing_units=len(units), verified_ties=sum(r.get("verified_tie", False) for r in out),
        differences=out))


if __name__ == "__main__":
    main()
