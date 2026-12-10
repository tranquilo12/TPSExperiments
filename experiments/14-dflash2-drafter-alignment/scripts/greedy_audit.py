"""Replay the first differing greedy decision and measure its target-logit margin."""

from contextlib import ExitStack
from importlib import import_module
import math
from pathlib import Path
import sys
from unittest.mock import patch
from benchmark import dflash_generate, mx, stack, tree_sampling
from host import save
from train import read


def margin(logits, own, peer):
    a, b = float(logits[own].item()), float(logits[peer].item())
    actual = int(mx.argmax(logits).item())
    ulp = 2.0 ** (math.floor(math.log2(max(abs(a), abs(b), 2.0**-126))) - 7)
    return dict(
        token=own,
        other=peer,
        target_argmax=actual,
        logit=a,
        other_logit=b,
        gap=a - b,
        bf16_ulp=ulp,
        within_one_bf16_ulp=actual == own and 0 <= a - b <= ulp,
    )


def replay(target, tok, draft, prompt, expected, requests):
    gen = import_module("mlx_dspark.generate")
    original_verify = target.verify_tree
    original_walk = tree_sampling.walk_masked
    original_pick = gen._pick
    position = 1
    observations = {}
    pending = None

    def inspect_at(pos, chosen, logits):
        if pos in requests:
            assert expected[pos] == chosen
            for other in requests[pos]:
                observations[pos, other] = margin(logits, chosen, other)

    def pick(logits, *args, **kw):
        chosen = original_pick(logits, *args, **kw)
        inspect_at(0, chosen, logits)
        return chosen

    def verify(*args, **kw):
        nonlocal pending
        output = original_verify(*args, **kw)
        pending = output[0][0]
        return output

    def walk(tree, targets, mask):
        nonlocal position
        path, bonus = original_walk(tree, targets, mask)
        emitted = [tree.tokens[r] for r in path[1:]] + [bonus]
        for j, token in zip(path, emitted, strict=True):
            if position < len(expected) and position in requests:
                inspect_at(position, token, pending[j])
            position += 1
        return path, bonus

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(target, "verify_tree", verify))
        ctx.enter_context(patch.object(tree_sampling, "walk_masked", walk))
        ctx.enter_context(patch.object(gen, "_pick", pick))
        actual = dflash_generate(
            target,
            tok,
            draft,
            prompt_ids=prompt,
            temperature=0.0,
            seed=None,
            tree=0,
            max_new_tokens=256,
            max_draft_tokens=7,
            top_p=1.0,
            top_k=0,
            lookup_drafts=False,
        )
    assert actual.token_ids == expected
    return observations


def audit(run, key):
    arms = {a: read(run / f"{a}-{key}.json") for a in ("A1", "B1", "B2", "A2")}
    rows = {
        (a, z["suite"], z["workload"], z["pass_index"]): z
        for a, d in arms.items()
        for z in d["rows"]
        if z["temperature"] == 0
    }
    cache = {}
    mismatches = []
    matches = 0
    for ix in range(2):
        labels = (("A1", "B1"), ("A2", "B2"))[ix]
        a, b = labels
        for k, stock in rows.items():
            if k[0] != a:
                continue
            aligned = rows[(b, *k[1:])]
            ids, other = stock["ids"], aligned["ids"]
            if ids == other:
                matches += 1
                continue
            pos = next(
                (i for i, (x, y) in enumerate(zip(ids, other)) if x != y),
                min(len(ids), len(other)),
            )
            rec = dict(labels=labels, suite=k[1], name=k[2], rep=k[3], position=pos)
            mismatches.append(rec)
            if pos == min(len(ids), len(other)):
                rec["reason"] = "length differs after an identical prefix"
                continue
            for label, x, y in [(a, ids, other), (b, other, ids)]:
                ck = (label, k[1], k[2])
                probe = cache.setdefault(ck, dict(ids=x, positions={}))
                assert probe["ids"] == x, "greedy repeat differs within one arm"
                probe["positions"].setdefault(pos, set()).add(y[pos])
            rec.update(stock_token=ids[pos], aligned_token=other[pos])
    for label in ("A1", "B1", "B2", "A2"):
        subset = {k: z for k, z in cache.items() if k[0] == label}
        if not subset:
            continue
        target, tok, draft = stack(run, key, label)
        for (_, suite, name), case in subset.items():
            prompt = next(
                z["ids"]
                for z in arms[label]["prompts"]
                if (z["suite"], z["workload"]) == (suite, name)
            )
            evidence = replay(
                target, tok, draft, prompt, case["ids"], case["positions"]
            )
            for rec in mismatches:
                if (
                    label in rec["labels"]
                    and (suite, name) == (rec["suite"], rec["name"])
                    and "stock_token" in rec
                ):
                    peer = (
                        rec["aligned_token"]
                        if label.startswith("A")
                        else rec["stock_token"]
                    )
                    rec[label] = evidence[rec["position"], peer]
        del target, tok, draft
        mx.clear_cache()
    for rec in mismatches:
        rec["verified_tie"] = all(
            rec.get(a, {}).get("within_one_bf16_ulp", False) for a in rec["labels"]
        )
    assert matches + len(mismatches) == 48
    save(
        run / f"greedy-{key}.json",
        dict(
            exact_pairs=matches,
            pairs=48,
            differences=mismatches,
            verified_ties=sum(r["verified_tie"] for r in mismatches),
            passed=all(r["verified_tie"] for r in mismatches),
            criterion="Both live target verifiers must select their own argmax. The peer token must lie within one bf16 ULP of that argmax in both replays.",
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2])
