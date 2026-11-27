"""Estimate block-verification yield on actual K16 drafts under the existing token verifier."""

import argparse
import importlib
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .selector_width import BASE, BUDGET, SEEDS, SERVER, environment, generate_row
from .selector_width import health_ok, local_stack, sha, write_json


def expected_lengths(p, q, columns):
    """Return expected committed lengths given a draft. p includes only the q support."""
    slots = np.arange(len(columns))
    ratios = p[slots, columns] / q[slots, columns]
    token = 1 + np.cumprod(np.minimum(ratios, 1)).sum()
    prefix_weight = 1.0
    chances = []
    for i, ratio in enumerate(ratios):
        prefix_weight = min(1.0, prefix_weight * ratio)
        if i + 1 == len(ratios):
            chances.append(prefix_weight)
        else:
            # Outside the candidate set proposal mass is zero. Include all target mass.
            mass = max(0.0, prefix_weight - np.minimum(prefix_weight * p[i + 1], q[i + 1]).sum())
            denominator = mass + 1 - prefix_weight
            chances.append(mass / denominator if denominator > 1e-14 else 1.0)
    # A prefix survives if this length or any greater length wins its independent draw.
    block = 1 + (1 - np.cumprod(1 - np.array(chances[::-1]))).sum()
    return [float(token), float(block)]


def run(output):
    import mlx.core as mx

    if output.exists():
        raise FileExistsError(output)
    source = BASE / "selector_width_timing.json"
    previous = json.loads(source.read_text())
    record = {"timing_sha256": sha(source), "probe_sha256": sha(__file__), "rows": []}
    gen = importlib.import_module("mlx_dspark.generate")
    with local_stack(record) as (target, tok, draft):
        original_select = draft.select_block
        original_accept = gen._spec_sample_accept_arr
        for name, ids in previous["prompt_ids"].items():
            if name == "roofline_control":
                continue
            for seed in SEEDS:
                reference = [
                    next(r for r in pair["rows"] if r["width"] == 16)
                    for pair in previous["pairs"]
                    if pair["valid"] and (pair["case"], pair["temp"], pair["seed"], pair["budget"])
                    == (name, 1, seed, BUDGET)
                ]
                captures = []
                sparse_ids = None

                def select(*args, **kw):
                    nonlocal sparse_ids
                    sampled = original_select(*args, **kw)
                    sparse_ids = sampled[1]
                    return sampled

                def accept(logits, tokens, probs, temp, top_p, top_k):
                    result = original_accept(logits, tokens, probs, temp, top_p, top_k)
                    assert (temp, top_p, top_k) == (1, 1, 0)
                    p = mx.softmax(logits / temp, axis=-1)[:len(tokens)].astype(mx.float32)
                    p /= mx.sum(p, axis=1, keepdims=True)
                    sparse_p = mx.take_along_axis(p, sparse_ids, axis=1)
                    sparse_q = mx.take_along_axis(probs, sparse_ids, axis=1).astype(mx.float32)
                    hits = sparse_ids == mx.array(tokens).reshape(-1, 1)
                    mx.eval(sparse_p, sparse_q, hits)
                    q = np.array(sparse_q, dtype=np.float64)
                    matched = np.array(hits)
                    assert (matched.sum(1) == 1).all() and np.allclose(q.sum(1), 1, atol=0.004)
                    q /= q.sum(1, keepdims=True)
                    captures.append(expected_lengths(np.array(sparse_p, dtype=np.float64), q, matched.argmax(1)))
                    return result

                before = environment(SERVER)
                with patch.object(draft, "select_block", select), patch.object(gen, "_spec_sample_accept_arr", accept):
                    trial = generate_row(target, tok, draft, ids, 16, 1, seed, BUDGET)
                after = environment(SERVER)
                assert len(reference) == 2 and len(captures) == len(trial["commits"])
                assert all(r["ids"] == trial["ids"] and r["commits"] == trial["commits"] for r in reference)
                valid = health_ok(before, after)
                starts = np.cumsum([0, *trial["commits"][:-1]])
                eligible = starts + 8 <= BUDGET
                means = np.mean(np.array(captures)[eligible], axis=0)
                record["rows"].append(dict(case=name, seed=seed, rounds=int(eligible.sum()), token=means[0],
                                           block=means[1], per_round=captures, commits=trial["commits"],
                                           clean=valid, health_before=before, health_after=after))
                print(name, seed, int(eligible.sum()), *means, valid, flush=True)
    record["by_prompt"] = {}
    for name in sorted({row["case"] for row in record["rows"]}):
        rows = [r for r in record["rows"] if r["case"] == name]
        record["by_prompt"][name] = statistics.median(r["block"] / r["token"] for r in rows)
    write_json(output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
