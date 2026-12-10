"""Train on cached teacher outputs, then select a checkpoint on validation rollouts."""

import json
import math
from pathlib import Path
import random
from statistics import fmean
import sys
import time

from benchmark import mx, load_dflash, snapshot, DRAFT, e12, tree_sampling
from distill import SLOTS, attach, batch_forward, batch_loss, frozen_head, regularizer
from host import save
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

BLOCKS = 8
STEPS = 500
WARMUP = 25
DRAWS = 8


def read(path):
    return json.loads(path.read_text())


def save_tensors(path, arrays):
    temp = path.with_name(path.stem + ".partial.safetensors")
    mx.save_safetensors(str(temp), arrays)
    temp.replace(path)


def binding(cache, key):
    arrays, meta = mx.load(
        str(cache / f"lm_head-{key}.safetensors"), return_metadata=True
    )
    info = json.loads(meta["record"])
    mask = arrays.pop("mask_embedding")
    # The runtime dispatches its head kernels on the concrete QuantizedLinear type.
    # Replace a single-group placeholder with the packed weights from this teacher.
    lm = nn.QuantizedLinear(
        info["group_size"],
        1,
        bias=False,
        bits=info["bits"],
        group_size=info["group_size"],
    )
    lm.update(arrays)
    assert lm.weight.shape[0] == lm.scales.shape[0] and not lm.trainable_parameters()
    return frozen_head(lm), mask, info["vocab"]


def example(cache, row, mask):
    arrays, meta = mx.load(
        str(cache / (row["id"] + ".safetensors")), return_metadata=True
    )
    rec = json.loads(meta["record"])
    assert rec["row"] == row
    rng = random.Random(1404 + row["seed"])
    pool = [t for start, end in rec["spans"] for t in range(start - 1, end - SLOTS)]
    assert len(pool) >= BLOCKS
    # Eight samples span the full continuation, without crossing user turns.
    positions = [
        pool[rng.randrange(i * len(pool) // BLOCKS, (i + 1) * len(pool) // BLOCKS)]
        for i in range(BLOCKS)
    ]
    ts = mx.array(positions, mx.int32)
    idx = ts[:, None] + mx.arange(SLOTS)[None, :]
    result = {k: arrays[k][idx] for k in ("top_ids", "top_probs", "y_prob")}
    return dict(
        **result,
        positions=positions,
        anchors=arrays["tokens"][ts],
        y=arrays["tokens"][idx + 1],
        context=arrays["fused_hidden"][None, : max(positions)],
        embedded=mx.concatenate(
            [
                arrays["embedded"][ts, None, :],
                mx.broadcast_to(mask, (BLOCKS, SLOTS, mask.size)),
            ],
            axis=1,
        ),
    )


def tree_arrays(tree):
    mask = getattr(tree, "row_mask", None)
    return (
        tree.tokens.tolist(),
        tree.parent.tolist(),
        mask.tolist() if mask is not None else [1] * tree.width,
    )


def observed_path(tokens, parents, mask, y):
    cur = 0
    for depth, token in enumerate(y):
        child = next(
            (
                j
                for j in range(1, len(tokens))
                if mask[j] and parents[j] == cur and tokens[j] == token
            ),
            None,
        )
        if child is None:
            return depth
        cur = child
    return len(y)


def expected_depth(tree, proposals, col, candidates, y, probabilities, observed_probs):
    """Integrate sibling rejection, and importance-sample deeper target prefixes."""
    tokens, parents, active = tree_arrays(tree)
    cur, weight, total = 0, 1.0, 0.0
    for depth, token in enumerate(y):
        kids = [i for i in range(1, len(tokens)) if parents[i] == cur and active[i]]
        if not kids:
            break
        p = probabilities[depth].copy()
        outside = max(0.0, 1.0 - p.sum())
        reach, accept_mass, next_mass, next_child = 1.0, 0.0, 0.0, None
        for j in kids:
            k = col[j]
            q = proposals[j]
            assert tokens[j] == candidates[cur, k]
            if q[k] <= 0.0:
                continue
            alpha = min(1.0, p[k] / q[k])
            accepted = reach * alpha
            accept_mass += accepted
            if tokens[j] == token:
                next_mass, next_child = accepted, j
            reach *= 1.0 - alpha
            if reach <= 1e-14:
                break
            p = np.maximum(0.0, p - q)
            residual = p.sum() + outside
            if residual <= 1e-12:
                # The verifier accepts this child if numerical cancellation exhausts the residual.
                accept_mass += reach
                if tokens[j] == token:
                    next_mass += reach
                    next_child = j
                break
            p /= residual
            outside /= residual
        total += weight * accept_mass
        if next_child is None or observed_probs[depth] <= 0.0:
            break
        weight *= next_mass / observed_probs[depth]
        cur = next_child
    return total


def validate(model, rows, cache, bindings, step):
    coverage, greedy, sampled = [], [], []
    detail = []
    for i, row in enumerate(rows):
        head, mask, vocab = bindings[row["target"]]
        ex = example(cache, row, mask)
        out = batch_forward(
            model,
            ex["embedded"],
            ex["context"],
            ex["positions"],
            ex["anchors"],
            head,
            vocab,
        )
        cs, scores = out["candidates"], out["scores"]
        mx.eval(cs, scores)
        covered = (cs == ex["y"][..., None]).any(axis=-1).mean().item()
        coverage.append(covered)
        accepts = []
        for b in range(BLOCKS):
            y = ex["y"][b].tolist()
            anchor = int(ex["anchors"][b].item())
            if row["temperature"] == 0.0:
                dt, active = tree_sampling.device_tree_dcut(
                    cs[b], scores[b], SLOTS, anchor, 4
                )
                values = observed_path(
                    dt.tokens.tolist(), dt.parent.tolist(), active.tolist(), y
                )
                greedy.append(values)
                accepts.append(values)
                continue
            assert row["temperature"] == 1.0
            ids, top, y_prob = (
                np.asarray(ex["top_ids"][b]),
                np.asarray(ex["top_probs"][b]),
                np.asarray(ex["y_prob"][b]),
            )
            # Use the exact observed token probability when computing the validation importance weight.
            candidate_probs = []
            for xs, ps, yy, py, selections in zip(
                ids, top, y, y_prob, np.asarray(cs[b]), strict=True
            ):
                exact = dict(zip(xs, ps.astype(np.float64), strict=True))
                exact[yy] = float(py)
                tail = max(1e-12, 1.0 - sum(exact.values())) / (vocab - len(exact))
                candidate_probs.append(
                    np.array([exact.get(c, tail) for c in selections], np.float64)
                )
            values = []
            for draw in range(DRAWS):
                mx.random.seed(1405000 + i * BLOCKS * DRAWS + b * DRAWS + draw)
                dt, q, col, cands = tree_sampling.device_sampled_tree(
                    cs[b], scores[b], SLOTS, anchor, 1.0, conv_k=4
                )
                values.append(
                    expected_depth(
                        dt,
                        np.asarray(q, dtype=np.float64),
                        np.asarray(col),
                        np.asarray(cands),
                        y,
                        candidate_probs,
                        y_prob,
                    )
                )
            accepts.append(fmean(values))
            sampled.append(accepts[-1])
        detail.append(
            dict(
                id=row["id"],
                target=row["target"],
                temperature=row["temperature"],
                positions=ex["positions"],
                coverage=covered,
                mean_accepted=fmean(accepts),
            )
        )
    assert len(rows) == 32 and len(greedy) == len(sampled) == 16 * BLOCKS
    return dict(
        step=step,
        top16_coverage=fmean(coverage),
        greedy_expected_accept=fmean(greedy),
        t1_expected_tree_accept=fmean(sampled),
        selection_score=(fmean(greedy) + fmean(sampled)) / 2,
        rollouts=detail,
    )


def create_optimizer():
    def schedule(peak):
        warm = optim.linear_schedule(peak / WARMUP, peak, WARMUP - 1)
        cosine = optim.cosine_decay(peak, STEPS - WARMUP - 1, end=peak / 10)
        return optim.join_schedules([warm, cosine], [WARMUP])

    return optim.MultiOptimizer(
        [optim.Adam(schedule(1e-5)), optim.Adam(schedule(1e-4))],
        [lambda key, value: "codebook" in key],
    )


def execute(run):
    mx.set_cache_limit(2 << 30)
    cache = run / "teacher_cache"
    rows = read(run / "corpus_manifest.json")["rows"]
    assert all(
        read(run / f"teacher-{k}.json")["counts"] == v
        for k, v in [
            ("base", {"train": 380, "val": 24}),
            ("uncensored", {"train": 120, "val": 8}),
        ]
    )
    assert (
        len(list(cache.glob("train-*.safetensors"))) == 500
        and len(list(cache.glob("val-*.safetensors"))) == 32
    )
    train = [r for r in rows if r["split"] == "train"]
    random.Random(1404).shuffle(train)
    val = [r for r in rows if r["split"] == "val"]
    mx.random.seed(1402)
    model, _ = load_dflash(snapshot(DRAFT, e12.DRAFTER), quantize=False)
    model.share_block_window(True)
    initial = attach(model)
    opt = create_optimizer()
    bindings = {k: binding(cache, k) for k in ("base", "uncensored")}
    store = run / "checkpoints"
    store.mkdir(exist_ok=True)
    evaluations = run / "val_eval.json"
    logfile = run / "train_log.jsonl"
    if evaluations.exists():
        report = read(evaluations)
    else:
        report = dict(
            steps=STEPS,
            blocks_per_step=BLOCKS,
            warmup=WARMUP,
            loss="gamma 3; four loss terms with unit weight; codebook L2 coefficient 0.1",
            selection="Highest equal-weight mean of greedy and T=1 validation accepted draft tokens, excluding bonus. Earlier step wins a tie.",
            validation="Eight fixed anchors per rollout. Greedy uses observed T=0 paths in the native pruned tree. T=1 integrates sibling rejection over eight sampled trees and importance-weights observed T=1 prefixes. Teacher probabilities outside the cached top 64 and observed token use the uniform tail.",
            validation_only=True,
            evaluations=[],
            best_step=None,
        )
    complete = report["evaluations"][-1]["step"] if report["evaluations"] else 0
    if complete:
        weights = mx.load(str(store / f"step-{complete}.safetensors"))
        model.load_weights(list(weights.items()), strict=False)
        opt.state = tree_unflatten(
            list(mx.load(str(store / f"optimizer-{complete}.safetensors")).items())
        )
    elif not report["evaluations"]:
        report["evaluations"].append(validate(model, val, cache, bindings, 0))
        save(evaluations, report)
    if logfile.exists():
        lines = [
            line
            for line in logfile.read_text().splitlines()
            if line and json.loads(line)["step"] <= complete
        ]
        logfile.write_text("".join(line + "\n" for line in lines))
    for step, row in enumerate(train, 1):
        if step <= complete:
            continue
        begin = time.time()
        head, mask, vocab = bindings[row["target"]]
        ex = example(cache, row, mask)

        def objective():
            return batch_loss(model, ex, head, vocab) + 0.1 * regularizer(
                model, initial
            )

        loss, grad = nn.value_and_grad(model, objective)()
        opt.update(model, grad)
        mx.eval(loss, model.trainable_parameters(), opt.state)
        value = loss.item()
        assert math.isfinite(value), (step, value)
        with logfile.open("a") as fp:
            fp.write(
                json.dumps(
                    dict(
                        step=step,
                        rollout=row["id"],
                        target=row["target"],
                        positions=ex["positions"],
                        loss=value,
                        lr=opt.optimizers[1].learning_rate.item(),
                        codebook_lr=opt.learning_rate.item(),
                        wall_seconds=time.time() - begin,
                        peak_gb=mx.get_peak_memory() / 1e9,
                    )
                )
                + "\n"
            )
        if step % 100:
            continue
        record = validate(model, val, cache, bindings, step)
        weights = dict(tree_flatten(model.trainable_parameters()))
        assert len(weights) == 95 and all(
            w.dtype == mx.float32 and mx.all(mx.isfinite(w)).item()
            for w in weights.values()
        )
        save_tensors(store / f"step-{step}.safetensors", weights)
        save_tensors(
            store / f"optimizer-{step}.safetensors", dict(tree_flatten(opt.state))
        )
        report["evaluations"].append(record)
        best = max(report["evaluations"][1:], key=lambda item: item["selection_score"])
        report["best_step"] = best["step"]
        save(evaluations, report)
        # Only the most recent optimizer state is needed for recovery.
        if step > 100:
            (store / f"optimizer-{step - 100}.safetensors").unlink(missing_ok=True)
        print(
            "validation",
            step,
            record["selection_score"],
            "best",
            best["step"],
            flush=True,
        )
    assert report["evaluations"][-1]["step"] == STEPS


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
