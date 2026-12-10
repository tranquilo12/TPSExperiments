"""Run 3: lock the stock reference, probe two arms, continue the winner, apply the gate."""

import json
import math
from pathlib import Path
import random
from statistics import fmean
import sys
import time
from unittest.mock import patch

import train
from train import BLOCKS, binding, example, observed_path, read, save_tensors, validate
from benchmark import DRAFT, e12, load_dflash, mx, snapshot, tree_sampling
from distill import SLOTS, attach
from distill_v3 import (
    GROUPS,
    chain_rows,
    entropy,
    group,
    kl,
    loss_parts,
    master_weights,
    objective,
    observed_rows,
    prepare,
    run_blocks,
    selector_targets,
    unary_kl,
)
from host import save
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

RUN2 = Path(__file__).resolve().parents[1] / "runs/20261207T112711Z-exp14-run2"
CACHE = RUN2 / "teacher_cache"
SEED = 1414
ACCUM = 8
PROBE = 100
FLOOR = 300
LIMIT = 400
WARMUP = 25
CLIP = 1.0
GATE = 2.3200
NODE_FLOOR = 4.8
ARMS = ("joint_calibrated", "lora_only_control")


def corpus():
    rows = read(RUN2 / "corpus_manifest.json")["rows"]
    split = {k: [r for r in rows if r["split"] == k] for k in ("train", "val")}
    assert [len(v) for v in split.values()] == [500, 32]
    return split["train"], split["val"]


def drafter():
    model, _ = load_dflash(snapshot(DRAFT, e12.DRAFTER), quantize=False)
    model.share_block_window(True)
    return model


def frozen_stock():
    """The released weights on the same kernels as the trained model."""
    model = drafter()
    attach(model)
    model.freeze()
    return model


def train_example(row, mask, rng):
    """The Run 2 block layout with fresh anchors from the full continuation."""
    arrays, meta = mx.load(
        str(CACHE / (row["id"] + ".safetensors")), return_metadata=True
    )
    rec = json.loads(meta["record"])
    assert rec["row"] == row and row["split"] == "train"
    pool = [t for start, end in rec["spans"] for t in range(start - 1, end - SLOTS)]
    edges = [i * len(pool) // BLOCKS for i in range(BLOCKS + 1)]
    positions = [pool[rng.randrange(a, b)] for a, b in zip(edges, edges[1:])]
    ts = mx.array(positions, mx.int32)
    idx = ts[:, None] + mx.arange(SLOTS)[None, :]
    masks = mx.broadcast_to(mask, (BLOCKS, SLOTS, mask.size))
    return dict(
        {k: arrays[k][idx] for k in ("top_ids", "top_probs", "y_prob")},
        positions=positions,
        anchors=arrays["tokens"][ts],
        y=arrays["tokens"][idx + 1],
        context=arrays["fused_hidden"][None, : max(positions)],
        embedded=mx.concatenate([arrays["embedded"][ts, None, :], masks], axis=1),
    )


def stream(rows, step):
    """The eight rollouts of one step. Each pass uses a new order and new anchors."""
    for i in range((step - 1) * ACCUM, step * ACCUM):
        epoch, position = divmod(i, len(rows))
        order = list(range(len(rows)))
        random.Random(f"{SEED}/{epoch}").shuffle(order)
        row = rows[order[position]]
        yield row, random.Random(f"{SEED}/{epoch}/{step}/{row['id']}")


def confidence(model, rows, bindings):
    """Selector confidence and D-Cut activity on the fixed validation anchors."""
    ent, top, observed, nodes, uncut = [], [], [], [], []
    losses = dict(unary=[], selector=[])
    for index, row in enumerate(rows):
        head, mask, vocab = bindings[row["target"]]
        ex = example(CACHE, row, mask)
        o = run_blocks(model, ex, head, vocab)
        chain = chain_rows(o["scores"])
        ent.append(entropy(chain))
        top.append(mx.softmax(chain, axis=-1).max(axis=-1))
        rows_y = observed_rows(model, o["candidates"], o, ex)
        observed.append([entropy(rows_y), mx.softmax(rows_y, axis=-1).max(axis=-1)])
        cs, p = selector_targets(o, ex, vocab)
        logq = nn.log_softmax(observed_rows(model, cs, o, ex), axis=-1)
        losses["unary"].append(unary_kl(o, ex).mean())
        losses["selector"].append(kl(p, logq).mean())
        mx.eval(ent[-1], top[-1], observed[-1], losses)
        for b in range(BLOCKS):
            tree, active = tree_sampling.device_tree_dcut(
                o["candidates"][b],
                o["scores"][b],
                SLOTS,
                int(ex["anchors"][b].item()),
                4,
            )
            nodes.append((index, int(active.sum().item())))
            if row["temperature"] == 0.0:
                uncut.append(
                    observed_path(
                        tree.tokens.tolist(),
                        tree.parent.tolist(),
                        [1] * tree.width,
                        ex["y"][b].tolist(),
                    )
                )

    def slots(values):
        return mx.concatenate(values).mean(axis=0).tolist()

    h, m = slots(ent), slots(top)
    hy, my = slots([v[0] for v in observed]), slots([v[1] for v in observed])
    return dict(
        # The Run 2 diagnosis counted the root and the first eight rollouts.
        active_dcut_nodes=fmean(n for i, n in nodes if i < 8),
        active_dcut_nodes_all_rows=fmean(n for _, n in nodes),
        greedy_accept_without_dcut=fmean(uncut),
        chain_entropy=fmean(h),
        chain_entropy_by_slot=h,
        chain_max_p=fmean(m),
        chain_max_p_by_slot=m,
        observed_entropy=fmean(hy),
        observed_entropy_by_slot=hy,
        observed_max_p=fmean(my),
        kl_unary=fmean(v.item() for v in losses["unary"]),
        kl_selector=fmean(v.item() for v in losses["selector"]),
    )


def evaluate(model, rows, bindings, step):
    return confidence(model, rows, bindings) | validate(
        model, rows, CACHE, bindings, step
    )


def brief(record):
    return {k: v for k, v in record.items() if k != "rollouts"}


def fit_temperature(rows, p):
    """The grid temperature with the lowest mean KL for each slot."""
    grid = [0.5 + 0.05 * i for i in range(51)]
    curve = mx.stack(
        [kl(p, nn.log_softmax(rows / t, axis=-1)).mean(axis=0) for t in grid]
    )
    best = mx.argmin(curve, axis=0).tolist()
    return dict(
        temperature=[grid[i] for i in best],
        kl_before=curve[10].tolist(),
        kl_after=[curve[i, s].item() for s, i in enumerate(best)],
        at_limit=[s + 1 for s, i in enumerate(best) if i in (0, len(grid) - 1)],
    )


def calibrate(stock, rows, bindings, count=96):
    """Stock selector statistics on training rollouts only."""
    chain, observed, targets = [], [], []
    for row in random.Random(f"{SEED}/calibration").sample(rows, count):
        head, mask, vocab = bindings[row["target"]]
        rng = random.Random(f"{SEED}/calibration/{row['id']}")
        ex = train_example(row, mask, rng)
        o = run_blocks(stock, ex, head, vocab)
        cs, p = selector_targets(o, ex, vocab)
        chain.append(chain_rows(o["scores"]))
        observed.append(observed_rows(stock, cs, o, ex))
        targets.append(p)
        mx.eval(chain[-1], observed[-1], p)
    chain, observed, targets = map(mx.concatenate, (chain, observed, targets))
    h = entropy(chain)
    return dict(
        rollouts=count,
        blocks=count * BLOCKS,
        h0=h.mean(axis=0).tolist(),
        h0_std=mx.std(h, axis=0).tolist(),
        max_p0=mx.softmax(chain, axis=-1).max(axis=-1).mean(axis=0).tolist(),
        target_entropy=(-targets * mx.log(mx.maximum(targets, 1e-38)))
        .sum(axis=-1)
        .mean(axis=0)
        .tolist(),
        selector=fit_temperature(observed, targets),
        literal_guard_at_step_0=mx.square(nn.relu(h - h.mean(axis=0))).mean().item(),
    )


def norms(grads):
    total = dict.fromkeys(GROUPS, 0.0)
    for k, g in tree_flatten(grads):
        total[group(k)] = total[group(k)] + mx.square(g).sum()
    return {k: math.sqrt(float(v)) for k, v in total.items()}


def stock_reference(stock, ex, head, vocab):
    return mx.stop_gradient(
        entropy(chain_rows(run_blocks(stock, ex, head, vocab)["scores"]))
    )


def audit(run):
    """Check the evaluation against Run 2 and measure the stock reference."""
    mx.set_cache_limit(2 << 30)
    rows, val = corpus()
    bindings = {k: binding(CACHE, k) for k in ("base", "uncensored")}
    stock = frozen_stock()
    result = dict(calibration=calibrate(stock, rows, bindings))
    print(json.dumps(result, indent=1), flush=True)
    mx.random.seed(1402)
    model = drafter()
    attach(model)
    result["step_0"] = evaluate(model, val, bindings, 0)
    print("step 0", json.dumps(brief(result["step_0"])), flush=True)
    reference = read(RUN2 / "val_eval.json")["evaluations"]
    keys = (
        "top16_coverage",
        "greedy_expected_accept",
        "t1_expected_tree_accept",
        "selection_score",
    )
    result["step_0_reproduces_run2"] = all(
        result["step_0"][k] == reference[0][k] for k in keys
    )
    # Sharper or flatter stock scores change D-Cut without a change in accuracy.
    forward = train.batch_forward
    result["stock_score_scale"] = {}
    for scale in (0.8, 1.0, 1.15, 1.3, 1.6):

        def scaled(*args, scale=scale):
            out = forward(*args)
            return out | dict(scores=out["scores"] * scale)

        with (
            patch.object(train, "batch_forward", scaled),
            patch("distill_v3.batch_forward", scaled),
        ):
            result["stock_score_scale"][scale] = brief(
                evaluate(model, val, bindings, 0)
            )
        print("scale", scale, result["stock_score_scale"][scale], flush=True)
    # Measure the step-0 gradient of each loss part before the optimizer changes a weight.
    t_sel = mx.array(result["calibration"]["selector"]["temperature"])
    h0 = mx.array(result["calibration"]["h0"])
    parts_at_0, sums = [], {}
    for row, rng in stream(rows, 1):
        head, mask, vocab = bindings[row["target"]]
        ex = train_example(row, mask, rng)
        own = stock_reference(stock, ex, head, vocab)
        for name, ref in (("slot", h0), ("anchor", own)):

            def part(which, ref=ref):
                return nn.value_and_grad(
                    model,
                    lambda: loss_parts(model, ex, head, vocab, t_sel=t_sel, h0=ref)[
                        which
                    ],
                )()

            for which in (
                ("guard",)
                if name == "anchor"
                else (
                    "unary",
                    "selector",
                    "guard",
                )
            ):
                value, grad = part(which)
                key = f"{which}_{name}"
                sums[key] = (
                    grad if key not in sums else tree_map(mx.add, sums[key], grad)
                )
                mx.eval(value, sums[key])
                parts_at_0.append((key, value.item()))
    result["step_0_loss"] = {k: fmean(v for n, v in parts_at_0 if n == k) for k in sums}
    result["step_0_gradient"] = {
        k: norms(tree_map(lambda g: g / ACCUM, v)) for k, v in sums.items()
    }
    print(result["step_0_loss"], result["step_0_gradient"], flush=True)
    del sums
    weights = mx.load(str(RUN2 / "checkpoints/step-400.safetensors"))
    model.load_weights(list(weights.items()), strict=False)
    result["run2_step_400"] = brief(evaluate(model, val, bindings, 400))
    print("run 2 step 400", result["run2_step_400"], flush=True)
    save(run / "stock_reference.json", result)
    assert result["step_0_reproduces_run2"]


def create_optimizer():
    def schedule(peak):
        warm = optim.linear_schedule(peak / WARMUP, peak, WARMUP - 1)
        cosine = optim.cosine_decay(peak, LIMIT - WARMUP - 1, end=peak / 10)
        return optim.join_schedules([warm, cosine], [WARMUP])

    # MLX disables bias correction by default, which multiplies early updates by 3 to 6.
    return optim.MultiOptimizer(
        [
            optim.AdamW(
                schedule(g["lr"]), weight_decay=g["decay"], bias_correction=True
            )
            for g in GROUPS.values()
        ],
        [
            lambda key, value, name=name: group(key) == name
            for name in list(GROUPS)[:-1]
        ],
    )


class Arm:
    def __init__(self, run, name, context):
        self.run, self.name, self.context = run, name, context
        mx.random.seed(1402)
        self.model = drafter()
        self.initial = prepare(self.model, name)
        self.opt = create_optimizer()
        self.evaluations = []
        self.step = 0

    def loss_and_grad(self, row, rng):
        c = self.context
        head, mask, vocab = c["bindings"][row["target"]]
        ex = train_example(row, mask, rng)
        # The joint arm uses the per-slot stock mean. The control uses the same anchors.
        h0 = c["h0"]
        if self.name == "lora_only_control":
            h0 = stock_reference(c["stock"], ex, head, vocab)

        def fn():
            parts = loss_parts(self.model, ex, head, vocab, t_sel=c["t_sel"], h0=h0)
            return objective(parts, self.name), parts

        return nn.value_and_grad(self.model, fn)()

    def update(self):
        begin = time.time()
        self.step += 1
        total, logs = None, []
        for row, rng in stream(self.context["train"], self.step):
            (loss, parts), grad = self.loss_and_grad(row, rng)
            total = grad if total is None else tree_map(mx.add, total, grad)
            mx.eval(loss, parts, total)
            logs.append(dict({k: v.item() for k, v in parts.items()}, loss=loss.item()))
        assert all(math.isfinite(v) for d in logs for v in d.values()), (
            self.step,
            logs,
        )
        params = dict(tree_flatten(self.model.trainable_parameters()))
        # The gradient of 0.5 * anchor * |W - W0|^2 enters before the norm clip.
        grads = {
            k: g / ACCUM + GROUPS[group(k)]["anchor"] * (params[k] - self.initial[k])
            for k, g in tree_flatten(total)
        }
        before = norms(grads)
        grads, norm = optim.clip_grad_norm(tree_unflatten(list(grads.items())), CLIP)
        self.opt.update(self.model, grads)
        mx.eval(self.model.trainable_parameters(), self.opt.state, norm)
        record = dict(
            arm=self.name,
            step=self.step,
            **{k: fmean(d[k] for d in logs) for k in logs[0]},
            grad_norm=norm.item(),
            group_grad_norm=before,
            lora_lr=self.opt.optimizers[-1].learning_rate.item(),
            wall_seconds=time.time() - begin,
            peak_gb=mx.get_peak_memory() / 1e9,
        )
        with (self.run / "train_log.jsonl").open("a") as fp:
            fp.write(json.dumps(record) + "\n")

    def checkpoint(self, step):
        return self.run / "checkpoints" / f"{self.name}-{step}.safetensors"

    def best(self):
        trained = [e for e in self.evaluations if e["step"]]
        eligible = [e for e in trained if e["active_dcut_nodes"] >= NODE_FLOOR]
        return max(eligible or trained, key=lambda e: e["selection_score"])

    def validate(self):
        c = self.context
        record = evaluate(self.model, c["val"], c["bindings"], self.step)
        drift = dict.fromkeys(GROUPS, 0.0)
        params = dict(tree_flatten(self.model.trainable_parameters()))
        for k, v in params.items():
            assert mx.all(mx.isfinite(v)).item()
            drift[group(k)] += mx.square(v - self.initial[k]).sum().item()
        record["drift_l2"] = {k: math.sqrt(v) for k, v in drift.items()}
        self.evaluations.append(record)
        if self.step:
            save_tensors(self.checkpoint(self.step), master_weights(self.model))
            keep = {self.best()["step"], self.step}
            for e in self.evaluations:
                if e["step"] not in keep:
                    self.checkpoint(e["step"]).unlink(missing_ok=True)
        save(self.run / f"val-{self.name}.json", dict(evaluations=self.evaluations))
        print(self.name, json.dumps(brief(record)), flush=True)

    def advance(self, stop, every):
        while self.step < stop:
            self.update()
            if self.step % every == 0:
                self.validate()
                if self.step >= FLOOR and self.best()["step"] <= self.step - 2 * every:
                    return


def fit(run):
    mx.set_cache_limit(2 << 30)
    reference = read(run / "stock_reference.json")
    rows, val = corpus()
    (run / "checkpoints").mkdir()
    bindings = {k: binding(CACHE, k) for k in ("base", "uncensored")}
    context = dict(
        train=rows,
        val=val,
        bindings=bindings,
        t_sel=mx.array(reference["calibration"]["selector"]["temperature"]),
        h0=mx.array(reference["calibration"]["h0"]),
        stock=frozen_stock(),
    )
    arms = []
    for name in ARMS:
        arm = Arm(run, name, context)
        arm.validate()
        assert (
            arm.evaluations[0]["selection_score"]
            == reference["step_0"]["selection_score"]
        )
        arm.advance(PROBE, 25)
        arms.append(arm)

    # An arm with enough active nodes wins before a higher score without them.
    def rank(arm):
        e = arm.best()
        return e["active_dcut_nodes"] >= NODE_FLOOR, e["selection_score"]

    winner = max(arms, key=rank)
    save(
        run / "probe_comparison.json",
        dict(
            probe_steps=PROBE,
            winner=winner.name,
            node_floor=NODE_FLOOR,
            arms={
                a.name: dict(
                    best=brief(a.best()), evaluations=[brief(e) for e in a.evaluations]
                )
                for a in arms
            },
        ),
    )
    print("winner", winner.name, flush=True)
    del arms, arm
    mx.clear_cache()
    winner.advance(LIMIT, 50)
    best = winner.best()
    passed = best["selection_score"] > GATE
    save(
        run / "val_eval.json",
        dict(
            winner=winner.name,
            best_step=best["step"],
            last_step=winner.step,
            best=brief(best),
            gate=dict(threshold=GATE, value=best["selection_score"], passed=passed),
            evaluations=winner.evaluations,
        ),
    )
    print("gate", passed, best["step"], best["selection_score"], flush=True)


if __name__ == "__main__":
    dict(audit=audit, fit=fit)[sys.argv[2]](Path(sys.argv[1]))
