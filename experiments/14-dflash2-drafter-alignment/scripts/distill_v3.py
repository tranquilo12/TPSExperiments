"""Run 3 objective: soft-target KL that keeps the confidence that D-Cut reads."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from distill import (
    K,
    SLOTS,
    MasterSelector,
    attach,
    batch_forward,
    softcap,
    sparse_lookup,
    ste_bf16,
)

GAMMA = 4.0
SELECTOR_WEIGHT = 0.5
GUARD_WEIGHT = 0.5

# Peak learning rate, decoupled weight decay, and pull toward the released weights.
GROUPS = dict(
    codebook=dict(lr=1e-5, decay=0.0, anchor=0.1),
    selector=dict(lr=2e-5, decay=0.0, anchor=0.05),
    conv=dict(lr=1e-5, decay=0.0, anchor=0.05),
    lora=dict(lr=8e-5, decay=1e-4, anchor=0.0),
)


def group(key):
    if "codebook" in key:
        return "codebook"
    if "candidate_selector.hidden_projection" in key:
        return "selector"
    return "conv" if "_conv." in key else "lora"


def prepare(model, arm):
    """Attach the trainable weights, then freeze the modules that this arm keeps."""
    attach(model)
    if arm == "lora_only_control":
        model.candidate_selector.freeze()
        for layer in model.layers:
            layer.attention_conv.freeze()
            layer.mlp_conv.freeze()
    flat = dict(tree_flatten(model.trainable_parameters()))
    sizes = {g: sum(group(k) == g for k in flat) for g in GROUPS}
    joint = arm == "joint_calibrated"
    assert sizes == dict(
        codebook=2 * joint, selector=1 * joint, conv=20 * joint, lora=72
    ), sizes
    return flat


def master_weights(model):
    """All 95 master tensors, so each arm uses one merge path."""
    weights = {
        k: v
        for k, v in tree_flatten(model.parameters())
        if "lora_" in k or "_conv." in k or "candidate_selector." in k
    }
    assert len(weights) == 95 and all(w.dtype == mx.float32 for w in weights.values())
    return weights


def run_blocks(model, ex, head, vocab):
    return batch_forward(
        model,
        ex["embedded"],
        ex["context"],
        ex["positions"],
        ex["anchors"],
        head,
        vocab,
    )


def entropy(scores):
    logq = nn.log_softmax(scores, axis=-1)
    return -(mx.exp(logq) * logq).sum(axis=-1)


def chain_rows(scores):
    """The score rows on the greedy chain. D-Cut accumulates their log-softmax."""
    rows = [scores[:, 0, 0]]
    for s in range(1, SLOTS):
        best = mx.argmax(mx.stop_gradient(rows[-1]), axis=-1)
        rows.append(mx.take_along_axis(scores[:, s], best[:, None, None], axis=1)[:, 0])
    return mx.stack(rows, axis=1)


def observed_rows(model, cs, o, ex):
    """The score rows that follow the observed predecessor, for any candidate set."""
    sel = model.candidate_selector
    prev = mx.concatenate([ex["anchors"][:, None], ex["y"][:, :-1]], axis=1)
    a, b = sel.predecessor_codebook[prev], sel.successor_codebook[cs]
    if isinstance(sel, MasterSelector):
        a, b = ste_bf16(a), ste_bf16(b)
    left = (a * sel.hidden_projection(o["hidden"]))[:, :, None]
    correction = (left @ b.swapaxes(-2, -1))[:, :, 0]
    unary = mx.take_along_axis(o["unary"], cs, axis=-1)
    return softcap(unary.astype(mx.float32) + correction.astype(mx.float32))


def selector_targets(o, ex, vocab):
    """Top-16 candidates with the target mode included, and the target mass on them."""
    cs, probs = o["candidates"], ex["top_probs"].astype(mx.float32)
    best = mx.argmax(probs, axis=-1, keepdims=True)
    mode = mx.take_along_axis(ex["top_ids"], best, axis=-1)
    missing = ~mx.any(cs == mode, axis=-1, keepdims=True)
    unary = mx.take_along_axis(mx.stop_gradient(o["unary"]), cs, axis=-1)
    lowest = mx.argmin(unary, axis=-1, keepdims=True)
    cs = mx.where(missing & (mx.arange(K) == lowest), mode, cs)
    p = sparse_lookup(cs, ex["top_ids"], probs, vocab)
    p = mx.where(cs == ex["y"][..., None], ex["y_prob"][..., None], p)
    return cs, p / p.sum(axis=-1, keepdims=True)


def kl(p, logq):
    return (p * (mx.log(mx.maximum(p, 1e-38)) - logq)).sum(axis=-1)


def unary_kl(o, ex, temperature=1.0):
    p = ex["top_probs"].astype(mx.float32)
    p = p / p.sum(axis=-1, keepdims=True)
    logq = nn.log_softmax(softcap(o["unary"]) / temperature, axis=-1)
    return kl(p, mx.take_along_axis(logq, ex["top_ids"], axis=-1))


def loss_parts(model, ex, head, vocab, *, t_sel, h0):
    """Slot-weighted unary KL, calibrated selector KL, and the D-Cut entropy guard."""
    o = run_blocks(model, ex, head, vocab)
    w = mx.exp(-mx.arange(SLOTS).astype(mx.float32) / GAMMA)
    w = w / w.sum()
    cs, p = selector_targets(o, ex, vocab)
    logq = nn.log_softmax(observed_rows(model, cs, o, ex) / t_sel[:, None], axis=-1)
    h = entropy(chain_rows(o["scores"]))
    return dict(
        unary=(unary_kl(o, ex) * w).sum(axis=-1).mean(),
        selector=(kl(p, logq) * w).sum(axis=-1).mean(),
        guard=mx.square(nn.relu(h - h0)).mean(),
        entropy=mx.stop_gradient(h.mean()),
    )


def objective(parts, arm):
    total = parts["unary"] + GUARD_WEIGHT * parts["guard"]
    if arm == "joint_calibrated":
        total = total + SELECTOR_WEIGHT * parts["selector"]
    return total
