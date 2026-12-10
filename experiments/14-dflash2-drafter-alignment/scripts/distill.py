"""Teacher-forced DFlash 2 forward and training objective."""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from types import SimpleNamespace
import shutil
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_dspark.dflash_model import DFlashGroupedConv, topk_ids, walk_greedy
from mlx_dspark.inkling_kernels import quantized_head_rows
from mlx_dspark.load import load_dflash

TAPS = [5, 23, 41, 48]
MASK = 200056
WIDTH = 8
K = 16
SLOTS = 7


def softcap(x):
    return 30.0 * mx.tanh(x.astype(mx.float32) / 30.0)


def frozen_head(qhead):
    # Keep the exact qvgo8 forward. Its Metal kernel has no MLX backward rule.
    @mx.custom_function
    def project(hidden):
        return quantized_head_rows(hidden.astype(mx.bfloat16), qhead)

    @project.vjp
    def backward(hidden, cotangent, output):
        grad = mx.quantized_matmul(
            cotangent.astype(mx.float32),
            qhead.weight,
            qhead.scales,
            qhead.biases,
            transpose=False,
            group_size=qhead.group_size,
            bits=qhead.bits,
        )
        return grad.astype(hidden.dtype)

    return project


def grouped_attention(q, k, v, *, scale, mask):
    batch, heads, rows, dim = q.shape
    kv_heads = k.shape[1]
    qg = q.astype(mx.float32).reshape(batch, kv_heads, heads // kv_heads, rows, dim)
    kg = k.astype(mx.float32)[:, :, None]
    vg = v.astype(mx.float32)[:, :, None]
    logits = (qg @ kg.swapaxes(-1, -2)) * scale
    if mask is not None:
        logits = mx.where(mask, logits, -float("inf"))
    return (mx.softmax(logits, axis=-1) @ vg).reshape(q.shape).astype(q.dtype)


# MLX 0.32.5 selects the vector kernel by the calling thread's gradient state.
# Build only that lazy primitive on the caller's Metal stream outside its trace.
# The custom VJP connects it to the single graph for this optimizer step.
_SDPA_GRAPH = ThreadPoolExecutor(max_workers=1)


def block_attention(q, k, v, *, scale, mask):
    stream = mx.default_stream(mx.default_device())
    native_mask = mask[:, 0] if mask is not None and mask.ndim == 5 else mask

    @mx.custom_function
    def native(q, k, v):
        return _SDPA_GRAPH.submit(
            mx.fast.scaled_dot_product_attention,
            q,
            k,
            v,
            scale=scale,
            mask=native_mask,
            stream=stream,
        ).result()

    @native.vjp
    def backward(inputs, cotangent, output):
        def explicit(q, k, v):
            return grouped_attention(q, k, v, scale=scale, mask=mask)

        return tuple(mx.vjp(explicit, list(inputs), [cotangent])[1])

    return native(q, k, v)


def check_attention_gradient():
    q = mx.random.normal((1, 4, 8, 32))
    k = mx.random.normal((1, 2, 19, 32))
    v = mx.random.normal(k.shape)
    probe = mx.random.normal(q.shape)
    mask = mx.arange(19)[None, :] > mx.arange(8)[:, None]

    def independent(q, k, v):
        kr, vr = mx.repeat(k, 2, axis=1), mx.repeat(v, 2, axis=1)
        z = (q @ kr.swapaxes(-2, -1)) * 32**-0.5
        return (
            mx.softmax(mx.where(mask, z, -float("inf")), axis=-1) @ vr * probe
        ).sum()

    def tested(q, k, v):
        return (block_attention(q, k, v, scale=32**-0.5, mask=mask) * probe).sum()

    expected = mx.grad(independent, argnums=(0, 1, 2))(q, k, v)
    actual = mx.grad(tested, argnums=(0, 1, 2))(q, k, v)
    return [diffs(a, b) for a, b in zip(expected, actual, strict=True)]


def ste_bf16(w_f32):
    w_bf = w_f32.astype(mx.bfloat16)
    return (w_f32 + mx.stop_gradient(w_bf.astype(mx.float32) - w_f32)).astype(
        mx.bfloat16
    )


def block_linear(x, weight):
    # Keep the eight-row matrix multiply used by the released drafter.
    # MLX flattens the batch into a different Metal kernel when the RHS is shared.
    if x.ndim == 3 and x.shape[0] > 1:
        return mx.stack([x[i] @ weight.T for i in range(x.shape[0])])
    return x @ weight.T


class LoRA(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        rows, cols = linear.weight.shape
        self.lora_a = mx.random.normal((16, cols), dtype=mx.float32) * math.sqrt(
            1 / cols
        )
        self.lora_b = mx.zeros((rows, 16), mx.float32)

    def effective(self):
        return self.linear.weight.astype(mx.float32) + 2.0 * (self.lora_b @ self.lora_a)

    def __call__(self, x):
        return block_linear(x, ste_bf16(self.effective()))

    def merged(self):
        return self.effective().astype(mx.bfloat16)


class MasterLinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight.astype(mx.float32)

    def __call__(self, x):
        return block_linear(x, ste_bf16(self.weight))


class MasterConv(DFlashGroupedConv):
    def __init__(self, original):
        nn.Module.__init__(self)
        self.taps = original.taps
        self.num_groups = original.num_groups
        self.group_size = original.group_size
        self.kernel_projection = MasterLinear(original.kernel_projection)
        self.base_kernel = original.base_kernel.astype(mx.float32)

    def _convolve(self, x, delta, side):
        view = SimpleNamespace(
            taps=self.taps,
            num_groups=self.num_groups,
            group_size=self.group_size,
            base_kernel=ste_bf16(self.base_kernel),
        )
        return DFlashGroupedConv._convolve(view, x, delta, side)


class MasterSelector(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.hidden_projection = MasterLinear(original.hidden_projection)
        self.predecessor_codebook = original.predecessor_codebook.astype(mx.float32)
        self.successor_codebook = original.successor_codebook.astype(mx.float32)


def project_list(projection, blocks):
    weight = (
        ste_bf16(projection.effective())
        if isinstance(projection, LoRA)
        else projection.weight
    )
    return [block_linear(x, weight) for x in blocks]


def block_hidden(model, embeddings, context, positions):
    # All blocks share this sequence. Each query sees only its own prefix and block.
    x = embeddings
    batch = x.shape[0]
    stop = max(positions)
    assert (
        context.shape[0] == 1 and len(positions) == batch and stop <= context.shape[1]
    )
    window = model.layers[0].self_attn.sliding_window
    # MLX chooses the GEMM tile from the prefix length. A slice of a longer
    # projected prefix can differ by several bf16 units from the live result.
    starts = [max(0, t - (window - 1)) for t in positions]
    projected = project_list(model.fc, [context[:, :t] for t in positions])
    contexts = [
        model.hidden_norm(h)[:, start:]
        for h, start in zip(projected, starts, strict=True)
    ]
    pos = mx.array(positions, mx.int32)
    offset = positions[0] if batch == 1 else pos
    for layer in model.layers:
        att = layer.self_attn
        a, coeff = layer.attention_conv.prepare(layer.input_layernorm(x))
        # Share each effective weight across every prefix and the proposal batch.
        inputs = [*contexts, a]
        keys_list = project_list(att.k_proj, inputs)
        values_list = project_list(att.v_proj, inputs)
        keys_list = [
            model.rope(
                att.k_norm(k.reshape(*k.shape[:2], att.n_kv_heads, -1)).transpose(
                    0, 2, 1, 3
                ),
                offset=o,
            )
            for k, o in zip(keys_list, [*starts, offset], strict=True)
        ]
        values_list = [
            v.reshape(*v.shape[:2], att.n_kv_heads, -1).transpose(0, 2, 1, 3)
            for v in values_list
        ]
        prop_k, prop_v = keys_list[-1], values_list[-1]
        q = att.q_proj(a).reshape(batch, WIDTH, att.n_heads, -1)
        q = model.rope(att.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
        # Each block uses the same unpadded SDPA dispatch as the live decoder.
        # Context projection, RoPE, convolution, and feed-forward layers remain batched.
        outputs = []
        for b, t in enumerate(positions):
            start = starts[b]
            ctx_k, ctx_v = keys_list[b], values_list[b]
            lo = start
            if att.block_window:
                lo = max(lo, t + WIDTH - window)
            keys = mx.concatenate(
                [ctx_k[:, :, lo - start : t - start], prop_k[b : b + 1]], axis=2
            )
            values = mx.concatenate(
                [ctx_v[:, :, lo - start : t - start], prop_v[b : b + 1]], axis=2
            )
            outputs.append(
                block_attention(
                    q[b : b + 1],
                    keys,
                    values,
                    scale=att.scale,
                    mask=att._block_mask(WIDTH, t - lo),
                )
            )
        out = mx.concatenate(outputs, axis=0) if batch > 1 else outputs[0]
        out = att.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, WIDTH, -1))
        x = x + layer.attention_conv.finish(out, coeff)
        m, coeff = layer.mlp_conv.prepare(layer.post_attention_layernorm(x))
        x = x + layer.mlp_conv.finish(layer.mlp(m), coeff)
    return model.norm(x[:, 1:])


def batch_transition(model, cs, unary, hidden, anchors):
    sel = model.candidate_selector
    h = sel.hidden_projection(hidden)
    roots = mx.broadcast_to(anchors[:, None, None], (cs.shape[0], 1, K))
    prev = mx.concatenate([roots, cs[:, :-1]], axis=1)
    a, b = sel.predecessor_codebook[prev], sel.successor_codebook[cs]
    if isinstance(sel, MasterSelector):
        a, b = ste_bf16(a), ste_bf16(b)
    bilinear = (a * h[:, :, None]) @ b.swapaxes(-2, -1)
    logits = mx.take_along_axis(unary, cs, axis=-1)
    return softcap(
        logits[:, :, None, :].astype(mx.float32) + bilinear.astype(mx.float32)
    )


def transition(model, candidates, unary, hidden, anchor):
    return batch_transition(
        model, candidates[None], unary[None], hidden[None], mx.array([anchor])
    )[0]


def batch_forward(model, embedded, context, positions, anchors, head, vocab):
    hidden = block_hidden(model, embedded, context, positions)
    unary = (
        mx.concatenate([head(block) for block in hidden], axis=0)[:, :vocab]
        * model.config.output_multiplier
    )
    candidates = topk_ids(mx.stop_gradient(unary), K).reshape(-1, SLOTS, K)
    unary = unary.reshape(-1, SLOTS, vocab)
    scores = batch_transition(model, candidates, unary, hidden, anchors)
    return dict(hidden=hidden, unary=unary, candidates=candidates, scores=scores)


def forward(model, block_embed, context, anchor, head, vocab):
    out = batch_forward(
        model, block_embed, context, [context.shape[1]], mx.array([anchor]), head, vocab
    )
    out = {k: v[0] for k, v in out.items()}
    out["walk"] = walk_greedy(out["scores"], out["candidates"])
    return out


def projections(model):
    yield model, "fc", "fc"
    for i, layer in enumerate(model.layers):
        for group, names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                yield getattr(layer, group), name, f"layers.{i}.{group}.{name}"


def attach(model):
    model.freeze()
    for parent, name, key in projections(model):
        setattr(parent, name, LoRA(getattr(parent, name)))
    for layer in model.layers:
        layer.attention_conv = MasterConv(layer.attention_conv)
        layer.mlp_conv = MasterConv(layer.mlp_conv)
    model.candidate_selector = MasterSelector(model.candidate_selector)
    flat = dict(tree_flatten(model.trainable_parameters()))
    assert len(flat) == 36 * 2 + 20 + 3 and all(
        p.dtype == mx.float32 for p in flat.values()
    )
    return {k: v for k, v in flat.items() if "codebook" in k}


def merge_to_safetensors(model, source, dest):
    dest.mkdir()
    stock = mx.load(str(Path(source) / "model.safetensors"))
    actual = dict(tree_flatten(model.parameters()))
    merged = {k: actual[k].astype(mx.bfloat16) for k in stock if k in actual}
    for parent, name, key in projections(model):
        merged[key + ".weight"] = getattr(parent, name).merged()
    assert set(merged) == set(stock) and len(merged) == 81
    assert all(
        t.shape == stock[k].shape and t.dtype == mx.bfloat16 for k, t in merged.items()
    )
    mx.save_safetensors(str(dest / "model.safetensors"), merged)
    shutil.copyfile(Path(source) / "config.json", dest / "config.json")
    return load_dflash(str(dest), quantize=False)[0]


def sparse_lookup(cs, top_ids, top_probs, vocab):
    exact = cs[..., None] == top_ids[..., None, :]
    mass = mx.sum(exact * top_probs[..., None, :], axis=-1)
    tail = mx.maximum(1e-12, 1.0 - top_probs.sum(axis=-1, keepdims=True)) / (
        vocab - top_ids.shape[-1]
    )
    return mx.where(exact.any(axis=-1), mass, tail)


def batch_loss(model, ex, head, vocab):
    o = batch_forward(
        model,
        ex["embedded"],
        ex["context"],
        ex["positions"],
        ex["anchors"],
        head,
        vocab,
    )
    y = ex["y"]
    unary = softcap(o["unary"])
    logp = nn.log_softmax(unary, axis=-1)
    ce = -mx.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    probs = ex["top_probs"].astype(mx.float32)
    teacher = probs / probs.sum(axis=-1, keepdims=True)
    kl = (
        teacher
        * (
            mx.log(mx.maximum(teacher, 1e-38))
            - mx.take_along_axis(logp, ex["top_ids"], axis=-1)
        )
    ).sum(axis=-1)
    cs = o["candidates"]
    present = mx.any(cs == y[..., None], axis=-1, keepdims=True)
    lowest = mx.argmin(
        mx.take_along_axis(mx.stop_gradient(unary), cs, axis=-1), axis=-1, keepdims=True
    )
    cs = mx.where((~present) & (mx.arange(K) == lowest), y[..., None], cs)
    rank = mx.argmax(cs == y[..., None], axis=-1)
    prev = mx.concatenate([mx.zeros_like(rank[:, :1]), rank[:, :-1]], axis=1)
    scores = batch_transition(model, cs, o["unary"], o["hidden"], ex["anchors"])
    scores = mx.take_along_axis(scores, prev[..., None, None], axis=-2)[:, :, 0]
    tq = sparse_lookup(cs, ex["top_ids"], probs, vocab)
    tq = tq / tq.sum(axis=-1, keepdims=True)
    sq = nn.log_softmax(scores, axis=-1)
    tr_kl = (tq * (mx.log(mx.maximum(tq, 1e-38)) - sq)).sum(axis=-1)
    tr_ce = -mx.take_along_axis(sq, rank[..., None], axis=-1)[..., 0]
    w = mx.exp(-mx.arange(SLOTS).astype(mx.float32) / 3.0)
    return ((ce + kl + tr_ce + tr_kl) * w).sum(axis=-1).mean() / w.sum()


def loss_one(model, ex, head, vocab):
    batch = {k: ex[k][None] for k in ("y", "top_probs", "top_ids", "y_prob")}
    batch.update(
        embedded=ex["embedded"],
        context=ex["context"],
        positions=[ex["t"]],
        anchors=mx.array([ex["anchor"]]),
    )
    return batch_loss(model, batch, head, vocab)


def regularizer(model, initial):
    return sum(
        mx.mean(
            mx.square(
                getattr(model.candidate_selector, k.split(".")[-1]).astype(mx.float32)
                - v.astype(mx.float32)
            )
        )
        for k, v in initial.items()
    )


def optimizer():
    return optim.MultiOptimizer(
        [optim.Adam(learning_rate=1e-5), optim.Adam(learning_rate=1e-4)],
        [lambda key, v: "codebook" in key],
    )


def diffs(actual, expected):
    return float(
        mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item()
    )


def parity_scores(a, b):
    # Align both selector axes by token ID. Unordered top-K may give different index orders.
    ca, cb = (v["candidates"] for v in (a, b))

    def ordered(scores, cs):
        ix = mx.argsort(cs, axis=-1)
        pi = mx.concatenate([mx.arange(K)[None], ix[:-1]])
        return mx.take_along_axis(
            mx.take_along_axis(scores, pi[:, :, None], axis=1), ix[:, None, :], axis=2
        )

    same = mx.all(mx.sort(ca, axis=-1) == mx.sort(cb, axis=-1), axis=-1)
    return dict(
        hidden_max_abs=diffs(a["hidden"], b["hidden"]),
        score_max_abs=diffs(ordered(a["scores"], ca), ordered(b["scores"], cb))
        if mx.all(same).item()
        else None,
        matched_top16_slots=int(same.sum().item()),
        slots=SLOTS,
        greedy_matches=int((a["walk"] == b["walk"]).sum().item()),
    )
