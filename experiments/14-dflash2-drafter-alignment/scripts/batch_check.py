"""Compare a batch of eight teacher-forced blocks with eight independent live calls."""

import sys
from pathlib import Path
from parity import SAMPLES, check_parity, reference
from benchmark import TARGETS, DRAFT, e12, snapshot, mx, load_target, load_dflash
from distill import (
    forward,
    diffs,
    TAPS,
    MASK,
    attach,
    batch_forward,
    parity_scores,
    walk_greedy,
    frozen_head,
)
from host import save
from mlx_dspark.inkling_kernels import dense_head


def check(run):
    target, tok = load_target(
        snapshot(*TARGETS["base"]), require_tap=True, kv_bits=0, target_bits=0
    )
    source = snapshot(DRAFT, e12.DRAFTER)
    stock, _ = load_dflash(source, quantize=False)
    stock.bind(target.model)
    train, _ = load_dflash(source, quantize=False)
    train.share_block_window(stock.layers[0].self_attn.block_window)
    attach(train)
    body = " ".join(p + " " + a for p, a in SAMPLES)
    ids = tok.encode(body * 3)
    positions = [13, 19, 35, 56, 87, 108, 160, 254]
    _, fused = target.prefill(
        mx.array([ids]), target.make_cache(), TAPS, want_logits=False
    )
    anchors = mx.array([ids[t] for t in positions])
    blocks = mx.concatenate([anchors[:, None], mx.full((8, 7), MASK)], axis=-1)
    out = batch_forward(
        train,
        stock.embed_tokens(blocks),
        fused.astype(mx.bfloat16),
        positions,
        anchors,
        frozen_head(dense_head(target.model.language_model)),
        stock.vocab_out,
    )
    h_all = train.hidden_norm(train.fc(fused[:, : max(positions)].astype(mx.bfloat16)))
    attention = train.layers[0].self_attn
    k_all, v_all = attention._kv(h_all, train.rope, 0)
    for t in positions:
        h_one = train.hidden_norm(train.fc(fused[:, :t].astype(mx.bfloat16)))
        k_one, v_one = attention._kv(h_one, train.rope, 0)
        print(
            "prefix",
            t,
            [
                diffs(h_all[:, :t], h_one),
                diffs(k_all[:, :, :t], k_one),
                diffs(v_all[:, :, :t], v_one),
            ],
            flush=True,
        )
    rows = []
    for i, t in enumerate(positions):
        actual = {k: v[i] for k, v in out.items()}
        actual["walk"] = walk_greedy(actual["scores"], actual["candidates"])
        live = reference(stock, blocks[i : i + 1], fused[:, :t], ids[t])
        single = forward(
            train,
            stock.embed_tokens(blocks[i : i + 1]),
            fused[:, :t].astype(mx.bfloat16),
            ids[t],
            frozen_head(dense_head(target.model.language_model)),
            stock.vocab_out,
        )
        rows.append(
            parity_scores(actual, live)
            | {"single_hidden_diff": diffs(single["hidden"], live["hidden"])}
        )
    save(
        run / "batch_parity.json",
        dict(positions=positions, rows=rows, passed=all(map(check_parity, rows))),
    )
    print(rows, flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
