"""Run the teacher-forcing and 50-step micro-overfit gates before creating the corpus."""

import json
import math
from pathlib import Path
from statistics import mean
import sys

from benchmark import TARGETS, DRAFT, e12, snapshot, mx, load_target, load_dflash
from host import save
from distill import (
    check_attention_gradient,
    TAPS,
    MASK,
    SLOTS,
    attach,
    forward,
    frozen_head,
    loss_one,
    merge_to_safetensors,
    optimizer,
    parity_scores,
    regularizer,
    diffs,
    walk_greedy,
    transition,
)
from mlx.utils import tree_flatten
from mlx_dspark.inkling_kernels import dense_head
import mlx.nn as nn

# Independent micro-training fixtures. These fixtures do not use test or validation content.
SAMPLES = [
    (
        "How do I dry a damp paintbrush?",
        "Blot the bristles on a soft cloth. Lay the brush flat where air can reach both sides.",
    ),
    (
        "Write a Python function that doubles each odd number.",
        "def double_odds(values):\n    return [2 * x for x in values if x % 2]\n",
    ),
    (
        "A parcel weighs seven kilograms. What do nine such parcels weigh?",
        "Nine groups of seven kilograms weigh sixty-three kilograms in total. Multiplication gives the same result.",
    ),
    (
        "Describe the sound of an empty platform at dawn.",
        "A sparrow calls from the clock. Far down the track, a loose sign knocks once against its post.",
    ),
]


def reference(draft, block, ctx, anchor):
    cs, scores, h = draft._lattice(block, ctx, draft.make_cache(), SLOTS, anchor)
    return dict(candidates=cs, scores=scores, hidden=h, walk=walk_greedy(scores, cs))


def group(key):
    if "lora_" in key:
        return (
            "fc." if key.startswith("fc.") else key.split(".")[3] + "."
        ) + key.split(".")[-1]
    if "_conv." in key:
        return ".".join(key.split(".")[2:4])
    return key.removeprefix("candidate_selector.")


def check_parity(rec):
    return (
        rec["hidden_max_abs"] <= 0.01
        and rec["score_max_abs"] is not None
        and rec["score_max_abs"] <= 0.01
        and rec["greedy_matches"] == rec["matched_top16_slots"] == SLOTS
    )


def collect(run, rec, target, tok, draft, head):
    examples = []
    for i, (prompt, answer) in enumerate(SAMPLES):
        text = tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        prefix = list(tok.encode(text + "<|message_model|><|content_text|>"))
        ids = prefix + tok.encode(answer, add_special_tokens=False)
        # logits at position t predict y_1 at t+1; context ends just before t.
        anchor_pos = len(prefix) + 1
        tokens = mx.array([ids])
        logits, fused = target.prefill(
            tokens, target.make_cache(), TAPS, want_logits=True, head_last_row=False
        )
        assert fused.shape == (1, len(ids), 9216)
        rec["live_fused_dtype"] = str(fused.dtype)
        for t in (len(prefix) - 1, anchor_pos):
            anchor = ids[t]
            block = mx.array([[anchor] + [MASK] * 7])
            emb = draft.embed_tokens(block)
            ctx = fused[:, :t].astype(mx.bfloat16)
            out = forward(draft, emb, ctx, anchor, head, draft.vocab_out)
            live = reference(draft, block, fused[:, :t], anchor)
            met = parity_scores(out, live)
            rec["anchors"].append(dict(sequence=i, t=t, **met))
            if t == anchor_pos:
                teacher_logits = logits[0, t : t + 7]
                top_ids = mx.argpartition(teacher_logits, kth=-64, axis=-1)[:, -64:]
                top_probs = mx.take_along_axis(
                    mx.softmax(teacher_logits.astype(mx.float32), axis=-1),
                    top_ids,
                    axis=-1,
                )
                ex = dict(
                    anchor=anchor,
                    t=t,
                    block=block,
                    context=ctx,
                    embedded=emb,
                    y_prob=mx.take_along_axis(
                        mx.softmax(teacher_logits.astype(mx.float32), axis=-1),
                        mx.array(ids[t + 1 : t + 8])[:, None],
                        axis=-1,
                    )[:, 0],
                    top_ids=top_ids,
                    top_probs=top_probs,
                    y=mx.array(ids[t + 1 : t + 8]),
                )
                assert ex["y"].shape == (7,)
                mx.eval(ex["embedded"], ctx, ex["y_prob"], top_ids, top_probs)
                examples.append(ex)
    # Exercise sliding-window truncation and absolute RoPE positions with real target rows.
    body = tok.encode(
        "At each bell the keeper records the water level and checks the gauge. ",
        add_special_tokens=False,
    )
    ids = (body * (2060 // len(body) + 1))[:2060]
    _, fused = target.prefill(
        mx.array([ids]), target.make_cache(), TAPS, want_logits=False
    )
    for t in (2040, 2047, 2053):
        anchor = ids[t]
        block = mx.array([[anchor] + [MASK] * 7])
        actual = forward(
            draft,
            draft.embed_tokens(block),
            fused[:, :t].astype(mx.bfloat16),
            anchor,
            head,
            draft.vocab_out,
        )
        met = parity_scores(actual, reference(draft, block, fused[:, :t], anchor))
        rec["anchors"].append(dict(sequence="window_boundary", t=t, **met))
    return examples


def run_gate(run, audit=False):
    baseline = json.loads((run / "baseline_dual_target.json").read_text())
    assert all(t["all"]["requests"] == 60 for t in baseline["targets"].values())
    path = run / ("parity_parameter_audit.json" if audit else "parity_check.json")
    rec = dict(
        stage=2,
        threshold=0.01,
        status="running",
        anchors=[],
        steps=[],
        merge=[],
        seed=1402,
        lora_rank=16,
        lora_alpha=32,
        lr=1e-4,
        codebook_lr=1e-5,
        gamma=3,
        loss_weights=dict(
            unary_ce=1, unary_kl=1, transition_ce=1, transition_kl=1, codebook_l2=0.1
        ),
        fit_gate="All 5-step mean losses decrease and the final loss is below the initial loss.",
    )
    save(path, rec)
    try:
        mx.random.seed(rec["seed"])
        rec["attention_gradient_max_abs"] = check_attention_gradient()
        assert max(rec["attention_gradient_max_abs"]) < 1e-4
        mx.random.seed(rec["seed"])
        target, tok = load_target(
            snapshot(*TARGETS["base"]), require_tap=True, kv_bits=0, target_bits=0
        )
        source = snapshot(DRAFT, e12.DRAFTER)
        draft, _ = load_dflash(source, quantize=False)
        draft.bind(target.model)
        assert draft.fc.weight.dtype == mx.bfloat16 and draft._softcap_after
        vocab = draft.vocab_out
        assert (
            list(draft.config.target_layer_ids) == TAPS
            and draft.config.mask_token_id == MASK
        )
        assert (
            draft.config.block_size == 8
            and draft.config.selector_rank == 256
            and draft.config.selector_top_k == 16
        )
        assert all(
            not layer.self_attn.block_causal and layer.self_attn.sliding_window == 2048
            for layer in draft.layers
        )
        qh = dense_head(target.model.language_model)
        head = frozen_head(qh)
        examples = collect(run, rec, target, tok, draft, head)
        rec["forward_pass"] = all(check_parity(a) for a in rec["anchors"])
        save(path, rec)
        if not rec["forward_pass"]:
            rec["status"] = "failed_forward"
            return
        # Train from cached target outputs. Only the frozen output projection remains attached.
        mask_window = draft.layers[0].self_attn.block_window
        del target, tok, draft
        draft, _ = load_dflash(source, quantize=False)
        draft.share_block_window(mask_window)
        initial = attach(draft)
        opt = optimizer()

        rec["trainable_dtype"] = "float32"

        def objective():
            return sum(loss_one(draft, ex, head, vocab) for ex in examples) / len(
                examples
            ) + 0.1 * regularizer(draft, initial)

        value_grad = nn.value_and_grad(draft, objective)
        norm_history = {}
        for step in range(1, 51):
            value, grad = value_grad()
            flat = dict(tree_flatten(grad))
            norms = {k: mx.linalg.norm(v.astype(mx.float32)) for k, v in flat.items()}
            mx.eval(value, norms)
            numeric = {k: v.item() for k, v in norms.items()}
            loss = float(value.item())
            if not math.isfinite(loss) or not all(
                math.isfinite(n) for n in numeric.values()
            ):
                rec.update(status="failed_nonfinite", failure_step=step)
                return
            for k, n in numeric.items():
                norm_history[k] = max(norm_history.get(k, 0), n)
            opt.update(draft, grad)
            mx.eval(draft.trainable_parameters(), opt.state)
            rec["steps"].append(
                dict(
                    step=step,
                    loss=loss,
                    group_grad_norms={
                        g: math.sqrt(
                            sum(n * n for k, n in numeric.items() if group(k) == g)
                        )
                        for g in sorted(set(map(group, flat)))
                    },
                )
            )
            save(path, rec)
        final_loss = float(objective().item())
        if not math.isfinite(final_loss):
            rec.update(
                status="failed_nonfinite",
                failure_step="after_50",
                final_loss=str(final_loss),
            )
            return
        rec["final_loss"] = final_loss
        rec["max_gradient_norm_by_tensor"] = norm_history
        rec["zero_gradient_tensors"] = [k for k, v in norm_history.items() if v == 0]
        rec["zero_gradient_groups"] = [
            g
            for g in sorted(set(map(group, norm_history)))
            if not any(n > 0 for k, n in norm_history.items() if group(k) == g)
        ]
        params = dict(tree_flatten(draft.trainable_parameters()))
        checks = {k: mx.all(mx.isfinite(w)) & mx.any(w != 0) for k, w in params.items()}
        mx.eval(checks)
        rec["finite_nonzero_master_tensors"] = {
            k: bool(v.item()) for k, v in checks.items()
        }
        assert len(checks) == 95 and all(rec["finite_nonzero_master_tensors"].values())
        losses = [r["loss"] for r in rec["steps"]]
        means = [mean(losses[k : k + 5]) for k in range(0, 50, 5)]
        rec.update(
            five_step_means=means,
            overfit_pass=(
                all(a > b for a, b in zip(means, means[1:]))
                and final_loss < losses[0]
                and math.isfinite(final_loss)
                and len(norm_history) == 95
                and not rec["zero_gradient_tensors"]
            ),
        )
        if not rec["overfit_pass"]:
            rec["status"] = "failed_overfit"
            return
        if audit:
            rec["status"] = "passed_parameter_audit"
            return
        destination = run / "micro_merged"
        merged = merge_to_safetensors(draft, source, destination)
        merged.share_block_window(mask_window)
        rec["merged_bf16_tensor_count"] = len(
            mx.load(str(destination / "model.safetensors"))
        )
        for i, ex in enumerate(examples):
            args = ex["embedded"], ex["context"], ex["anchor"], head, vocab
            a, b = forward(draft, *args), forward(merged, *args)
            met = parity_scores(a, b)
            shared = transition(
                merged, a["candidates"], b["unary"], b["hidden"], ex["anchor"]
            )
            met.update(
                unary_max_abs=diffs(a["unary"], b["unary"]),
                common_candidate_score_max_abs=diffs(a["scores"], shared),
            )
            rec["merge"].append(dict(sequence=i, **met))
        rec["merge_pass"] = all(
            check_parity(m)
            and max(m["unary_max_abs"], m["hidden_max_abs"], m["score_max_abs"]) == 0.0
            for m in rec["merge"]
        )
        rec["status"] = "passed" if rec["merge_pass"] else "failed_merge"
    except BaseException as exc:
        rec.update(status="error", error=repr(exc))
        raise
    finally:
        save(path, rec)
        print(rec["status"], flush=True)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    audit = sys.argv[2:] == ["audit"]
    run_gate(run, audit=audit)
    if audit:
        original = json.loads((run / "parity_check.json").read_text())
        repeated = json.loads((run / "parity_parameter_audit.json").read_text())
        assert repeated["status"] == "passed_parameter_audit"
        original["master_parameter_audit"] = dict(
            file="parity_parameter_audit.json",
            same_step_records=repeated["steps"] == original["steps"],
            finite_and_nonzero=sum(repeated["finite_nonzero_master_tensors"].values()),
        )
        save(run / "parity_check.json", original)
