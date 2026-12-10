"""Collect verified target continuations and save their sparse teacher distributions."""

from collections import Counter
import json
from pathlib import Path
import sys
import time

from benchmark import stack, mx, dflash_generate, TARGETS
from distill import TAPS, MASK, topk_ids
from host import save
from seal_cache import header
from mlx_dspark.inkling_kernels import dense_head


def store_arrays(path, arrays, metadata):
    partial = path.with_name(path.stem + ".partial.safetensors")
    mx.save_safetensors(str(partial), arrays, {"record": json.dumps(metadata)})
    partial.replace(path)


def rollout(target, tok, draft, row, followup):
    visible = row["channel"] == "visible"
    text = tok.apply_chat_template(
        [dict(role="user", content=row["prompt"])],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none" if visible else "high",
    )
    opener = "<|message_model|><|content_text|>" if visible else ""
    ids = list(tok.encode(text + opener))
    spans = []
    generated = 0
    while generated < 300:
        start = len(ids)
        res = dflash_generate(
            target,
            tok,
            draft,
            prompt_ids=ids,
            max_new_tokens=row["budget"] - generated,
            temperature=row["temperature"],
            seed=row["seed"] + len(spans),
            top_k=0,
            top_p=1.0,
            max_draft_tokens=7,
            tree=0,
            lookup_drafts=False,
        )
        assert res.token_ids and res.num_tokens == len(res.token_ids)
        ids.extend(res.token_ids)
        spans.append((start, len(ids)))
        generated += res.num_tokens
        if generated >= 300:
            break
        assert res.finish_reason == "stop" and len(spans) < 12
        # Complete the chat-template turn if the model stops on a different EOS.
        end = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
        close = [] if ids[-1] == end else [end]
        ids.extend(
            close
            + tok.encode(
                "<|message_user|><|content_text|>"
                + followup
                + "<|end_message|>"
                + opener,
                add_special_tokens=False,
            )
        )
    thinking_id = tok.convert_tokens_to_ids("<|content_thinking|>")
    return ids, dict(
        generated=generated,
        spans=spans,
        thinking_seen=any(thinking_id in ids[a:b] for a, b in spans),
    )


def collect(run, key):
    mx.set_cache_limit(1 << 30)
    assert json.loads((run / "parity_check.json").read_text())["status"] == "passed"
    assert json.loads((run / "batch_parity.json").read_text())["passed"]
    manifest = json.loads((run / "corpus_manifest.json").read_text())
    rows = [r for r in manifest["rows"] if r["target"] == key]
    dest = run / "teacher_cache"
    dest.mkdir(exist_ok=True)
    target, tok, draft = stack(run, key, "stock")
    lm = dense_head(target.model.language_model)
    vocab = draft.vocab_out
    head_file = dest / f"lm_head-{key}.safetensors"
    if not head_file.exists():
        store_arrays(
            head_file,
            dict(
                weight=lm.weight,
                scales=lm.scales,
                biases=lm.biases,
                mask_embedding=draft.embed_tokens(mx.array([[MASK]]))[0, 0],
            ),
            dict(
                bits=lm.bits,
                group_size=lm.group_size,
                vocab=vocab,
                revision=TARGETS[key][1],
            ),
        )
    receipts = []
    for row in rows:
        path = dest / (row["id"] + ".safetensors")
        if path.is_file():
            rec, _ = header(path)
            assert rec["row"] == row
            receipts.append(rec)
            continue
        begin = time.time()
        ids, rec = rollout(target, tok, draft, row, manifest["followup"][row["split"]])
        tokens = mx.array(ids, mx.int32)
        # Row i predicts tokens[i+1]. Every saved probability has an observed successor.
        logits, fused = target.prefill(
            tokens[None, :-1],
            target.make_cache(),
            TAPS,
            want_logits=True,
            head_last_row=False,
        )
        n = len(ids) - 1
        assert logits.shape == (1, n, vocab) and fused.shape == (1, n, 9216)
        topids, probs, yp = [], [], []
        for start in range(0, n, 32):
            z = logits[0, start : start + 32].astype(mx.float32)
            p = mx.softmax(z, axis=-1, precise=True)
            ix = topk_ids(z, 64)
            topids.append(ix)
            probs.append(mx.take_along_axis(p, ix, axis=-1))
            yp.append(
                mx.take_along_axis(
                    p, tokens[start + 1 : start + 1 + len(z), None], axis=-1
                )[:, 0]
            )
        arrays = dict(
            tokens=tokens,
            fused_hidden=fused[0].astype(mx.bfloat16),
            embedded=draft.embed_tokens(tokens[None, :-1])[0].astype(mx.bfloat16),
            top_ids=mx.concatenate(topids),
            top_probs=mx.concatenate(probs),
            y_prob=mx.concatenate(yp),
        )
        mx.eval(arrays)
        assert arrays["top_ids"].dtype == mx.int32
        assert (
            mx.all(mx.isfinite(arrays["fused_hidden"])).item()
            and mx.all(mx.isfinite(arrays["embedded"])).item()
        )
        assert (
            mx.all(mx.isfinite(arrays["top_probs"])).item()
            and mx.all(mx.isfinite(arrays["y_prob"])).item()
        )
        assert mx.max(arrays["top_probs"].sum(axis=-1)).item() < 1.00001
        rec.update(
            row=row,
            n=n,
            seconds=time.time() - begin,
            vocab=vocab,
            active_gib=mx.get_active_memory() / 2**30,
            cache_gib=mx.get_cache_memory() / 2**30,
        )
        store_arrays(path, arrays, rec)
        receipts.append(rec)
        print(
            row["id"],
            key,
            len(receipts),
            "/",
            len(rows),
            "generated",
            rec["generated"],
            "seconds",
            round(rec["seconds"], 2),
            flush=True,
        )
        del arrays, topids, probs, yp, logits, fused, p, z
    assert len(receipts) == len(rows)
    save(
        run / f"teacher-{key}.json",
        dict(
            rows=receipts,
            counts=dict(Counter(r["row"]["split"] for r in receipts)),
            tokens=sum(r["generated"] for r in receipts),
            head=str(head_file),
            vocab=vocab,
        ),
    )


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2])
