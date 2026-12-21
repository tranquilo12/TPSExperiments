"""Metal entry checks for the two pinned checkpoints."""

from functools import cache
import json
from pathlib import Path
import struct

import mlx.core as mx
import pytest

from tps_suite.qwen4.compat import (
    DRAFTS,
    EOS_IDS,
    MASK_ID,
    TARGET,
    VOCAB_SIZE,
    load_drafter,
    load_target,
)
from tps_suite.qwen4.sampling import RandomStream
from tps_suite.workers.qwen4_worker import Qwen4Worker


@cache
def real_target():
    return load_target()


@pytest.mark.parametrize("precision, count", [("bf16", 81), ("8bit", 175)])
def test_load_and_draft_real_checkpoints(precision, count):
    target = real_target()
    path = DRAFTS[precision]
    with (path / "model.safetensors").open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    header.pop("__metadata__", None)
    assert len(header) == count
    draft = load_drafter(path, target)
    assert draft.embed_tokens is target.model.embed_tokens
    assert draft.lm_head is target.lm_head
    assert draft.mask_token == MASK_ID
    assert (
        tuple(
            json.loads((TARGET / "generation_config.json").read_text())["eos_token_id"]
        )
        == EOS_IDS
    )
    assert draft.candidate_selector.successor_codebook.shape == (VOCAB_SIZE, 256)
    assert draft.candidate_selector.predecessor_codebook.dtype == mx.bfloat16
    scales = {p for p, _ in draft.named_modules() if p + ".scales" in header}
    assert scales == {
        p
        for p, module in draft.named_modules()
        if not p.startswith(("embed_tokens", "lm_head")) and hasattr(module, "scales")
    }
    ctx = draft.extend_context(None, mx.zeros((1, 3, 10240), mx.bfloat16), 3)

    def hidden(ids):
        h = draft.embed_tokens(mx.array([ids]))
        for layer, kv in zip(draft.layers, ctx, strict=True):
            h = layer(h, draft.rope, kv, 3)
        return draft.norm(h)

    before = hidden([42] + [MASK_ID] * 7)
    changed = hidden([42] + [MASK_ID] * 6 + [17])
    assert mx.array_equal(before[:, :-1], changed[:, :-1]).item()
    assert not mx.array_equal(before[:, -1], changed[:, -1]).item()
    for width in range(2, 9):
        ids, candidates, q = draft(
            mx.array(42),
            width,
            ctx,
            3,
            rng=RandomStream(42),
            temperature=1,
            top_p=0.95,
            top_k=20,
        )
        assert ids.shape == (width - 1,) and candidates.shape == q.shape == (
            width - 1,
            16,
        )
        assert mx.all((ids >= 0) & (ids < VOCAB_SIZE)).item()
        assert mx.allclose(q.sum(axis=-1), mx.ones(width - 1)).item()


def test_worker_p0_p1_smoke():
    corpus = json.loads(
        (Path(__file__).resolve().parents[2] / "manifests/kl_corpus_qwen4.json").read_text()
    )
    seq = corpus["sequences"][1]["token_ids"]
    worker = Qwen4Worker()
    worker.target = real_target()
    worker.model_dir = TARGET
    worker.draft = load_drafter(DRAFTS["bf16"], worker.target)
    worker.precision = "bf16"
    worker.reset()
    try:
        prof_512_m1 = worker.profile_components(
            tokens=seq[512:513], prefix=seq[:512], repeats=3
        )
        print("prof_512_m1:", prof_512_m1)
        prof_512 = worker.profile_components(
            tokens=seq[512:520], prefix=seq[:512], repeats=3
        )
        print("prof_512:", prof_512)
        prof_4k = worker.profile_components(
            tokens=seq[4080:4088], prefix=seq[:4080], repeats=3
        )
        print("prof_4k:", prof_4k)
        assert "routed_moe" in prof_512["component_ms"]
        assert prof_512_m1["step_ms"] > 0 and prof_512["step_ms"] > 0 and prof_4k["step_ms"] > 0
        assert prof_512_m1["reconciled"] is True
        assert prof_512["reconciled"] is True
        assert prof_4k["reconciled"] is True

        union = worker.collect_expert_union(tokens=seq[16:24], prefix=seq[:16])
        assert len(union["by_layer"]) == 40 and union["mean_union"] > 0

        taps = worker.rank_taps(tokens=seq[:16], m=4, max_tokens=8)
        assert set(taps) == {"A", "E", "B", "C", "D", "wrong"}
        assert all(v["e"] >= 1.0 for v in taps.values())
    finally:
        worker.reset()
