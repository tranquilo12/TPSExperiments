"""Fast GPU smoke checks for Experiment 17 speculative paths, FR-Spec, D-Cut, and prefix reuse."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tps_suite.core.quality import StreamedKLAccumulator
from tps_suite.qwen4.compat import DRAFTS, TARGET, load_drafter
from tps_suite.qwen4.dcut import DynamicCut
from tps_suite.qwen4.frspec import Shortlist
from tps_suite.qwen4.sampling import RandomStream
from tps_suite.qwen4.spec_cache import ChainTransaction
from tps_suite.qwen4.spec_loop import flush_state
from tps_suite.qwen4.taps import TapCapture
from tps_suite.workers.qwen4_worker import Qwen4Worker
from test_compat_loader import real_target

MANIFEST_CORPUS = (
    Path(__file__).resolve().parents[2] / "manifests/kl_corpus_qwen4.json"
)


def _new_worker(precision="bf16"):
    worker = Qwen4Worker()
    worker.target = real_target()
    worker.model_dir = TARGET
    worker.precision = precision
    worker.draft = load_drafter(DRAFTS[precision], worker.target)
    worker._drafters[precision] = worker.draft
    worker.reset()
    return worker


def test_dcut_controller():
    ctrl = DynamicCut(8)
    for _ in range(7):
        ctrl.observe(2)
    assert 2 <= ctrl.width <= 4
    assert ctrl.observe(2) == 8


def test_frspec_shortlist_parity():
    target = real_target()
    draft = load_drafter(DRAFTS["8bit"], target)
    shortlist = Shortlist(TARGET / "tokenizer.json", draft, size=65536)
    assert shortlist.ids.shape == (65536,)

    ctx = draft.extend_context(None, mx.zeros((1, 4, 10240), mx.bfloat16), 4)
    hidden = draft.norm(draft.embed_tokens(mx.array([[42, 17, 99, 123]])))
    sub_logits = shortlist.project(hidden).astype(mx.float32)
    full_logits = draft.lm_head(hidden).astype(mx.float32)[..., shortlist.ids]
    mx.eval(sub_logits, full_logits)

    diff = sub_logits - full_logits
    rms = mx.sqrt((diff * diff).mean()) / mx.maximum(
        mx.sqrt((full_logits * full_logits).mean()), 1e-6
    )
    max_abs = mx.max(mx.abs(diff)).item()
    assert rms.item() <= 0.01 and max_abs <= 0.15, (rms.item(), max_abs)

    ids, candidates, q = draft(
        mx.array(42),
        6,
        ctx,
        4,
        rng=RandomStream(42),
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        shortlist=shortlist,
    )
    mx.eval(ids, candidates, q)
    assert ids.shape == (5,) and candidates.shape == q.shape == (5, 16)
    assert mx.all((ids >= 0) & (ids < target.args.text.vocab_size)).item()
    assert mx.allclose(q.sum(axis=-1), mx.ones(5)).item()


def test_generate_spec_and_prefix_reuse_bit_exact():
    corpus = json.loads(MANIFEST_CORPUS.read_text())
    prompt_64 = corpus["sequences"][0]["token_ids"][:64]
    prompt_2060 = corpus["sequences"][1]["token_ids"][:2060]
    worker = _new_worker("bf16")
    try:
        stock_no_reuse = worker.generate(
            prompt_64, stock=True, max_tokens=16, m=1, temperature=0.0, reuse_prefix=False
        )
        stock_reuse = worker.generate(
            prompt_64, stock=True, max_tokens=16, m=1, temperature=0.0, reuse_prefix=True
        )
        assert stock_reuse["prefix_reused"] is True
        assert stock_no_reuse["token_ids"] == stock_reuse["token_ids"]

        bf16_no_reuse = worker.generate(
            prompt_64,
            stock=False,
            drafter="bf16",
            frspec=False,
            max_tokens=16,
            m=4,
            temperature=0.0,
            reuse_prefix=False,
        )
        bf16_reuse = worker.generate(
            prompt_64,
            stock=False,
            drafter="bf16",
            frspec=False,
            max_tokens=16,
            m=4,
            temperature=0.0,
            reuse_prefix=True,
        )
        assert bf16_no_reuse["token_ids"] == bf16_reuse["token_ids"]
        assert bf16_reuse["rounds"]
        mean_verify_ms = sum(r["verify_ms"] for r in bf16_reuse["rounds"]) / len(
            bf16_reuse["rounds"]
        )
        mean_draft_ms = sum(r["draft_ms"] for r in bf16_reuse["rounds"]) / len(
            bf16_reuse["rounds"]
        )
        print(
            f"smoke bf16-m4: draft_ms={mean_draft_ms:.2f}, verify_ms={mean_verify_ms:.2f}"
        )
        assert mean_draft_ms > 0 and 0 < mean_verify_ms < 60.0

        fr_no_reuse = worker.generate(
            prompt_64,
            stock=False,
            drafter="8bit",
            frspec=True,
            max_tokens=16,
            m=4,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=42,
            reuse_prefix=False,
        )
        fr_reuse = worker.generate(
            prompt_64,
            stock=False,
            drafter="8bit",
            frspec=True,
            max_tokens=16,
            m=4,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=42,
            reuse_prefix=True,
        )
        assert fr_no_reuse["token_ids"] == fr_reuse["token_ids"]

        # Crossing the 2047-token sliding tap window must stay bit-exact on prefix reuse.
        win_no_reuse = worker.generate(
            prompt_2060,
            stock=False,
            drafter="bf16",
            frspec=False,
            max_tokens=12,
            m=4,
            temperature=0.0,
            reuse_prefix=False,
        )
        win_reuse = worker.generate(
            prompt_2060,
            stock=False,
            drafter="bf16",
            frspec=False,
            max_tokens=12,
            m=4,
            temperature=0.0,
            reuse_prefix=True,
        )
        assert win_no_reuse["token_ids"] == win_reuse["token_ids"]
    finally:
        worker._drafters.clear()
        worker._shortlists.clear()
        worker._clear_gen_prefix()
        worker.reset()


def test_tier2_512_stock8_and_spec_parity(tmp_path):
    corpus = json.loads(MANIFEST_CORPUS.read_text())
    seq512 = next(row for row in corpus["sequences"] if row["length"] == 512)
    tokens = seq512["token_ids"]
    labels = tokens[1:] + [seq512["lookahead_token_id"]]

    worker = Qwen4Worker()
    worker.target = real_target()
    worker.model_dir = TARGET
    try:
        # Stock M=1 reference logits.
        worker.draft = None
        worker.precision = None
        worker.reset()
        ref_chunks = []
        for pos in range(0, 512, 256):
            p = tmp_path / f"ref-{pos}.npy"
            worker.teacher_force_chunk(tokens[pos : pos + 256], output_path=str(p), m=1, reset=(pos == 0))
            ref_chunks.append(p)

        # Stock M=4 vs M=1 twin calibration.
        acc_s4 = StreamedKLAccumulator()
        s4_chunks = []
        for idx, pos in enumerate(range(0, 512, 256)):
            cp = tmp_path / f"s4-{pos}.npy"
            worker.teacher_force_chunk(tokens[pos : pos + 256], output_path=str(cp), m=4, reset=(pos == 0))
            s4_chunks.append(cp)
            acc_s4.update(
                np.load(ref_chunks[idx], mmap_mode="r"),
                np.load(cp, mmap_mode="r"),
                labels[pos : pos + 256],
            )
        res_s4 = acc_s4.result()
        print("smoke tier2 stock-4:", res_s4)
        assert abs(res_s4["rel_ppl_delta_pct"]) <= 1.0

        # Stock M=8 vs M=1 twin calibration.
        acc_s8 = StreamedKLAccumulator()
        for idx, pos in enumerate(range(0, 512, 256)):
            cp = tmp_path / f"s8-{pos}.npy"
            worker.teacher_force_chunk(tokens[pos : pos + 256], output_path=str(cp), m=8, reset=(pos == 0))
            acc_s8.update(
                np.load(ref_chunks[idx], mmap_mode="r"),
                np.load(cp, mmap_mode="r"),
                labels[pos : pos + 256],
            )
        res_s8 = acc_s8.result()
        print("smoke tier2 stock-8:", res_s8)
        assert abs(res_s8["rel_ppl_delta_pct"]) <= 1.0

        # TapCapture + ChainTransaction forced keep=4 vs stock-4 must be bit-exact (0 KL, 0 flips).
        worker.draft = load_drafter(DRAFTS["bf16"], worker.target)
        worker.precision = "bf16"
        worker.reset()
        acc_forced = StreamedKLAccumulator()
        with TapCapture(worker.target, ["A"]) as taps:
            for idx, pos in enumerate(range(0, 512, 256)):
                rows = []
                for blk_start in range(pos, pos + 256, 4):
                    block = mx.array([tokens[blk_start : blk_start + 4]])
                    with ChainTransaction(worker.target, worker.cache, 4) as txn:
                        logits = worker.target(block, worker.cache)[0]
                    txn.commit(4)
                    worker.commit_rows(taps, 4)
                    mx.eval(logits)
                    rows.append(np.asarray(logits.astype(mx.float32)))
                flush_state(worker.cache)
                acc_forced.update(
                    np.load(s4_chunks[idx], mmap_mode="r"),
                    np.concatenate(rows, axis=0),
                    labels[pos : pos + 256],
                )
        res_forced = acc_forced.result()
        print("smoke tier2 bf16-4 forced vs stock-4:", res_forced)
        assert res_forced["kl_mean"] == 0.0 and res_forced["top1_mismatches"] == 0

        # BF16 M=4 speculative teacher-force vs stock-1 calibrated against stock-4 twin.
        worker.reset()
        acc_spec = StreamedKLAccumulator()
        for idx, pos in enumerate(range(0, 512, 256)):
            cp = tmp_path / f"spec-{pos}.npy"
            worker.teacher_force_chunk(tokens[pos : pos + 256], output_path=str(cp), m=4, reset=(pos == 0))
            acc_spec.update(
                np.load(ref_chunks[idx], mmap_mode="r"),
                np.load(cp, mmap_mode="r"),
                labels[pos : pos + 256],
            )
        res_spec = acc_spec.result()
        print("smoke tier2 bf16-4:", res_spec)
        assert (
            res_spec["kl_mean"] <= res_s4["kl_mean"] + 0.005
            and res_spec["flips_margin_gt_050"] / 512 <= res_s4["flips_margin_gt_050"] / 512 + 0.005
            and abs(res_spec["rel_ppl_delta_pct"]) <= max(1.0, abs(res_s4["rel_ppl_delta_pct"]) + 0.5)
        )
    finally:
        worker.draft = None
        worker.precision = None
        worker._drafters.clear()
        worker.reset()
