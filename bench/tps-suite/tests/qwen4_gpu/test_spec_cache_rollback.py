"""Compare a four-layer real-weight prefix against single-token decode."""

import json
from pathlib import Path

import mlx.core as mx
import pytest

from tps_suite.qwen4.spec_cache import ChainTransaction, fork_cache as copy_cache
from tps_suite.qwen4.spec_loop import flush_state
from tps_suite.qwen4.taps import intercept
from test_compat_loader import real_target


@pytest.fixture(scope="module")
def first_four():
    target = real_target()
    layers = target.model.layers
    assert sum(layer.layer_type == "full_attention" for layer in layers) == 10
    assert sum(layer.layer_type == "linear_attention" for layer in layers) == 30
    target.model.layers = layers[:4]
    try:
        yield target
    finally:
        target.model.layers = layers


def ids(start, n):
    return mx.array([[(i * 997 + 101) % 248044 for i in range(start, start + n)]])


@pytest.fixture(scope="module")
def boundary_cache(first_four):
    cache = first_four.make_cache()
    for start in range(0, 2047, 256):
        mx.eval(first_four.model(ids(start, min(256, 2047 - start)), cache))
        flush_state(cache)
    return cache


def _rel_delta(a, b):
    assert a.shape == b.shape
    delta = a.astype(mx.float32) - b.astype(mx.float32)
    ref = b.astype(mx.float32)
    rms = mx.sqrt((delta * delta).mean()) / mx.maximum(
        mx.sqrt((ref * ref).mean()), 1e-6
    )
    peak = mx.max(mx.abs(delta)) / mx.maximum(mx.max(mx.abs(ref)), 1e-6)
    return rms.item(), peak.item()


def compare_float(a, b, label, rms_tol=0.025, peak_tol=0.075):
    rms, peak = _rel_delta(a, b)
    assert rms <= rms_tol and peak <= peak_tol, f"{label}: rms={rms:.6f} peak={peak:.6f}"


def _assert_caches_equal(left, right):
    for observed, wanted in zip(left, right, strict=True):
        if hasattr(observed, "caches"):
            for a, b in zip(observed.caches, wanted.caches, strict=True):
                assert a.offset == b.offset, "qsa"
                assert all(
                    mx.array_equal(x, y).item()
                    for x, y in zip(
                        a.keys_and_values(), b.keys_and_values(), strict=True
                    )
                ), "qsa"
        else:
            for slot, (a, b) in enumerate(
                zip(observed.cache, wanted.cache, strict=True)
            ):
                assert mx.array_equal(a, b).item(), "gdn" if slot < 2 else "ple"


def compare_cache(actual, ref, kind=None, rms_tol=0.025, peak_tol=0.075):
    for a, b in zip(actual, ref, strict=True):
        if hasattr(a, "caches"):
            if kind not in (None, "qsa"):
                continue
            for ak, bk in zip(a.caches, b.caches, strict=True):
                assert ak.offset == bk.offset, "qsa"
                for av, bv in zip(
                    ak.keys_and_values(), bk.keys_and_values(), strict=True
                ):
                    compare_float(av, bv, "qsa", rms_tol=rms_tol, peak_tol=peak_tol)
        else:
            assert a[0].shape == (1, 3, 8192)
            assert a[1].shape == (1, 32, 128, 128) and a[1].dtype == mx.float32
            if kind in (None, "gdn"):
                compare_float(a[0], b[0], "gdn", rms_tol=rms_tol, peak_tol=peak_tol)
                compare_float(a[1], b[1], "gdn", rms_tol=rms_tol, peak_tol=peak_tol)
            if len(a.cache) == 4 and kind in (None, "ple"):
                assert a[2].shape == (1, 9, 8192) and a[3].shape == (1, 2)
                assert mx.array_equal(a[3], b[3]).item(), "ple"
                compare_float(a[2], b[2], "ple", rms_tol=rms_tol, peak_tol=peak_tol)


def verify_round(
    target,
    cache,
    ref,
    tokens,
    keep,
    fault=None,
    kind=None,
    clean=None,
    rms_tol=0.025,
    peak_tol=0.075,
):
    expected = copy_cache(target, cache)
    with ChainTransaction(target, cache, tokens.shape[1]) as txn:
        h = target.model(tokens, cache)
    # Use exactly the verified layer inputs here. This check must be bit exact.
    for i, (layer, state) in enumerate(zip(target.layers, expected, strict=True)):
        if hasattr(state, "caches"):
            for dst, src in zip(state.caches, cache[i].caches, strict=True):
                dst.offset += keep
                dst.keys, dst.values = (
                    mx.array(a[:, :, : dst.offset]) for a in src.keys_and_values()
                )
        else:
            if layer.ple is not None:
                _, (incoming, ids_in, _), _ = txn.inputs[i, "ple"]
                layer.ple(incoming[:, :keep], ids_in[:, :keep], state)
            _, (incoming, _, _), _ = txn.inputs[i, "linear_attn"]
            layer.linear_attn(incoming[:, :keep], None, state)
    txn.commit(keep, **({fault: True} if fault else {}))
    # QSA and PLE ngram token history are bit-exact; state-only GDN/PLE conv slicing matches full replay to BF16 qmm-vs-qmv ULP.
    for observed, wanted in zip(cache, expected, strict=True):
        if hasattr(observed, "caches"):
            if kind in (None, "qsa"):
                for a, b in zip(observed.caches, wanted.caches, strict=True):
                    assert a.offset == b.offset, "qsa"
                    assert all(
                        mx.array_equal(x, y).item()
                        for x, y in zip(
                            a.keys_and_values(), b.keys_and_values(), strict=True
                        )
                    ), "qsa"
        elif len(observed.cache) == 4 and kind in (None, "ple"):
            assert mx.array_equal(observed[3], wanted[3]).item(), "ple"
    compare_cache(cache, expected, kind, rms_tol=0.01, peak_tol=0.03)
    # Single-token reference validates KV, indexer, GDN, and PLE cache equivalence.
    ref_h = mx.concatenate(
        [target.model(tokens[:, j : j + 1], ref) for j in range(keep)], axis=1
    )
    compare_cache(cache, ref, kind, rms_tol=rms_tol, peak_tol=peak_tol)
    assert h[:, :keep].shape == ref_h.shape and mx.all(mx.isfinite(h[:, :keep])).item(), "hidden"
    if clean is not None:
        if keep == tokens.shape[1]:
            clean_h = target.model(tokens, clean)
            mx.eval(h, clean_h)
            assert mx.array_equal(h, clean_h).item(), "hidden"
            _assert_caches_equal(cache, clean)
        else:
            clean[:] = copy_cache(target, cache)
    assert mx.array_equal(cache[1][3][:, -1], tokens[:, keep - 1] ^ 248044).item()


@pytest.mark.parametrize("offset", (2047, 2048, 2049))
@pytest.mark.parametrize("keep", range(1, 9))
def test_prefix_and_two_subsequent_rounds(first_four, boundary_cache, offset, keep):
    base = copy_cache(first_four, boundary_cache)
    for pos in range(2047, offset):
        mx.eval(first_four.model(ids(pos, 1), base))
    actual = copy_cache(first_four, base)
    ref = copy_cache(first_four, base)
    clean = copy_cache(first_four, base)
    for round_no, accepted in enumerate((keep, 8, 8)):
        # After a rejection, use a different continuation from the discarded suffix.
        tokens = ids(offset + round_no * 200, 8)
        verify_round(
            first_four, actual, ref, tokens, accepted, clean=clean, rms_tol=0.05
        )
        offset += accepted


def _selected_key_set(selection, total_kv, q_idx):
    if selection is None:
        return set(range(total_kv))
    tok, valid = selection
    return {
        int(t)
        for t, ok in zip(tok[0, q_idx].tolist(), valid[0, q_idx].tolist(), strict=True)
        if ok
    }


def test_sparse_attention_fused_matches_masked_and_s1(first_four, boundary_cache):
    base2064 = copy_cache(first_four, boundary_cache)
    mx.eval(first_four.model(ids(2047, 1), base2064))
    mx.eval(first_four.model(ids(2048, 8), base2064))
    mx.eval(first_four.model(ids(2256, 8), base2064))
    tokens = ids(2464, 8)

    captured = {}

    def capture_sa(fn):
        def call(x, mask=None, cache=None):
            captured["x"] = mx.array(x)
            captured["mask"] = mask
            mx.eval(captured["x"])
            return fn(x, mask, cache)

        return call

    with intercept(first_four.layers[3], "self_attn", capture_sa):
        mx.eval(first_four.model(tokens, copy_cache(first_four, base2064)))

    x_attn, mask_attn = captured["x"], captured["mask"]
    attn3 = first_four.layers[3].self_attn
    orig_fused = attn3.sparse_prefill_fused
    orig_min_ctx = attn3.sparse_prefill_min_context
    try:
        attn3.sparse_prefill_fused = True
        attn3.sparse_prefill_min_context = 0
        out_fused = attn3(x_attn, mask=mask_attn, cache=copy_cache(first_four, base2064)[3])

        attn3.sparse_prefill_fused = False
        attn3.sparse_prefill_min_context = 999999
        out_masked = attn3(x_attn, mask=mask_attn, cache=copy_cache(first_four, base2064)[3])

        attn3.sparse_prefill_fused = orig_fused
        attn3.sparse_prefill_min_context = orig_min_ctx
        c_s1 = copy_cache(first_four, base2064)
        out_s1 = mx.concatenate(
            [attn3(x_attn[:, j : j + 1], mask=None, cache=c_s1[3]) for j in range(8)],
            axis=1,
        )
        mx.eval(out_fused, out_masked, out_s1)
    finally:
        attn3.sparse_prefill_fused = orig_fused
        attn3.sparse_prefill_min_context = orig_min_ctx

    rms_s1, peak_s1 = _rel_delta(out_fused, out_s1)
    assert rms_s1 <= 0.01 and peak_s1 <= 0.02, f"fused vs s1: {rms_s1}, {peak_s1}"
    rms_mask, peak_mask = _rel_delta(out_fused, out_masked)
    assert rms_mask <= 0.01 and peak_mask <= 0.03, f"fused vs masked: {rms_mask}, {peak_mask}"

    for state in (base2064, boundary_cache):
        off = state[3].caches[1].offset
        idx8 = attn3.indexer(x_attn, copy_cache(first_four, state)[3].caches[1])
        c_idx1 = copy_cache(first_four, state)[3].caches[1]
        for j in range(8):
            idx1_j = attn3.indexer(x_attn[:, j : j + 1], c_idx1)
            assert _selected_key_set(idx8, off + 8, j) == _selected_key_set(
                idx1_j, off + j + 1, 0
            )


def test_real_corpus_rollback_and_cache_parity(first_four):
    corpus_path = Path(__file__).resolve().parents[2] / "manifests/kl_corpus_qwen4.json"
    corpus = json.loads(corpus_path.read_text())
    seq = mx.array([corpus["sequences"][1]["token_ids"]])
    base = first_four.make_cache()
    for start in range(0, 2048, 256):
        mx.eval(first_four.model(seq[:, start : start + 256], base))
        flush_state(base)
    actual = copy_cache(first_four, base)
    ref = copy_cache(first_four, base)
    clean = copy_cache(first_four, base)
    verify_round(first_four, actual, ref, seq[:, 2048:2056], 4, clean=clean)
    verify_round(first_four, actual, ref, seq[:, 2052:2060], 8, clean=clean)
    verify_round(first_four, actual, ref, seq[:, 2060:2068], 8, clean=clean)
