"""Tier 1 kernel parity, rollback controls, and microbenchmarks for Exp 18 Turbo kernels."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from tps_suite.core.comparison import prompts
from tps_suite.core.quality import StreamedKLAccumulator
from tps_suite.qwen4.compat import DRAFTS, TARGET, EOS_IDS, load_drafter
from tps_suite.qwen4.frspec import Shortlist
from tps_suite.qwen4.kernels.drafter_fast import FastDFlash2Draft, grouped_conv_metal
from tps_suite.qwen4.kernels.gdn_qsa import (
    gdn_conv_silu_qknorm_metal,
    qsa_gate_sigmoid_metal,
    rms_norm_gated_sigmoid_metal,
)
from tps_suite.qwen4.kernels.hc import (
    gated_residual_fused,
    hc_inject_metal,
    hc_norm_metal,
)
from tps_suite.qwen4.kernels.moe import moe_route_union_metal, sparse_moe_fused
from tps_suite.qwen4.kernels.qmm8 import skinny_qmm_8bit
from tps_suite.qwen4.sampling import RandomStream, probabilities, verify_sample
from tps_suite.qwen4.spec_cache import fork_cache
from tps_suite.qwen4.spec_loop import choose, flush_state, verify_round
from tps_suite.qwen4.turbo_model import TurboTargetRunner
from test_compat_loader import real_target

MANIFESTS = Path(__file__).resolve().parents[2] / "manifests"


@pytest.fixture(scope="module")
def stack():
    target = real_target()
    turbo = TurboTargetRunner(target)
    bf16_draft = load_drafter(DRAFTS["bf16"], target)
    fast_draft = FastDFlash2Draft(bf16_draft)
    shortlist = Shortlist(TARGET / "tokenizer.json", bf16_draft, size=65536)
    return dict(
        target=target,
        turbo=turbo,
        draft=bf16_draft,
        fast_draft=fast_draft,
        shortlist=shortlist,
    )


def _err_stats(actual: mx.array, ref: mx.array) -> tuple[float, float, float]:
    d = (actual.astype(mx.float32) - ref.astype(mx.float32)).reshape(-1)
    r = ref.astype(mx.float32).reshape(-1)
    mx.eval(d, r)
    max_abs = float(mx.max(mx.abs(d)).item())
    denom = max(float(mx.sqrt((r * r).mean()).item()), 1e-6)
    rel_l2 = float(mx.sqrt((d * d).mean()).item()) / denom
    peak_rel = max_abs / max(float(mx.max(mx.abs(r)).item()), 1e-6)
    return max_abs, rel_l2, peak_rel


def _ref_6bit_dequant_rows(mod, expert_id: int) -> mx.array:
    return mx.dequantize(
        mod.weight[expert_id],
        mod.scales[expert_id],
        mod.biases[expert_id],
        group_size=64,
        bits=6,
        mode="affine",
    )


def test_6bit_dequant_and_moe_union_parity(stack):
    target = stack["target"]
    mlp = target.layers[0].mlp
    mx.random.seed(11)

    # Verify exact 6-bit dequantization parity via direct 6-bit matmul on 1 active expert.
    for proj_name, k_dim in (("gate_proj", 2048), ("down_proj", 512)):
        proj = getattr(mlp.switch_mlp, proj_name)
        x_probe = mx.random.normal((1, k_dim)).astype(mx.bfloat16) * 0.2
        e_id = 17
        w_deq = _ref_6bit_dequant_rows(proj, e_id).astype(mx.float32)
        ref = x_probe.astype(mx.float32) @ w_deq.T
        ref_mlx = mx.quantized_matmul(
            x_probe,
            proj.weight[e_id],
            proj.scales[e_id],
            proj.biases[e_id],
            transpose=True,
            group_size=64,
            bits=6,
            mode="affine",
        )
        max_abs, rel_l2, _ = _err_stats(ref_mlx, ref)
        assert max_abs <= 2e-2 and rel_l2 <= 5e-3, (proj_name, max_abs, rel_l2)

    sgu = stack["turbo"]._shared_gate_up[0]
    for s in (1, 4, 6, 8):
        x = mx.random.normal((1, s, 2048)).astype(mx.bfloat16) * 0.25
        logits = mlp.gate(x.astype(mx.float32))
        idx_ref = mx.argpartition(-logits, 7, axis=-1)[..., :8]
        w_ref = mx.softmax(mx.take_along_axis(logits, idx_ref, axis=-1), axis=-1)
        act_exp, act_mask, act_w, act_kslot = moe_route_union_metal(logits.reshape(s, 256))
        mx.eval(idx_ref, w_ref, act_exp, act_mask, act_w, act_kslot)

        # Reconstruct per-(s, k) weight/expert from union table and compare to reference top-8.
        exp_np = np.asarray(act_exp)
        mask_np = np.asarray(act_mask)
        w_np = np.asarray(act_w)
        kslot_np = np.asarray(act_kslot)
        ref_idx_np = np.asarray(idx_ref[0])
        ref_w_np = np.asarray(w_ref[0])
        recon_w = np.zeros((s, 8), dtype=np.float32)
        recon_e = np.full((s, 8), -1, dtype=np.int32)
        for u in range(len(exp_np)):
            if exp_np[u] < 0:
                continue
            for tok in range(s):
                if (mask_np[u] >> tok) & 1:
                    ks = int(kslot_np[u, tok])
                    recon_e[tok, ks] = int(exp_np[u])
                    recon_w[tok, ks] = float(w_np[u, tok])
        for tok in range(s):
            assert set(recon_e[tok].tolist()) == set(ref_idx_np[tok].tolist())
            ref_map = {int(e): float(w) for e, w in zip(ref_idx_np[tok], ref_w_np[tok])}
            got_map = {int(e): float(w) for e, w in zip(recon_e[tok], recon_w[tok])}
            max_w_err = max(abs(got_map[e] - ref_map[e]) for e in ref_map)
            assert max_w_err <= 1e-5, (s, tok, max_w_err)

        out_ref = mlp(x)
        out_fused = sparse_moe_fused(mlp, x, shared_gate_up=sgu)
        max_abs, rel_l2, _ = _err_stats(out_fused, out_ref)
        print(f"[Tier1 MoE S={s}] max_abs={max_abs:.5f} rel_l2={rel_l2:.5f}")
        assert max_abs <= 3e-2 and rel_l2 <= 5e-3, (s, max_abs, rel_l2)


def test_hc_and_qmm8_parity(stack):
    target = stack["target"]
    layer0 = target.layers[0]
    qsa_layer = target.layers[3]
    mx.random.seed(22)

    q_mod = qsa_layer.self_attn.o_proj
    for s in (1, 4, 6, 8):
        x4 = mx.random.normal((1, s, 4096)).astype(mx.bfloat16) * 0.25
        ref_q = q_mod(x4)
        got_q = skinny_qmm_8bit(x4, q_mod.weight, q_mod.scales, q_mod.biases)
        max_abs, rel_l2, _ = _err_stats(got_q, ref_q)
        print(f"[Tier1 qmm8 o_proj S={s}] max_abs={max_abs:.5f} rel_l2={rel_l2:.5f}")
        assert max_abs <= 2e-2 and rel_l2 <= 3e-3, (s, max_abs, rel_l2)

        hyper = mx.random.normal((1, s, 8192)).astype(mx.bfloat16) * 0.25
        hc_mod = layer0.attn_hyper_connection
        norm_ref = hc_mod.hc_norm(hyper)
        norm_got = hc_norm_metal(
            hyper, hc_mod.hc_norm.weight, hc=hc_mod.hc, d=hc_mod.d, eps=float(hc_mod.hc_norm.eps)
        )
        m_n, r_n, _ = _err_stats(norm_got, norm_ref)
        assert m_n <= 2e-2 and r_n <= 3e-3, (s, m_n, r_n)

        mix_ref, inj_ref = hc_mod(hyper)
        mix_got, inj_got = gated_residual_fused(hc_mod, hyper)
        m_m, r_m, _ = _err_stats(mix_got, mix_ref)
        m_i, r_i, _ = _err_stats(inj_got, inj_ref)
        upd_ref = hyper + (mix_ref[..., None, :] * inj_ref[..., None]).reshape(1, s, -1)
        upd_got = hc_inject_metal(hyper, mix_got, inj_got)
        m_u, r_u, _ = _err_stats(upd_got, upd_ref)
        print(
            f"[Tier1 HC S={s}] mix=({m_m:.5f},{r_m:.5f}) inj=({m_i:.5f},{r_i:.5f}) upd=({m_u:.5f},{r_u:.5f})"
        )
        assert max(m_m, m_i, m_u) <= 2e-2 and max(r_m, r_i, r_u) <= 3e-3


def test_gdn_qsa_and_drafter_parity(stack):
    target = stack["target"]
    draft = stack["draft"]
    fast_draft = stack["fast_draft"]
    shortlist = stack["shortlist"]
    la = target.layers[0].linear_attn
    mx.random.seed(33)

    for s in (1, 6, 8):
        cstate = mx.random.normal((1, 3, 8192)).astype(mx.bfloat16) * 0.2
        mqkv = mx.random.normal((1, s, 8192)).astype(mx.bfloat16) * 0.2
        conv_in = mx.concatenate([cstate, mqkv], axis=1)
        next_cs_ref = mx.contiguous(conv_in[:, -3:])
        conv_out_ref = nn.silu(la.conv1d(conv_in))
        qr, kr, vr = mx.split(conv_out_ref, [la.key_dim, 2 * la.key_dim], axis=-1)
        from mlx_lm.layers.recurrent import normalize_qk

        qr, kr = normalize_qk(
            qr.reshape(1, s, 16, 128),
            kr.reshape(1, s, 16, 128),
            inv_scale=la.dk**-0.5,
            eps=1e-6,
        )
        vr = vr.reshape(1, s, 32, 128)
        next_cs_got, qg, kg, vg = gdn_conv_silu_qknorm_metal(
            cstate, mqkv, la.conv1d.weight, inv_scale=la.dk**-0.5, eps=1e-6
        )
        for name, a, b in (
            ("cstate", next_cs_got, next_cs_ref),
            ("q", qg, qr),
            ("k", kg, kr),
            ("v", vg, vr),
        ):
            ma, rl, _ = _err_stats(a, b)
            assert ma <= 2e-2 and rl <= 3e-3, (s, name, ma, rl)

        out_t = mx.random.normal((1, s, 32, 128)).astype(mx.bfloat16) * 0.2
        z_t = mx.random.normal((1, s, 32, 128)).astype(mx.bfloat16) * 0.2
        rn_ref = la.norm(out_t, gate=z_t).reshape(1, s, 4096)
        rn_got = rms_norm_gated_sigmoid_metal(out_t, z_t, la.norm.weight, eps=float(la.norm.eps))
        ma, rl, _ = _err_stats(rn_got, rn_ref)
        assert ma <= 2e-2 and rl <= 3e-3, (s, ma, rl)

        sdpa_in = mx.random.normal((1, 16, s, 256)).astype(mx.bfloat16) * 0.2
        gate_in = mx.random.normal((1, s, 4096)).astype(mx.bfloat16) * 0.2
        qg_ref = sdpa_in.transpose(0, 2, 1, 3).reshape(1, s, 4096) * mx.sigmoid(gate_in)
        qg_got = qsa_gate_sigmoid_metal(sdpa_in, gate_in)
        ma, rl, _ = _err_stats(qg_got, qg_ref)
        assert ma <= 2e-2 and rl <= 3e-3, (s, ma, rl)

    # FastDFlash2Draft vs base DFlash2DraftModel parity
    taps = mx.random.normal((1, 16, 10240)).astype(mx.bfloat16) * 0.2
    ctx_ref = draft.extend_context(None, taps, 16)
    ctx_got = fast_draft.extend_context(None, taps, 16)
    for (ak, av), (bk, bv) in zip(ctx_got, ctx_ref, strict=True):
        assert _err_stats(ak, bk)[0] <= 2e-2 and _err_stats(av, bv)[0] <= 2e-2

    # GroupedConv direct check
    gconv = draft.layers[0].attention_conv
    gx = mx.random.normal((1, 6, 2048)).astype(mx.bfloat16) * 0.2
    xref, cref = gconv.prepare(gx)
    yg_ref = gconv.convolve(xref, cref, 1)
    yg_got = grouped_conv_metal(xref, gconv.base_kernel, cref, 1)
    ma_gc, rl_gc, _ = _err_stats(yg_got, yg_ref)
    assert ma_gc <= 2e-2 and rl_gc <= 3e-3, (ma_gc, rl_gc)

    for sl in (None, shortlist):
        for temperature, top_p, top_k in ((0.0, 1.0, 0), (1.0, 0.95, 20)):
            config = dict(temperature=temperature, top_p=top_p, top_k=top_k, shortlist=sl)
            p_ref, cid_ref, q_ref = draft(
                mx.array(42), 8, ctx_ref, 16, rng=RandomStream(42), **config
            )
            p_got, cid_got, q_got = fast_draft(
                mx.array(42), 8, ctx_got, 16, rng=RandomStream(42), **config
            )
            assert mx.array_equal(p_ref, p_got).item()
            if temperature:
                # argpartition does not guarantee candidate order. Match by ID.
                def ordered(ids, probs):
                    perm = mx.argsort(ids, axis=-1)
                    return tuple(mx.take_along_axis(x, perm, axis=-1) for x in (ids, probs))

                ids, prob = ordered(cid_got, q_got)
                ref_ids, ref_prob = ordered(cid_ref, q_ref)
                assert mx.array_equal(ids, ref_ids).item()
                assert mx.allclose(prob.sum(axis=-1), mx.ones((7,)), atol=1e-5).item()
                ma, rl, _ = _err_stats(prob, ref_prob)
                assert ma <= 2e-2 and rl <= 3e-3, (ma, rl)


def _orig_verify_round(
    logits, proposals, candidate_ids, q_rows, sampling, rng, stop_ids, corrupt_q
):
    temperature, top_p, top_k = sampling
    if proposals is None:
        return [choose(logits[-1], temperature, top_p, top_k, rng).item()], 0
    if temperature:
        p = probabilities(logits[:-1], temperature, top_p, top_k)
        q = mx.put_along_axis(mx.zeros_like(p), candidate_ids, q_rows, axis=-1)
        flags, picks = verify_sample(p, q, proposals, rng, corrupt_proposal_q=corrupt_q)
    else:
        picks = mx.argmax(logits[:-1], axis=-1)
        flags = picks == proposals
    mx.eval(picks, flags)
    emitted = []
    accepted = 0
    for token, ok in zip(picks.tolist(), flags.tolist(), strict=True):
        emitted.append(token)
        if not ok:
            return emitted, accepted
        accepted += 1
        if token in stop_ids:
            return emitted, accepted
    emitted.append(choose(logits[-1], temperature, top_p, top_k, rng).item())
    return emitted, accepted


def test_turbo_40layer_parity_rollback_and_neg_controls(stack):
    target = stack["target"]
    turbo = stack["turbo"]

    # 1. Bit-exact verify_round equivalence across reject, all-accept, EOS, corrupt_q
    mx.random.seed(99)
    vocab = target.args.text.vocab_size
    cands = mx.array(np.tile(np.arange(16, dtype=np.int32), (5, 1)))
    q_rows = mx.full((5, 16), 1.0 / 16.0, mx.float32)
    base_logits = mx.random.normal((6, vocab)).astype(mx.float32) * 2.0
    mx.eval(cands, q_rows, base_logits)

    cases = [
        (mx.array([0, 1, 2, 3, 4], mx.int32), False),
        (mx.array([50, 51, 52, 53, 54], mx.int32), False),
        (mx.array([EOS_IDS[0], 1, 2, 3, 4], mx.int32), False),
        (mx.array([1, 2, 3, 4, 5], mx.int32), True),
    ]
    for props, cq in cases:
        for seed in (42, 137):
            r_ref = RandomStream(seed)
            r_got = RandomStream(seed)
            out_ref = _orig_verify_round(
                base_logits, props, cands, q_rows, (1.0, 0.95, 20), r_ref, EOS_IDS, cq
            )
            out_got = verify_round(
                base_logits, props, cands, q_rows, (1.0, 0.95, 20), r_got, EOS_IDS, cq
            )
            assert out_got == out_ref
            assert mx.array_equal(r_got.key, r_ref.key).item()

    # 2. Full 40-layer single-step logits parity at S=1, 6, 8 + 64-tok corpus KL <= 0.005 vs stock-6
    corpus = json.loads((MANIFESTS / "kl_corpus_qwen4.json").read_text())
    seq = corpus["sequences"][0]["token_ids"][:80]
    base_cache = target.make_cache()
    mx.eval(target(mx.array([seq[:64]]), base_cache))
    flush_state(base_cache)

    for s in (1, 6, 8):
        inp = mx.array([seq[64 : 64 + s]])
        cs = fork_cache(target, base_cache)
        ct = fork_cache(target, base_cache)
        l_ref = target(inp, cs)
        l_got = turbo(inp, ct, tap="A", record_rollback=False)
        ma, rl, _ = _err_stats(l_got, l_ref)
        print(f"[Tier1 40L S={s}] max_abs={ma:.5f} rel_l2={rl:.5f}")
        assert rl <= 0.015 and ma <= 0.4, (s, ma, rl)

    # Check all 64 positions, including the final partial block.
    c6_ref = target.make_cache()
    c6_got = target.make_cache()
    acc = StreamedKLAccumulator()
    for pos in range(0, 64, 6):
        end = min(pos + 6, 64)
        chunk_ids = seq[pos:end]
        labels = np.asarray(seq[pos + 1 : end + 1], dtype=np.int64)
        lr = np.asarray(target(mx.array([chunk_ids]), c6_ref)[0].astype(mx.float32))
        lg = np.asarray(
            turbo(mx.array([chunk_ids]), c6_got, tap="A", record_rollback=False)[0].astype(
                mx.float32
            )
        )
        acc.update(lr, lg, labels)
    assert acc.positions == 64
    kl_res = acc.result()
    print(
        f"[Tier1 40L KL vs stock-6] kl_mean={kl_res['kl_mean']:.6f} flips_050={kl_res['flips_margin_gt_050']}"
    )
    assert kl_res["kl_mean"] <= 0.005 and kl_res["flips_margin_gt_050"] == 0

    # 3. Rollback parity across keep = 1..6 + all 3 negative controls
    for keep in range(1, 7):
        c_got = target.make_cache()
        c_ref = target.make_cache()
        block_ids = mx.array([seq[:6]])
        mx.eval(turbo(block_ids, c_got, tap="A", record_rollback=True))
        turbo.commit(c_got, keep)
        flush_state(c_got)
        mx.eval(target(mx.array([seq[:keep]]), c_ref))
        flush_state(c_ref)
        for lg, lr in zip(c_got, c_ref, strict=True):
            if hasattr(lg, "caches"):
                for ag, ar in zip(lg.caches, lr.caches, strict=True):
                    assert ag.offset == ar.offset == keep
                    for xg, xr in zip(ag.keys_and_values(), ar.keys_and_values(), strict=True):
                        assert _err_stats(xg, xr)[1] <= 0.01
            else:
                for ag, ar in zip(lg.cache, lr.cache, strict=True):
                    assert _err_stats(ag, ar)[1] <= 0.01

    # Also check the next logits after a partial commit with a real prefix.
    for keep in (1, 3, 6):
        got, ref = fork_cache(target, base_cache), fork_cache(target, base_cache)
        mx.eval(turbo(mx.array([seq[64:70]]), got, tap="A", record_rollback=True))
        turbo.commit(got, keep)
        mx.eval(target(mx.array([seq[64 : 64 + keep]]), ref))
        flush_state(got)
        flush_state(ref)
        start = 64 + keep
        next_ids = mx.array([seq[start : start + 6]])
        acc = StreamedKLAccumulator()
        expected = target(next_ids, ref)[0].astype(mx.float32)
        actual = turbo(next_ids, got, tap="A", record_rollback=True)[0].astype(mx.float32)
        mx.eval(expected, actual)
        turbo.commit(got, 6)
        acc.update(np.asarray(expected), np.asarray(actual), np.asarray(seq[start + 1 : start + 7]))
        check = acc.result()
        assert check["kl_mean"] <= 0.005 and check["flips_margin_gt_050"] == 0

    # Negative control 1: corrupt_gdn_offset
    c_neg1 = target.make_cache()
    c_clean = target.make_cache()
    mx.eval(turbo(mx.array([seq[:6]]), c_neg1, tap="A", record_rollback=True))
    turbo.commit(c_neg1, 3, corrupt_gdn_offset=True)
    flush_state(c_neg1)
    mx.eval(target(mx.array([seq[:3]]), c_clean))
    flush_state(c_clean)
    assert _err_stats(c_neg1[0][1], c_clean[0][1])[1] > 0.02

    # Negative control 2: skip_ple_rollback
    c_neg2 = target.make_cache()
    mx.eval(turbo(mx.array([seq[:6]]), c_neg2, tap="A", record_rollback=True))
    turbo.commit(c_neg2, 3, skip_ple_rollback=True)
    flush_state(c_neg2)
    assert not mx.array_equal(c_neg2[1][3], c_clean[1][3]).item()

    # Negative control 3: skip_qsa_trim
    c_neg3 = target.make_cache()
    mx.eval(turbo(mx.array([seq[:6]]), c_neg3, tap="A", record_rollback=True))
    turbo.commit(c_neg3, 3, skip_qsa_trim=True)
    assert c_neg3[3].caches[0].offset == 6 != 3


def test_turbo_microbenchmark_report(stack):
    target = stack["target"]
    turbo = stack["turbo"]
    draft = stack["draft"]
    fast_draft = stack["fast_draft"]
    shortlist = stack["shortlist"]

    def _bench(fn, warm=3, iters=6, setup=None):
        for _ in range(warm):
            arg = setup() if setup is not None else None
            out = fn(arg) if setup is not None else fn()
            mx.eval(out) if not isinstance(out, (tuple, list)) else mx.eval(*out)
        times = []
        for _ in range(iters):
            arg = setup() if setup is not None else None
            t0 = perf_counter_ns()
            out = fn(arg) if setup is not None else fn()
            mx.eval(out) if not isinstance(out, (tuple, list)) else mx.eval(*out)
            times.append((perf_counter_ns() - t0) / 1e6)
        return median(times)

    # Component microbenchmarks at S=6
    x2 = mx.random.normal((1, 6, 2048)).astype(mx.bfloat16) * 0.2
    h8 = mx.random.normal((1, 6, 8192)).astype(mx.bfloat16) * 0.2
    mx.eval(x2, h8)

    hc_mod = target.layers[0].attn_hyper_connection

    def _hc_stock():
        m, inj = hc_mod(h8)
        return h8 + (m[..., None, :] * inj[..., None]).reshape(1, 6, -1)

    hc_stock_ms = _bench(_hc_stock) * 80
    hc_turbo_ms = _bench(lambda: hc_inject_metal(h8, *gated_residual_fused(hc_mod, h8))) * 80

    moe_mod = target.layers[0].mlp
    sgu = turbo._shared_gate_up[0]
    moe_stock_ms = _bench(lambda: moe_mod(x2)) * 40
    moe_turbo_ms = _bench(lambda: sparse_moe_fused(moe_mod, x2, shared_gate_up=sgu)) * 40

    # GDN isolated step
    la = target.layers[0].linear_attn
    c_gdn_s = target.make_cache()[0]
    c_gdn_t = target.make_cache()[0]
    gdn_qw, gdn_qs, gdn_qb = turbo._gdn_qkvzba[0]
    from mlx_lm.layers.recurrent import gated_delta_update

    def _gdn_stock():
        out_s = la(x2, None, c_gdn_s)
        return out_s, c_gdn_s[0], c_gdn_s[1]

    def _gdn_turbo():
        qkvzba = skinny_qmm_8bit(x2, gdn_qw, gdn_qs, gdn_qb)
        mq = mx.contiguous(qkvzba[..., :8192])
        z = qkvzba[..., 8192:12288].reshape(1, 6, 32, 128)
        vb = qkvzba[..., 12288:12320]
        va = qkvzba[..., 12320:12352]
        ps = c_gdn_t[0] if c_gdn_t[0] is not None else turbo._zero_cstate
        ns, q, k, v = gdn_conv_silu_qknorm_metal(ps, mq, la.conv1d.weight)
        out, st = gated_delta_update(
            q,
            k,
            v,
            a=va,
            b=vb,
            A_log=la.A_log,
            dt_bias=la.dt_bias,
            state=c_gdn_t[1],
            use_kernel=True,
        )
        c_gdn_t[0], c_gdn_t[1] = ns, st
        ng = rms_norm_gated_sigmoid_metal(out, z, la.norm.weight, eps=float(la.norm.eps))
        return (
            skinny_qmm_8bit(ng, la.out_proj.weight, la.out_proj.scales, la.out_proj.biases),
            ns,
            st,
        )

    turbo._zero_cstate = mx.zeros((1, 3, 8192), dtype=mx.bfloat16)
    gdn_stock_ms = _bench(_gdn_stock) * 30
    gdn_turbo_ms = _bench(_gdn_turbo) * 30

    # Draft microbenchmark (width=6, bf16 + FR-Spec)
    ctx_d = draft.extend_context(None, mx.zeros((1, 32, 10240), mx.bfloat16), 32)
    ctx_f = fast_draft.extend_context(None, mx.zeros((1, 32, 10240), mx.bfloat16), 32)
    mx.eval(*[a for pair in ctx_d for a in pair], *[a for pair in ctx_f for a in pair])
    draft_stock_ms = _bench(
        lambda: draft(
            mx.array(42),
            6,
            ctx_d,
            32,
            rng=RandomStream(42),
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            shortlist=shortlist,
        )[:2]
    )
    draft_turbo_ms = _bench(
        lambda: fast_draft(
            mx.array(42),
            6,
            ctx_f,
            32,
            rng=RandomStream(42),
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            shortlist=shortlist,
        )[:2]
    )

    print(
        f"\n[Microbench M=6] hc: {hc_stock_ms:.2f} -> {hc_turbo_ms:.2f} ms | "
        f"moe: {moe_stock_ms:.2f} -> {moe_turbo_ms:.2f} ms | "
        f"gdn: {gdn_stock_ms:.2f} -> {gdn_turbo_ms:.2f} ms | "
        f"draft(m=6+fr): {draft_stock_ms:.2f} -> {draft_turbo_ms:.2f} ms"
    )

    # Full 40-layer M=6 and M=8 verify step (short context prefilled cache)
    workloads = json.loads((MANIFESTS / "primary_workloads.json").read_text())["workloads"]
    by_wk = {key: w["token_ids"] for key, w in prompts(workloads).items()}
    base_cache_s = target.make_cache()
    mx.eval(target(mx.array([by_wk["short_code-512"][:512]]), base_cache_s))
    flush_state(base_cache_s)

    def _fresh_cache():
        c = fork_cache(target, base_cache_s)
        flush_state(c)
        return c

    for m_w in (6, 8):
        blk = mx.array([by_wk["short_code-512"][:m_w]])
        st_ms = _bench(lambda c, b=blk: target(b, c), setup=_fresh_cache)
        tb_ms = _bench(
            lambda c, b=blk: turbo(b, c, tap="A", record_rollback=True), setup=_fresh_cache
        )
        print(
            f"[Microbench 40L M={m_w}] stock={st_ms:.2f} ms -> turbo={tb_ms:.2f} ms ({st_ms / tb_ms:.2f}x)"
        )
