"""Single-sequence stock decode and exact speculative chain verification."""

from contextlib import nullcontext
from time import perf_counter_ns, time_ns

import mlx.core as mx
import numpy as np
from tps_suite.core.telemetry import uptime

from .compat import EOS_IDS
from .dcut import DynamicCut
from .kernels.topk_fast import topk_sorted_metal
from .sampling import RandomStream, probabilities, sample_probs
from .spec_cache import ChainTransaction
from .taps import TapCapture


def configure_prefill_cache(cache, prompt_len: int) -> None:
    """Enlarge QSA KV and indexer cache step sizes for long prefills."""
    if prompt_len < 2048:
        return
    for entry in cache:
        if hasattr(entry, "caches"):
            for sub in entry.caches:
                if hasattr(sub, "step") and sub.step < 4096:
                    sub.step = 4096


def _cache_arrays(cache):
    arrays = []
    for c in cache:
        if hasattr(c, "caches"):
            for kv in c.caches:
                arrays.extend((kv.keys, kv.values))
        else:
            arrays.extend(a for a in c.cache if a is not None)
    return [a for a in arrays if a is not None]


def flush_state(cache):
    arrays = _cache_arrays(cache)
    if arrays:
        mx.eval(*arrays)


@mx.compile
def _topk_finalize_compiled(s_vals: mx.array, kth: mx.array, top_p: mx.array) -> mx.array:
    p_k = mx.softmax(mx.where(s_vals >= kth, s_vals, -mx.inf), axis=-1)
    before = mx.cumsum(p_k, axis=-1) - p_k
    cutoff = mx.min(mx.where(before < top_p, p_k, mx.inf), axis=-1, keepdims=True)
    p_k = mx.where(p_k >= cutoff, p_k, 0.0)
    return p_k / p_k.sum(axis=-1, keepdims=True)


def _topk_probs_sparse(logits, temperature, top_p, top_k):
    if not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Invalid top_p or top_k")
    vocab = int(logits.shape[-1])
    if 1 <= top_k <= 24 and vocab >= 8192 and (logits.ndim == 1 or int(logits.shape[0]) <= 16):
        s_ids, s_vals, exact_buf = topk_sorted_metal(logits, temperature, top_k)
        kth = s_vals[..., top_k - 1 : top_k]
    else:
        scaled = logits.astype(mx.float32) / temperature
        k_buf = min(top_k + 32, vocab)
        ids = mx.argpartition(-scaled, k_buf - 1, axis=-1)[..., :k_buf]
        vals = mx.take_along_axis(scaled, ids, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        s_vals = mx.take_along_axis(vals, order, axis=-1)
        s_ids = mx.take_along_axis(ids, order, axis=-1)
        kth = s_vals[..., top_k - 1 : top_k]
        exact_buf = mx.array(True) if k_buf == vocab else mx.all(s_vals[..., -1:] < kth)
    if top_p < 1:
        p_k = _topk_finalize_compiled(s_vals, kth, mx.array(top_p, dtype=mx.float32))
    else:
        p_k = mx.softmax(mx.where(s_vals >= kth, s_vals, -mx.inf), axis=-1)
    return s_ids, p_k, exact_buf


def _sample_sparse_row(
    ids_list, probs_list, u_val, q_ids_list=None, q_probs_list=None
) -> int:
    p_map = {int(t): float(pr) for t, pr in zip(ids_list, probs_list) if pr > 0.0}
    q_map = (
        {int(t): float(qr) for t, qr in zip(q_ids_list, q_probs_list) if qr > 0.0}
        if q_ids_list is not None
        else {}
    )
    tids = sorted(p_map)
    p_arr = np.array([p_map[t] for t in tids], dtype=np.float32)
    if q_ids_list is not None:
        q_arr = np.array([q_map.get(t, 0.0) for t in tids], dtype=np.float32)
        res = np.maximum(np.float32(0.0), p_arr - q_arr)
        mass = float(res.sum(dtype=np.float32))
        dist = (res / np.float32(mass)).astype(np.float32) if mass > 0.0 else p_arr
    else:
        dist = p_arr
    cum = np.cumsum(dist, dtype=np.float32)
    thr = np.float32(u_val) * cum[-1]
    hits = np.flatnonzero(cum > thr)
    if hits.size > 0:
        return tids[int(hits[0])]
    pos = np.flatnonzero(dist > 0.0)
    return tids[int(pos[-1])] if pos.size > 0 else tids[-1]


def choose(logits, temperature, top_p, top_k, rng):
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    vocab = int(logits.shape[-1])
    if 0 < top_k < vocab:
        p_ids, p_vals, exact_buf = _topk_probs_sparse(logits, temperature, top_p, top_k)
        u = rng.uniform(())
        mx.eval(exact_buf, p_ids, p_vals, u)
        if bool(exact_buf.item()):
            return mx.array(
                _sample_sparse_row(p_ids.tolist(), p_vals.tolist(), u.item()),
                mx.int32,
            )
        probs = probabilities(logits, temperature, top_p, top_k)
        cumulative = mx.cumsum(probs, axis=-1)
        threshold = u[..., None] * cumulative[..., -1:]
        crossed = cumulative > threshold
        last = mx.max(mx.where(probs > 0, mx.arange(vocab), -1), axis=-1)
        return mx.where(mx.any(crossed, axis=-1), mx.argmax(crossed, axis=-1), last)
    return sample_probs(probabilities(logits, temperature, top_p, top_k), rng)


def capture_rows(taps, tap):
    rows = taps.take("A" if tap == "wrong" else tap)
    # P1 negative control: reverse the five trained projector inputs.
    if tap == "wrong":
        rows = mx.concatenate(mx.split(rows, 5, axis=-1)[::-1], axis=-1)
    return rows


def stock_blocks(tokens, width):
    """Split a frozen continuation into stock verify calls of width 1 through 16."""
    if not 1 <= width <= 16:
        raise ValueError("Invalid stock verify width")
    for start in range(0, len(tokens), width):
        yield mx.array([tokens[start : start + width]])


def verify_round(
    logits,
    proposals,
    candidate_ids,
    q_rows,
    sampling,
    rng,
    stop_ids,
    corrupt_q,
    *,
    extra_eval=(),
):
    temperature, top_p, top_k = sampling
    if proposals is None:
        tok = choose(logits[-1], temperature, top_p, top_k, rng)
        if extra_eval:
            mx.eval(tok, *extra_eval)
        return [tok.item()], 0
    if temperature:
        vocab = int(logits.shape[-1])
        q_ids = (candidate_ids + 1) % vocab if corrupt_q else candidate_ids
        if 0 < top_k < vocab:
            all_p_ids, all_p_vals, exact_buf = _topk_probs_sparse(
                logits, temperature, top_p, top_k
            )
            p_ids = all_p_ids[:-1]
            p_vals = all_p_vals[:-1]
            qt = mx.where(q_ids == proposals[:, None], q_rows, 0.0).sum(axis=-1)
            pt = mx.where(p_ids == proposals[:, None], p_vals, 0.0).sum(axis=-1)
            ratio = mx.minimum(1.0, pt / mx.where(qt > 0, qt, 1.0))
            u_accept = rng.uniform(qt.shape)
            flags = u_accept < mx.where(qt > 0, ratio, 1.0)
            u_corr = rng.uniform(qt.shape)
            mx.eval(exact_buf, flags, all_p_ids, all_p_vals, u_corr, *extra_eval)
            emitted = []
            accepted = 0
            if bool(exact_buf.item()):
                p_ids_rows = all_p_ids.tolist()
                p_vals_rows = all_p_vals.tolist()
                q_ids_rows = q_ids.tolist()
                q_probs_rows = q_rows.tolist()
                u_corr_rows = u_corr.tolist()
                for idx, (token, ok) in enumerate(
                    zip(proposals.tolist(), flags.tolist(), strict=True)
                ):
                    if not ok:
                        rep = _sample_sparse_row(
                            p_ids_rows[idx],
                            p_vals_rows[idx],
                            u_corr_rows[idx],
                            q_ids_rows[idx],
                            q_probs_rows[idx],
                        )
                        emitted.append(rep)
                        return emitted, accepted
                    emitted.append(token)
                    accepted += 1
                    if token in stop_ids:
                        return emitted, accepted
                u_bonus = rng.uniform(())
                mx.eval(u_bonus)
                emitted.append(
                    _sample_sparse_row(
                        p_ids_rows[-1], p_vals_rows[-1], u_bonus.item()
                    )
                )
                return emitted, accepted

            p = probabilities(logits[:-1], temperature, top_p, top_k)
            pt_full = mx.take_along_axis(p, proposals[:, None], axis=-1)[..., 0]
            ratio_full = mx.minimum(1.0, pt_full / mx.where(qt > 0, qt, 1.0))
            flags_full = u_accept < mx.where(qt > 0, ratio_full, 1.0)
            mx.eval(flags_full)
            for idx, (token, ok) in enumerate(
                zip(proposals.tolist(), flags_full.tolist(), strict=True)
            ):
                if not ok:
                    q_row = mx.put_along_axis(
                        mx.zeros_like(p[idx]), q_ids[idx], q_rows[idx], axis=-1
                    )
                    residual = mx.maximum(0, p[idx] - q_row)
                    mass = residual.sum(axis=-1, keepdims=True)
                    correction = mx.where(
                        mass > 0, residual / mx.where(mass > 0, mass, 1), p[idx]
                    )
                    cum = mx.cumsum(correction, axis=-1)
                    crossed = cum > (u_corr[idx] * cum[-1])
                    last = mx.max(
                        mx.where(correction > 0, mx.arange(vocab), -1), axis=-1
                    )
                    rep = mx.where(mx.any(crossed), mx.argmax(crossed), last).item()
                    emitted.append(rep)
                    return emitted, accepted
                emitted.append(token)
                accepted += 1
                if token in stop_ids:
                    return emitted, accepted
            emitted.append(choose(logits[-1], temperature, top_p, top_k, rng).item())
            return emitted, accepted

        p = probabilities(logits[:-1], temperature, top_p, top_k)
        qt = mx.where(q_ids == proposals[:, None], q_rows, 0).sum(axis=-1)
        pt = mx.take_along_axis(p, proposals[:, None], axis=-1)[..., 0]
        ratio = mx.minimum(1.0, pt / mx.where(qt > 0, qt, 1))
        u_accept = rng.uniform(qt.shape)
        flags = u_accept < mx.where(qt > 0, ratio, 1)
        # Keep the same RNG split count/order as sampling.verify_sample.
        u_corr = rng.uniform(qt.shape)
        mx.eval(flags)
        emitted = []
        accepted = 0
        for idx, (token, ok) in enumerate(
            zip(proposals.tolist(), flags.tolist(), strict=True)
        ):
            if not ok:
                q_row = mx.put_along_axis(
                    mx.zeros_like(p[idx]), q_ids[idx], q_rows[idx], axis=-1
                )
                residual = mx.maximum(0, p[idx] - q_row)
                mass = residual.sum(axis=-1, keepdims=True)
                correction = mx.where(
                    mass > 0, residual / mx.where(mass > 0, mass, 1), p[idx]
                )
                cum = mx.cumsum(correction, axis=-1)
                crossed = cum > (u_corr[idx] * cum[-1])
                last = mx.max(
                    mx.where(correction > 0, mx.arange(vocab), -1), axis=-1
                )
                rep = mx.where(mx.any(crossed), mx.argmax(crossed), last).item()
                emitted.append(rep)
                return emitted, accepted
            emitted.append(token)
            accepted += 1
            if token in stop_ids:
                return emitted, accepted
        emitted.append(choose(logits[-1], temperature, top_p, top_k, rng).item())
        return emitted, accepted
    picks = mx.argmax(logits[:-1], axis=-1)
    bonus = mx.argmax(logits[-1], axis=-1)
    flags = picks == proposals
    mx.eval(picks, bonus, flags, *extra_eval)
    emitted = []
    accepted = 0
    for token, ok in zip(picks.tolist(), flags.tolist(), strict=True):
        emitted.append(token)
        if not ok:
            return emitted, accepted
        accepted += 1
        if token in stop_ids:
            return emitted, accepted
    emitted.append(bonus.item())
    return emitted, accepted


def generate(
    target,
    tokens,
    *,
    max_tokens=256,
    m=1,
    draft=None,
    tap="A",
    temperature=0.0,
    top_p=0.95,
    top_k=20,
    seed=42,
    shortlist=None,
    dcut=False,
    corrupt_proposal_q=False,
    stop_ids=EOS_IDS,
    prefilled=None,
    turbo_runner=None,
    draft_runner=None,
    prefill_hygiene=True,
):
    if not tokens or max_tokens <= 0 or not 1 <= m <= 16 or temperature < 0:
        raise ValueError("Invalid generation request")
    if draft is None and m != 1:
        raise ValueError("Use a teacher-forced stock block for M > 1")
    if draft is not None and not 2 <= m <= 8:
        raise ValueError("Invalid speculative width")
    active_draft = draft_runner if draft_runner is not None else draft
    rng = RandomStream(seed)
    controller = DynamicCut(m) if dcut else None
    begin_ns = time_ns()
    begin_uptime = uptime()
    start = perf_counter_ns()
    rounds = []
    if prefilled is not None:
        cache, last_h, context, prefill_ttft_ms, prefill_tps = prefilled
        prefill_ns = int(round(prefill_ttft_ms * 1e6))
        head_logits = (
            turbo_runner.head(last_h)[0]
            if turbo_runner is not None
            else target.lm_head(last_h)[0]
        )
        anchor = choose(head_logits, temperature, top_p, top_k, rng)
        emitted = [anchor.item()]
        decode_start = perf_counter_ns()
    else:
        cache = target.make_cache()
        if prefill_hygiene:
            configure_prefill_cache(cache, len(tokens))
        context = None
        tap_keep = (active_draft.window - 1) if active_draft is not None else 0
        tail_start = max(0, len(tokens) - tap_keep) if prefill_hygiene else 0
        with (
            TapCapture(target, ["A" if tap == "wrong" else tap])
            if active_draft is not None
            else nullcontext()
        ) as taps:
            for i in range(0, len(tokens), 2048):
                chunk = tokens[i : i + 2048]
                chunk_end = i + len(chunk)
                h = target.model(mx.array([chunk]), cache)
                if active_draft is not None:
                    if prefill_hygiene and chunk_end <= tail_start:
                        taps.rows.clear()
                    elif prefill_hygiene:
                        rows = capture_rows(taps, tap)
                        keep_from = max(0, tail_start - i)
                        context = active_draft.extend_context(
                            context, rows[:, keep_from:], chunk_end
                        )
                        mx.eval(context)
                    else:
                        context = active_draft.extend_context(
                            context, capture_rows(taps, tap), chunk_end
                        )
                        mx.eval(context)
                mx.eval(h)
                flush_state(cache)
        head_logits = (
            turbo_runner.head(h[:, -1])[0]
            if turbo_runner is not None
            else target.lm_head(h[:, -1])[0]
        )
        anchor = choose(head_logits, temperature, top_p, top_k, rng)
        emitted = [anchor.item()]
        decode_start = perf_counter_ns()
        prefill_ns = decode_start - start
        prefill_ttft_ms = prefill_ns / 1e6
        prefill_tps = len(tokens) * 1e9 / prefill_ns if prefill_ns else 0.0

    offset = len(tokens)
    with (
        TapCapture(target, ["A" if tap == "wrong" else tap])
        if (active_draft is not None and turbo_runner is None)
        else nullcontext()
    ) as taps:
        while len(emitted) < max_tokens and emitted[-1] not in stop_ids:
            width = min(
                controller.width if controller else m, max_tokens - len(emitted)
            )
            ts = time_ns()
            ts_uptime = uptime()
            step_start = perf_counter_ns()
            proposals = ids = q_rows = None
            if width > 1:
                proposals, ids, q_rows = active_draft(
                    anchor,
                    width,
                    context,
                    offset,
                    rng=rng,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    shortlist=shortlist,
                )
                if q_rows is not None:
                    mx.eval(proposals, ids, q_rows)
                else:
                    mx.eval(proposals)
            verify_start = perf_counter_ns()
            block = (
                anchor.reshape(1)
                if proposals is None
                else mx.concatenate([anchor.reshape(1), proposals])
            )
            if turbo_runner is not None:
                try:
                    logits = turbo_runner(
                        block[None],
                        cache,
                        tap=tap,
                        record_rollback=(width > 1),
                    )[0]
                except BaseException:
                    if width > 1:
                        turbo_runner.abort(cache)
                    raise
                new_ids, accepted = verify_round(
                    logits,
                    proposals,
                    ids,
                    q_rows,
                    (temperature, top_p, top_k),
                    rng,
                    stop_ids,
                    corrupt_proposal_q,
                    extra_eval=turbo_runner.pending_eval_arrays(cache),
                )
                keep = 1 + accepted
                if width > 1:
                    turbo_runner.commit(cache, keep)
                offset += keep
                if active_draft is not None:
                    rows = turbo_runner.take_tap(keep)
                    context = active_draft.extend_context(context, rows, offset)
            else:
                with (
                    ChainTransaction(target, cache, width)
                    if width > 1
                    else nullcontext()
                ) as txn:
                    logits = target(block[None], cache)[0]
                new_ids, accepted = verify_round(
                    logits,
                    proposals,
                    ids,
                    q_rows,
                    (temperature, top_p, top_k),
                    rng,
                    stop_ids,
                    corrupt_proposal_q,
                )
                keep = 1 + accepted
                if txn:
                    txn.commit(keep)
                offset += keep
                if active_draft is not None:
                    rows = capture_rows(taps, tap)[:, :keep]
                    context = active_draft.extend_context(context, rows, offset)
                    mx.eval(context, *_cache_arrays(cache))
            emitted.extend(new_ids)
            anchor = mx.array(emitted[-1])
            end = perf_counter_ns()
            rounds.append(
                dict(
                    start_ns=ts,
                    end_ns=time_ns(),
                    start_uptime_s=ts_uptime,
                    end_uptime_s=uptime(),
                    m=width,
                    draft_ms=(verify_start - step_start) / 1e6,
                    verify_ms=(end - verify_start) / 1e6,
                    accept_len=accepted,
                    emitted_tokens=len(new_ids),
                )
            )
            if controller:
                controller.observe(len(new_ids))
    if turbo_runner is not None:
        turbo_runner.detach_cache(cache)
    if not draft or turbo_runner is not None:
        flush_state(cache)
    end = perf_counter_ns()
    elapsed = (end - decode_start) / 1e9
    total_s = prefill_ns / 1e9 + elapsed
    return dict(
        token_ids=emitted,
        emitted_tokens=len(emitted),
        rounds=rounds,
        start_ns=begin_ns,
        end_ns=time_ns(),
        start_uptime_s=begin_uptime,
        end_uptime_s=uptime(),
        ttft_ms=prefill_ttft_ms,
        prefill_tps=prefill_tps,
        decode_tps=(len(emitted) - 1) / elapsed if elapsed else 0.0,
        decode_s=elapsed,
        e2e_tps=len(emitted) / total_s if total_s else 0.0,
        prefix_reused=(prefilled is not None),
    )
