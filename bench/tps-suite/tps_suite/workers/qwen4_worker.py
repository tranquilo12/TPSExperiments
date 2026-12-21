"""Resident Qwen4 JSONL worker. Each request runs on a single thread."""

from collections import defaultdict
from contextlib import ExitStack, nullcontext, redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns, time_ns

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_exp import layers as qwen4_layers
from mlx_lm.utils import load_tokenizer
import numpy as np

from tps_suite.qwen4.compat import DRAFTS, TARGET, load_drafter, load_target
from tps_suite.qwen4.frspec import Shortlist
from tps_suite.qwen4.kernels.moe_union import expert_ids
from tps_suite.qwen4.kernels.qsa_sparse import audit_dispatch
from tps_suite.qwen4.kernels.drafter_fast import FastDFlash2Draft
from tps_suite.qwen4.sampling import RandomStream
from tps_suite.qwen4.spec_cache import ChainTransaction, fork_cache
from tps_suite.qwen4.spec_loop import (
    capture_rows,
    configure_prefill_cache,
    flush_state,
    generate,
    stock_blocks,
)
from tps_suite.qwen4.taps import CANDIDATES, TapCapture, intercept
from tps_suite.qwen4.turbo_model import TurboTargetRunner


class Qwen4Worker:
    def __init__(self):
        self.target = self.draft = self.cache = self.context = self.shortlist = None
        self.model_dir = self.precision = None
        self._drafters = {}
        self._fast_drafters = {}
        self._shortlists = {}
        self._turbo_target = None
        self._turbo_mode = False
        self._tokenizer = None
        self._prefix_key = None
        self._prefix_cache = None
        self._prefix_tap_key = None
        self._prefix_tap_tail = None
        self._gen_prefix_key = None
        self._gen_prefix_tap = None
        self._gen_prefix_cache = None
        self._gen_prefix_last_h = None
        self._gen_prefix_tap_tail = None
        self._gen_prefix_ttft_ms = None
        self._gen_prefix_tps = None
        self._gen_prefix_contexts = {}
        self.offset = 0
        self.tap = "A"

    def capabilities(self):
        return dict(
            exact_ids=True,
            logits=True,
            cache_inspect=True,
            step_timing=True,
            max_chunk=256,
            methods=list(METHODS),
            stock_widths=list(range(1, 17)),
            draft_widths=list(range(2, 9)),
        )

    def _clear_gen_prefix(self):
        self._gen_prefix_key = None
        self._gen_prefix_tap = None
        self._gen_prefix_cache = None
        self._gen_prefix_last_h = None
        self._gen_prefix_tap_tail = None
        self._gen_prefix_ttft_ms = None
        self._gen_prefix_tps = None
        self._gen_prefix_contexts.clear()

    def _ensure_drafter(self, precision):
        if precision is None:
            return None
        if precision == self.precision and self.draft is not None:
            self._drafters.setdefault(precision, self.draft)
            return self.draft
        if precision not in self._drafters:
            self._drafters[precision] = load_drafter(DRAFTS[precision], self.target)
        return self._drafters[precision]

    def _ensure_shortlist(self, precision):
        if precision is None:
            raise ValueError("FR-Spec requires a loaded drafter precision")
        if (
            precision == self.precision
            and self.shortlist is not None
        ):
            self._shortlists.setdefault(precision, self.shortlist)
            return self.shortlist
        if precision not in self._shortlists:
            draft = self._ensure_drafter(precision)
            model_dir = self.model_dir or TARGET
            self._shortlists[precision] = Shortlist(
                Path(model_dir) / "tokenizer.json", draft
            )
        return self._shortlists[precision]

    def _build_draft_context(self, draft, tap_tail, end_offset):
        ctx = None
        tail_len = tap_tail.shape[1]
        start = end_offset - tail_len
        for j in range(0, tail_len, 2048):
            piece = tap_tail[:, j : j + 2048]
            ctx = draft.extend_context(ctx, piece, start + j + piece.shape[1])
            mx.eval(ctx)
        return ctx

    def _ensure_fast_drafter(self, precision):
        if precision is None:
            return None
        if precision not in self._fast_drafters:
            self._fast_drafters[precision] = FastDFlash2Draft(
                self._ensure_drafter(precision)
            )
        return self._fast_drafters[precision]

    def _ensure_turbo_target(self):
        if self._turbo_target is None and self.target is not None:
            self._turbo_target = TurboTargetRunner(self.target)
        return self._turbo_target

    def load(self, model=str(TARGET), drafter=None, frspec=False, tap="A", turbo=False):
        if tap not in (*CANDIDATES, "wrong"):
            raise ValueError("Unknown tap")
        mx.set_cache_limit(2 * 1024**3)
        path = Path(model)
        if self.model_dir != path:
            self.close()
            self.target = load_target(path)
            self.model_dir = path
        elif self.tap != tap:
            self._prefix_tap_key = None
            self._prefix_tap_tail = None
            self._clear_gen_prefix()
        self.tap = tap
        mx.clear_cache()
        if drafter is None:
            self.draft = self.shortlist = None
            self.precision = None
        else:
            self.draft = self._ensure_drafter(drafter)
            self.precision = drafter
            self.shortlist = self._ensure_shortlist(drafter) if frspec else None
        if turbo:
            self._ensure_turbo_target()
            if drafter is not None:
                self._ensure_fast_drafter(drafter)
        self._turbo_mode = bool(turbo)
        self.reset()
        return dict(loaded=True, model=str(path), drafter=drafter, frspec=frspec, turbo=turbo)

    def reset(self, clear_metal_cache=True):
        self.cache = self.target.make_cache()
        self.context = None
        self.offset = 0
        if clear_metal_cache:
            mx.clear_cache()

    @staticmethod
    def _prefix_digest(tokens):
        payload = json.dumps(list(tokens), separators=(",", ":")).encode()
        return (len(tokens), hashlib.sha256(payload).hexdigest())

    def restore_prefix(self, tokens):
        key = self._prefix_digest(tokens)
        has_cache = self._prefix_key == key and self._prefix_cache is not None
        need_tap = self.draft is not None
        has_tap = (
            self._prefix_tap_key == (key, self.tap)
            and self._prefix_tap_tail is not None
        )
        if has_cache and (not need_tap or has_tap):
            self.cache = fork_cache(self.target, self._prefix_cache)
            flush_state(self.cache)
            if self.draft is not None:
                self.context = self._build_draft_context(
                    self.draft, self._prefix_tap_tail, len(tokens)
                )
            else:
                self.context = None
            self.offset = len(tokens)
            return dict(cache_offset=self.offset, reused=True)
        self._prefix_cache = None
        self._prefix_key = None
        self._prefix_tap_tail = None
        self._prefix_tap_key = None
        self._clear_gen_prefix()
        mx.clear_cache()
        self.prefill(tokens)
        return dict(cache_offset=self.offset, reused=False)

    def taps(self):
        return (
            TapCapture(self.target, ["A" if self.tap == "wrong" else self.tap])
            if self.draft
            else nullcontext()
        )

    def commit_rows(self, taps, keep):
        self.offset += keep
        if taps:
            hidden = capture_rows(taps, self.tap)[:, :keep]
            self.context = self.draft.extend_context(self.context, hidden, self.offset)
            mx.eval(self.context)
            return hidden
        return None

    def prefill(self, tokens, reset=True, chunk_size=256, qsa_mode=None, prefill_hygiene=True):
        if not tokens or not 1 <= chunk_size <= 2048:
            raise ValueError(
                "Expected a nonempty prefill and a chunk size from 1 to 2048"
            )
        if reset:
            self.reset()
        if prefill_hygiene:
            configure_prefill_cache(self.cache, len(tokens))
        save_prefix = bool(reset and qsa_mode is None)
        key = self._prefix_digest(tokens) if save_prefix else None
        if save_prefix and self._prefix_key != key:
            self._prefix_cache = None
            self._prefix_key = None
            self._prefix_tap_tail = None
            self._prefix_tap_key = None
            mx.clear_cache()
        start_ns, start = time_ns(), perf_counter_ns()
        audit = (
            audit_dispatch(self.target, qsa_mode)
            if qsa_mode is not None
            else nullcontext()
        )
        tap_tail = None
        tap_cap = (self.draft.window - 1) if self.draft is not None else 0
        tail_start = max(0, len(tokens) - tap_cap) if prefill_hygiene else 0
        with self.taps() as taps, audit as counts:
            for i in range(0, len(tokens), chunk_size):
                ids = mx.array([tokens[i : i + chunk_size]])
                chunk_end = i + ids.shape[1]
                h = self.target.model(ids, self.cache)
                if prefill_hygiene and taps is not None:
                    if chunk_end <= tail_start:
                        self.offset += ids.shape[1]
                        taps.rows.clear()
                        hidden = None
                    else:
                        keep_from = max(0, tail_start - i)
                        hidden = capture_rows(taps, self.tap)[:, keep_from:]
                        self.offset += ids.shape[1]
                        self.context = self.draft.extend_context(
                            self.context, hidden, self.offset
                        )
                        mx.eval(self.context)
                else:
                    hidden = self.commit_rows(taps, ids.shape[1])
                if save_prefix and hidden is not None:
                    tap_tail = (
                        hidden
                        if tap_tail is None
                        else mx.concatenate([tap_tail, hidden], axis=1)
                    )
                    if tap_tail.shape[1] > tap_cap:
                        tap_tail = mx.contiguous(tap_tail[:, -tap_cap:])
                    mx.eval(tap_tail)
                mx.eval(h)
                flush_state(self.cache)
        first = mx.argmax(self.target.lm_head(h[:, -1]), axis=-1).item()
        ms = (perf_counter_ns() - start) / 1e6
        if save_prefix:
            self._prefix_cache = fork_cache(self.target, self.cache)
            flush_state(self._prefix_cache)
            self._prefix_key = key
            if tap_tail is not None:
                self._prefix_tap_tail = tap_tail
                self._prefix_tap_key = (key, self.tap)
            else:
                self._prefix_tap_tail = None
                self._prefix_tap_key = None
        return dict(
            cache_offset=self.offset,
            ttft_ms=ms,
            prefill_tps=len(tokens) * 1000 / ms,
            first_token=first,
            qsa_dispatch=dict(counts) if counts is not None else None,
            start_ns=start_ns,
            end_ns=time_ns(),
        )

    def teacher_force_chunk(self, tokens, output_path=None, m=1, reset=False, turbo=None):
        if not 1 <= len(tokens) <= 256 or not 1 <= m <= (8 if self.draft else 16):
            raise ValueError("Invalid teacher-force chunk or width")
        if reset:
            self.reset()
        use_turbo = self._turbo_mode if turbo is None else bool(turbo)
        start_ns, start = time_ns(), perf_counter_ns()
        rows = []
        cursor = 0
        blocks = stock_blocks(tokens, m) if self.draft is None else None
        if use_turbo:
            turbo_runner = self._ensure_turbo_target()
            draft_runner = (
                self._ensure_fast_drafter(self.precision)
                if self.draft is not None
                else None
            )
            try:
                while cursor < len(tokens):
                    width = min(m, len(tokens) - cursor)
                    speculative = (
                        draft_runner is not None
                        and self.context is not None
                        and width > 1
                    )
                    if speculative:
                        anchor = mx.array(tokens[cursor])
                        proposed, _, _ = draft_runner(
                            anchor,
                            width,
                            self.context,
                            self.offset,
                            rng=RandomStream(0),
                            temperature=0,
                            top_p=1,
                            top_k=0,
                            shortlist=self.shortlist,
                        )
                        block = mx.concatenate([anchor.reshape(1), proposed])
                        try:
                            logits = turbo_runner(
                                block[None],
                                self.cache,
                                tap=self.tap,
                                record_rollback=True,
                            )[0]
                            mx.eval(
                                logits,
                                *turbo_runner.pending_eval_arrays(self.cache),
                            )
                        except BaseException:
                            turbo_runner.abort(self.cache)
                            raise
                        keep = 1
                        for predicted, actual in zip(
                            proposed.tolist(),
                            tokens[cursor + 1 : cursor + width],
                            strict=True,
                        ):
                            if predicted != actual:
                                break
                            keep += 1
                        turbo_runner.commit(self.cache, keep)
                        self.offset += keep
                        rows_tap = turbo_runner.take_tap(keep)
                        self.context = draft_runner.extend_context(
                            self.context, rows_tap, self.offset
                        )
                        mx.eval(self.context)
                    else:
                        ids = (
                            next(blocks)
                            if blocks is not None
                            else mx.array([[tokens[cursor]]])
                        )
                        keep = ids.shape[1]
                        logits = turbo_runner(
                            ids,
                            self.cache,
                            tap=self.tap,
                            record_rollback=False,
                        )[0]
                        mx.eval(
                            logits,
                            *turbo_runner.pending_eval_arrays(self.cache),
                        )
                        self.offset += keep
                        if draft_runner is not None:
                            rows_tap = turbo_runner.take_tap(keep)
                            self.context = draft_runner.extend_context(
                                self.context, rows_tap, self.offset
                            )
                            mx.eval(self.context)
                    mx.eval(logits)
                    if output_path is not None:
                        rows.append(np.asarray(logits[:keep].astype(mx.float32)))
                    cursor += keep
            finally:
                turbo_runner.detach_cache(self.cache)
                flush_state(self.cache)
        else:
            with self.taps() as taps:
                while cursor < len(tokens):
                    width = min(m, len(tokens) - cursor)
                    speculative = (
                        self.draft is not None and self.context is not None and width > 1
                    )
                    if speculative:
                        anchor = mx.array(tokens[cursor])
                        proposed, _, _ = self.draft(
                            anchor,
                            width,
                            self.context,
                            self.offset,
                            rng=RandomStream(0),
                            temperature=0,
                            top_p=1,
                            top_k=0,
                            shortlist=self.shortlist,
                        )
                        block = mx.concatenate([anchor.reshape(1), proposed])
                        with ChainTransaction(self.target, self.cache, width) as txn:
                            logits = self.target(block[None], self.cache)[0]
                        keep = 1
                        for predicted, actual in zip(
                            proposed.tolist(),
                            tokens[cursor + 1 : cursor + width],
                            strict=True,
                        ):
                            if predicted != actual:
                                break
                            keep += 1
                        txn.commit(keep)
                    else:
                        ids = (
                            next(blocks)
                            if blocks is not None
                            else mx.array([[tokens[cursor]]])
                        )
                        keep = ids.shape[1]
                        logits = self.target(ids, self.cache)[0]
                    self.commit_rows(taps, keep)
                    mx.eval(logits)
                    if output_path is not None:
                        rows.append(np.asarray(logits[:keep].astype(mx.float32)))
                    cursor += keep
                flush_state(self.cache)
        ms = (perf_counter_ns() - start) / 1e6
        if output_path is not None:
            np.save(output_path, np.concatenate(rows, axis=0), allow_pickle=False)
        return dict(
            path=output_path,
            positions=cursor,
            cache_offset=self.offset,
            elapsed_ms=ms,
            start_ns=start_ns,
            end_ns=time_ns(),
        )

    def _ensure_gen_prefix(self, tokens, active_tap):
        key = self._prefix_digest(tokens)
        if (
            self._gen_prefix_key != key
            or self._gen_prefix_tap != active_tap
            or self._gen_prefix_cache is None
        ):
            self._prefix_cache = None
            self._prefix_key = None
            self._prefix_tap_key = None
            self._prefix_tap_tail = None
            self._clear_gen_prefix()
            mx.clear_cache()
            cache = self.target.make_cache()
            configure_prefill_cache(cache, len(tokens))
            tap_name = "A" if active_tap == "wrong" else active_tap
            cap = 2047
            tail_start = max(0, len(tokens) - cap)
            tail = None
            h = None
            t0 = perf_counter_ns()
            with TapCapture(self.target, [tap_name]) as taps:
                for i in range(0, len(tokens), 2048):
                    piece = tokens[i : i + 2048]
                    chunk_end = i + len(piece)
                    h = self.target.model(mx.array([piece]), cache)
                    if chunk_end <= tail_start:
                        taps.rows.clear()
                        mx.eval(h)
                    else:
                        keep_from = max(0, tail_start - i)
                        rows = capture_rows(taps, active_tap)[:, keep_from:]
                        mx.eval(h, rows)
                        tail = rows if tail is None else mx.concatenate([tail, rows], axis=1)
                        if tail.shape[1] > cap:
                            tail = mx.contiguous(tail[:, -cap:])
                        mx.eval(tail)
                    flush_state(cache)
            prefill_ns = perf_counter_ns() - t0
            self._gen_prefix_key = key
            self._gen_prefix_tap = active_tap
            self._gen_prefix_cache = cache
            self._gen_prefix_last_h = h[:, -1]
            self._gen_prefix_tap_tail = tail
            self._gen_prefix_ttft_ms = prefill_ns / 1e6
            self._gen_prefix_tps = len(tokens) * 1e9 / prefill_ns if prefill_ns else 0.0
            mx.eval(self._gen_prefix_last_h, self._gen_prefix_tap_tail)

    def generate(
        self,
        tokens,
        stock=False,
        drafter=None,
        frspec=None,
        tap=None,
        reuse_prefix=True,
        turbo=False,
        **params,
    ):
        self.reset(clear_metal_cache=not reuse_prefix)
        active_tap = self.tap if tap is None else tap
        if stock:
            active_precision = None
            draft = None
            shortlist = None
        else:
            active_precision = drafter if drafter is not None else self.precision
            draft = (
                self._ensure_drafter(active_precision)
                if active_precision is not None
                else self.draft
            )
            if frspec is True:
                shortlist = self._ensure_shortlist(active_precision)
            elif frspec is False:
                shortlist = None
            else:
                shortlist = (
                    self.shortlist
                    if (drafter is None or drafter == self.precision)
                    else None
                )
        turbo_runner = self._ensure_turbo_target() if turbo else None
        draft_runner = None
        if turbo and draft is not None:
            draft_runner = (
                self._ensure_fast_drafter(active_precision)
                if active_precision is not None
                else FastDFlash2Draft(draft)
            )
        prefilled = None
        if reuse_prefix:
            self._ensure_gen_prefix(tokens, active_tap)
            init_cache = fork_cache(self.target, self._gen_prefix_cache)
            flush_state(init_cache)
            init_context = None
            if draft is not None:
                ctx_key = active_precision if active_precision is not None else "_direct"
                if ctx_key not in self._gen_prefix_contexts:
                    self._gen_prefix_contexts[ctx_key] = self._build_draft_context(
                        draft, self._gen_prefix_tap_tail, len(tokens)
                    )
                init_context = [(k, v) for k, v in self._gen_prefix_contexts[ctx_key]]
            prefilled = (
                init_cache,
                self._gen_prefix_last_h,
                init_context,
                self._gen_prefix_ttft_ms,
                self._gen_prefix_tps,
            )
        try:
            return generate(
                self.target,
                tokens,
                draft=draft,
                shortlist=shortlist,
                tap=active_tap,
                prefilled=prefilled,
                turbo_runner=turbo_runner,
                draft_runner=draft_runner,
                **params,
            )
        finally:
            prefilled = None
            self.cache = self.target.make_cache()
            self.context = None
            self.offset = 0

    def run_abba_worker(self, **params):
        return self.generate(**params)

    def profile_components(self, tokens, prefix, repeats=3):
        if not 1 <= len(tokens) <= 16 or repeats < 1:
            raise ValueError("Invalid profile block")
        self.restore_prefix(prefix)
        base = fork_cache(self.target, self.cache)
        flush_state(base)
        block = mx.array([tokens])
        top_cats = ("embedding", "hc", "ple", "gdn", "qsa", "moe_total", "lm_head")
        moe_children = ("router", "routed_moe", "shared_moe")
        recorded_outs = defaultdict(list)

        def setup_hooks(stack, make_wrapper):
            def watch(owner, name, category):
                stack.enter_context(
                    intercept(owner, name, make_wrapper(owner, name, category))
                )

            watch(self.target.model, "embed_tokens", "embedding")
            watch(self.target.model, "hyper_connection_mixer", "hc")
            watch(qwen4_layers, "_inject", "hc")
            watch(self.target, "lm_head", "lm_head")
            for layer in self.target.layers:
                watch(layer, "attn_hyper_connection", "hc")
                watch(layer, "mlp_hyper_connection", "hc")
                if layer.ple is not None:
                    watch(layer, "ple", "ple")
                if layer.layer_type == "linear_attention":
                    watch(layer, "linear_attn", "gdn")
                else:
                    watch(layer, "self_attn", "qsa")
                mlp = layer.mlp
                watch(layer, "mlp", "moe_total")
                for name, category in (
                    ("gate", "router"),
                    ("switch_mlp", "routed_moe"),
                    ("shared_expert", "shared_moe"),
                    ("shared_expert_gate", "shared_moe"),
                ):
                    watch(mlp, name, category)

        def record_wrap(owner, name, category):
            key = (id(owner), name)

            def wrap(fn):
                def call(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    recorded_outs[key].append(out)
                    return out

                return call

            return wrap

        recorded = fork_cache(self.target, base)
        flush_state(recorded)
        with ExitStack() as stack:
            setup_hooks(stack, record_wrap)
            mx.eval(self.target(block, recorded))

        arrays = [v for _, v in tree_flatten(recorded_outs) if isinstance(v, mx.array)]
        if arrays:
            mx.eval(*arrays)
        del recorded, arrays

        def dep_tree(val, deps):
            if not deps:
                return val
            if isinstance(val, mx.array):
                return mx.depends(val, deps)
            if isinstance(val, tuple):
                return tuple(dep_tree(v, deps) for v in val)
            if isinstance(val, list):
                return [dep_tree(v, deps) for v in val]
            return val

        def run_stubbed(stub_categories):
            fresh = fork_cache(self.target, base)
            flush_state(fresh)
            cursors = defaultdict(int)

            def sub_wrap(owner, name, category):
                if category not in stub_categories:
                    return lambda fn: fn
                key = (id(owner), name)

                def wrap(fn):
                    def call(*args, **kwargs):
                        idx = cursors[key]
                        cursors[key] = idx + 1
                        deps = [
                            v
                            for _, v in tree_flatten((args, kwargs))
                            if isinstance(v, mx.array)
                        ]
                        return dep_tree(recorded_outs[key][idx], deps)

                    return call

                return wrap

            with ExitStack() as stack:
                setup_hooks(stack, sub_wrap)
                start = perf_counter_ns()
                mx.eval(self.target(block, fresh))
                flush_state(fresh)
                elapsed = (perf_counter_ns() - start) / 1e6
            del fresh
            return elapsed

        warm = fork_cache(self.target, base)
        flush_state(warm)
        mx.eval(self.target(block, warm))
        flush_state(warm)
        del warm
        run_stubbed(frozenset(top_cats))

        totals = defaultdict(float)
        stock_samples = []
        for rep in range(repeats):
            fresh = fork_cache(self.target, base)
            flush_state(fresh)
            start = perf_counter_ns()
            mx.eval(self.target(block, fresh))
            flush_state(fresh)
            stock_samples.append((perf_counter_ns() - start) / 1e6)
            del fresh

            rot = (rep * 2) % len(top_cats)
            top_order = list(top_cats[rot:] + top_cats[:rot])
            if rep % 2 == 1:
                top_order.reverse()
            m_rot = rep % len(moe_children)
            moe_order = list(moe_children[m_rot:] + moe_children[:m_rot])

            stubbed = set()
            prev = run_stubbed(frozenset())
            for cat in top_order:
                if cat == "moe_total":
                    for sub in moe_order:
                        stubbed.add(sub)
                        curr = run_stubbed(frozenset(stubbed))
                        totals[sub] += prev - curr
                        prev = curr
                    stubbed.add("moe_total")
                    curr = run_stubbed(frozenset(stubbed))
                    totals["moe_other"] += prev - curr
                    prev = curr
                else:
                    stubbed.add(cat)
                    curr = run_stubbed(frozenset(stubbed))
                    totals[cat] += prev - curr
                    prev = curr
            totals["dispatch_glue"] += prev

        del base, recorded_outs
        mx.clear_cache()

        total = sum(stock_samples)
        residual = (total - sum(totals.values())) / total
        return dict(
            component_ms={k: v / repeats for k, v in totals.items()},
            step_ms=total / repeats,
            samples_ms=stock_samples,
            unaccounted_fraction=residual,
            reconciled=(
                abs(residual) <= 0.05
                and totals["moe_other"] >= 0
                and (totals["dispatch_glue"] / total) <= 0.05
            ),
        )

    def collect_expert_union(self, tokens, prefix):
        if not 1 <= len(tokens) <= 16:
            raise ValueError("Invalid expert union width")
        self.restore_prefix(prefix)
        indices = []

        def wrap(fn):
            def capture(x):
                logits = fn(x)
                indices.append(
                    expert_ids(logits, self.target.args.text.num_experts_per_tok)
                )
                return logits

            return capture

        with ExitStack() as stack:
            for layer in self.target.layers:
                stack.enter_context(intercept(layer.mlp, "gate", wrap))
            mx.eval(self.target(mx.array([tokens]), self.cache), indices)
        unique = [len(np.unique(np.asarray(i))) for i in indices]
        return dict(by_layer=unique, mean_union=float(np.mean(unique)), m=len(tokens))

    def rank_taps(self, tokens, m=8, max_tokens=64):
        if self.draft is None:
            raise ValueError("Load a drafter for P1")
        self.reset()
        truth = generate(
            self.target, tokens, m=1, temperature=0, max_tokens=max_tokens
        )["token_ids"]
        if len(truth) < m:
            raise ValueError("The stock completion contains no full P1 block")
        result = {}
        original_tap = self.tap
        try:
            for key in (*CANDIDATES, "wrong"):
                self.tap = key
                self.prefill(tokens)
                lengths, times = [], []
                with self.taps() as taps:
                    for pos in range(0, len(truth) - m + 1, m):
                        block = truth[pos : pos + m]
                        start = perf_counter_ns()
                        proposed, _, _ = self.draft(
                            mx.array(block[0]),
                            m,
                            self.context,
                            self.offset,
                            rng=RandomStream(42),
                            temperature=0,
                            top_p=1,
                            top_k=0,
                        )
                        generated = proposed.tolist()
                        # Every candidate sees the same prefix, even after its first rejection.
                        mx.eval(self.target(mx.array([block]), self.cache))
                        self.commit_rows(taps, m)
                        flush_state(self.cache)
                        times.append((perf_counter_ns() - start) / 1e6)
                        first_miss = next(
                            (
                                i
                                for i, (x, y) in enumerate(
                                    zip(generated, block[1:], strict=True)
                                )
                                if x != y
                            ),
                            m - 1,
                        )
                        lengths.append(first_miss + 1)
                result[key] = dict(
                    e=sum(lengths) / len(lengths),
                    latency_ms=sum(times) / len(times),
                    rounds=len(times),
                )
        finally:
            self.tap = original_tap
            self.reset()
        return result

    def _ensure_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.model_dir or TARGET)
        return self._tokenizer

    def encode_chat(self, messages, enable_thinking=True, reasoning_effort=None):
        tok = self._ensure_tokenizer()
        kwargs = dict(add_generation_prompt=True, enable_thinking=bool(enable_thinking))
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        ids = tok.apply_chat_template(messages, **kwargs)
        return dict(token_ids=[int(t) for t in ids])

    def decode_tokens(self, token_ids):
        tok = self._ensure_tokenizer()
        return dict(text=tok.decode([int(t) for t in token_ids]))

    def close(self):
        self.target = self.draft = self.shortlist = self.cache = self.context = None
        self.precision = self.model_dir = None
        self._drafters.clear()
        self._fast_drafters.clear()
        self._shortlists.clear()
        self._turbo_target = None
        self._turbo_mode = False
        self._tokenizer = None
        self._prefix_key = None
        self._prefix_cache = None
        self._prefix_tap_key = None
        self._prefix_tap_tail = None
        self._clear_gen_prefix()
        mx.clear_cache()
        return {"closed": True}


METHODS = (
    "capabilities",
    "load",
    "restore_prefix",
    "generate",
    "prefill",
    "teacher_force_chunk",
    "run_abba_worker",
    "profile_components",
    "collect_expert_union",
    "rank_taps",
    "encode_chat",
    "decode_tokens",
    "close",
)


def main():
    worker = Qwen4Worker()
    for line in sys.stdin:
        try:
            req = json.loads(line)
            method = req["method"]
            if method not in METHODS:
                raise ValueError("Unknown worker method")
            with redirect_stdout(sys.stderr):
                result = getattr(worker, method)(**req.get("params", {}))
            print(json.dumps({"result": result}, allow_nan=False), flush=True)
            if method == "close":
                return
        except Exception as exc:
            if worker.target is not None:
                worker.reset()
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)


if __name__ == "__main__":
    main()
