"""Experiment 12B. Reproduce fixed-prefix trees and measure the live verify floor."""

import ast
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve()
EXPERIMENT = SCRIPT.parents[1]
ROOT = EXPERIMENT.parents[1]
ENGINE = ROOT / "mlx-dspark"
LOCK = "fcc1d889d124d5c1f5036bfa963dd7adf3308eae"
PYTHON = Path("/Users/shriramsunder/.local/share/inkling-mlx/venv/bin/python")
EXP11 = ROOT / "experiments/11-m3max-turbo-v2-v3"
sys.path.insert(0, str(EXP11 / "scripts"))
FOLLOWUP = EXP11 / "runs/20261130T193653Z-chat-followup"
SEEDS = (137, 999, 2025)
W, K = 8, 16


def git(*args, cwd=ENGINE):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=cwd, text=True).strip()


def engine_lock():
    state = dict(head=git("rev-parse", "HEAD"), status=git("status", "--short"))
    assert state == {"head": LOCK, "status": ""}, state
    return state


def environment():
    assert Path(sys.executable) == PYTHON and os.environ["HF_HUB_OFFLINE"] == "1"
    return engine_lock()


environment()
# The lock and bytecode guards must precede the engine imports.
# ruff: noqa: E402
import mlx.core as mx
import numpy as np
import diagnose_chat_followup as exp11
from mlx_dspark import inkling_fused as F, inkling_turbo as T, tree_sampling as TS
from mlx_dspark.tree import DraftTree, to_device


def save(folder, name, data):
    path = folder / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def millis(start):
    return (perf_counter() - start) * 1000


@dataclass(frozen=True)
class Config:
    slots: int = 7
    dcut_scale: float = 0.85
    prop_scale: float = 0.85
    max_branch: int = 2
    sib_bonus: float = 1.35
    prop_scale_sib2: float | None = None


# Metal precise::exp and the host libm differ by ULPs. Tabulate this one
# elementary function on the measured device. All tree logic runs in NumPy.
METAL_EXP = mx.fast.metal_kernel(
    name="exp12b_precise_exp",
    input_names=["x"],
    output_names=["y"],
    source="uint i=thread_position_in_grid.x; y[i]=metal::precise::exp(x[i]);",
)


def lane_sum(values):
    while values.shape[-1] > 1:
        values = values[..., ::2] + values[..., 1::2]
    return values[..., 0]


def probabilities(scores, scale):
    x = scores * (np.float32(1) / np.float32(scale))
    x = np.ascontiguousarray(x - x.max(axis=-1, keepdims=True))
    (out,) = METAL_EXP(
        inputs=[mx.array(x)],
        grid=(x.size, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )
    exp = np.asarray(out)
    return exp / lane_sum(exp)[..., None]


PREFIX = np.arange(K)[None, :] < np.arange(K)[:, None]


def lane_cdf(q):
    # Apple SIMD inclusive scan adds each lane to its pair-reduced exclusive prefix.
    return lane_sum(np.where(PREFIX, q, np.float32(0))) + q


@dataclass
class Tree:
    tokens: np.ndarray
    parents: np.ndarray
    depths: np.ndarray
    mask: np.ndarray
    index: np.ndarray
    q: np.ndarray
    candidates: np.ndarray

    def signature(self):
        return tuple(a.tobytes() for a in (self.tokens, self.parents, self.mask, self.candidates))


def simulate(cand, anchor, distributions, uniform, config, tau, alpha):
    """Build in draw order. Apply dependency closure, then visit siblings in draw order."""
    f = np.float32
    slots = config.slots
    parent = np.full(W, -1, np.int32)
    depth = np.zeros(W, np.int32)
    ci = np.zeros(W, np.int32)
    masked = np.zeros((W, K), bool)
    child_q = np.zeros((W, K), np.float32)
    prior, cum, reach, rem = (np.zeros(W, np.float32) for _ in range(4))
    prior[0] = cum[0] = reach[0] = rem[0] = 1
    priority = np.full(W, -1e30, np.float32)
    priority[0] = 1
    kids = [[] for _ in range(W)]
    active = np.ones(W, bool)
    oma = f(1) - alpha
    for j in range(1, W):
        u = int(np.argmax(priority[:j]))
        d, prev = depth[u], len(kids[u])
        scale = config.prop_scale_sib2 if prev == 1 and config.prop_scale_sib2 else config.prop_scale
        eligible = ~masked[u]
        # Only the pre-draw D-Cut prior and cumulative path mass use the reference scale.
        base = distributions[config.dcut_scale][d, ci[u]] * eligible
        draw = distributions[scale][d, ci[u]] * eligible
        cut_mass = max(lane_sum(base), f(1e-12))
        mass = max(lane_sum(draw), f(1e-12))
        child_q[j] = draw / mass
        index = min(int(np.count_nonzero(uniform[j - 1] >= lane_cdf(child_q[j]))), K - 1)
        assert child_q[j, index] > 0 and not masked[u, index]
        parent[j], depth[j], ci[j] = u, d + 1, index
        masked[u, index] = True
        rem[u] = max(f(0), rem[u] - draw[index])
        prob_reject = f(1)
        for _ in range(prev + 1):
            prob_reject *= oma
        priority[u] = (
            reach[u] * prob_reject * rem[u] * f(config.sib_bonus)
            if prev + 1 < config.max_branch and rem[u] > f(1e-6)
            else f(-1e30)
        )
        cum[j] = cum[u] * (base[index] / cut_mass)
        prior[j] = cum[u] * max(base)
        reach[j] = reach[u] * alpha if not prev else reach[u] * oma * max(mass, f(0.05)) * alpha
        if depth[j] < slots:
            rem[j], priority[j] = 1, reach[j]
        active[j] = (
            (j == 1 or prior[j] >= tau[depth[j]]) and active[u] and all(active[sib] for sib in kids[u])
        )
        kids[u].append(j)

    order = []

    def preorder(u):
        order.append(u)
        for child in kids[u]:
            preorder(child)

    preorder(0)
    rank = np.argsort(order).astype(np.int32)
    parents = np.where(parent[order] < 0, -1, rank[parent[order]])
    depths, indices = depth[order], ci[order]
    tokens = cand[np.maximum(depths - 1, 0), indices].copy()
    tokens[0] = anchor
    return Tree(
        tokens,
        parents,
        depths,
        active[order].astype(np.uint8),
        indices,
        child_q[order],
        cand[np.minimum(depths, slots - 1)],
    )


def uniforms(seed, index):
    draws = []
    for trial in range(8):
        digest = hashlib.sha256(struct.pack(">III", seed, index, trial)).digest()
        key = mx.random.key(int.from_bytes(digest[:4], "big"))
        draws.append(mx.random.uniform(shape=(W - 1,), dtype=mx.float32, key=key))
    mx.eval(draws)
    return draws


def kernel_tree(cand, scores, anchor, uniform):
    with patch.object(mx.random, "uniform", return_value=uniform):
        dt, q, ci, pc = TS.device_sampled_tree(
            mx.array(cand), mx.array(scores), W - 1, anchor, 1.0, max_branch=2, proposal_temp_scale=0.85
        )
    return Tree(*(np.asarray(a) for a in (dt.tokens, dt.parent, dt.depth, dt.row_mask, ci, q, pc)))


class Parity:
    def __init__(self):
        self.count = 0
        self.max_q = self.max_expected = 0.0
        self.max_archived = None
        self.kernel_sum = self.sim_sum = 0.0

    def compare(self, sim, kernel, target, archived):
        for name in vars(sim):
            a, b = getattr(sim, name), getattr(kernel, name)
            if name == "q":
                self.max_q = max(self.max_q, float(np.max(np.abs(a - b))))
            assert np.array_equal(a, b), (name, self.count, np.max(np.abs(a - b)), a, b)
        x = expectation(sim, target)[0]
        y = expectation(kernel, target)[0]
        self.max_expected = max(self.max_expected, abs(x - y))
        self.kernel_sum += y
        self.sim_sum += x
        if archived is not None:
            self.max_archived = max(self.max_archived or 0.0, abs(y - archived))
        self.count += 1

    def report(self):
        return dict(
            trees=self.count,
            bit_exact_tree_fields=True,
            max_abs_child_q=self.max_q,
            max_abs_E_sim_vs_kernel=self.max_expected,
            max_abs_E_vs_archive=self.max_archived,
            E_sim=self.sim_sum / self.count,
            E_kernel=self.kernel_sum / self.count,
        )


def expectation(tree, at):
    return exp11.tree_expectation(at, tree.parents, tree.mask, tree.q, tree.index)


class Aggregate:
    def __init__(self):
        self.expected, self.depth, self.sib2_ever = [], [], []
        self.hist = Counter()
        self.siblings = np.zeros((3, 3))

    def add(self, tree, at):
        e, tests, zeros, accepts = expectation(tree, at)
        self.expected.append(e)
        # Until the first sibling-2 test, a walk can descend only along first children.
        no_prior_test, ever, parent = 1.0, 0.0, 0
        while no_prior_test:
            kids = np.flatnonzero((tree.parents == parent) & tree.mask.astype(bool))
            if not len(kids):
                break
            first = kids[0]
            idx = tree.index[first]
            mass = at[parent].astype(np.float64)
            proposal = tree.q[first].astype(np.float64)
            residual = np.maximum(0.0, mass - proposal).sum() + max(0.0, 1.0 - mass.sum())
            accept = 1.0 if residual <= 1e-12 else min(1.0, mass[idx] / proposal[idx])
            if len(kids) >= 2:
                ever += no_prior_test * (1.0 - accept)
            no_prior_test *= accept
            parent = first
        self.sib2_ever.append(ever)
        self.siblings += np.stack((tests, zeros, accepts))
        self.hist[int(tree.mask.sum())] += 1
        self.depth.append(int(tree.depths[tree.mask.astype(bool)].max()))

    def report(self):
        t, z, a = self.siblings[:, 1]
        n = len(self.expected)
        return dict(
            trees=n,
            E_committed=float(np.mean(self.expected)),
            active_rows=sum(k * v for k, v in self.hist.items()) / n,
            active_max_depth=float(np.mean(self.depth)),
            active_histogram=dict(self.hist),
            sib2_reach_rate=float(np.mean(self.sib2_ever)),
            sib2_tests_per_tree=t / n,
            sib2_zero_residual_rate=z / t if t else None,
            sib2_cond_accept_rate=a / t if t else None,
        )


def get_target(cache, tap, verify, tree, memo):
    key = tree.signature()
    if key not in memo:
        dt = to_device(DraftTree(tree.tokens.tolist(), tree.parents.tolist()), exp11.tgt._tree_conv_k())
        offset, states = exp11.inkling_offset(cache), exp11.conv_state_ids(cache)
        with T.row_mask_scope(mx.array(tree.mask)):
            logits, _ = verify(dt, cache, tap)
        try:
            p = mx.softmax(logits[0].astype(mx.float32), axis=-1)
            memo[key] = np.array(mx.take_along_axis(p, mx.array(tree.candidates), axis=-1))
        finally:
            exp11.tgt.abort_tree(cache, W)
        assert exp11.inkling_offset(cache) == offset and states == exp11.conv_state_ids(cache)
    return memo[key]


def replay(configs, archive, direct=False, parity=False):
    aggregates = {cfg: Aggregate() for cfg in configs}
    checks = {cfg: Parity() for cfg in configs} if parity else {}
    cfg = exp11.Config(temp=1.0)
    target, draft = exp11.tgt, exp11.draft
    select, verify = draft.select_lattice, target.verify_tree
    runs = []
    for batch in archive:
        seed = batch["seed"]
        rounds = batch["rounds"]
        actual = []
        live = {}
        ids = exp11.prompts[exp11.CHAT] + (exp11.suffix if direct else [])
        exp11.warm(cfg, direct=direct)

        def capture(*args, **kw):
            cand, scores, hidden = select(*args, **kw)
            live.update(
                cand=np.asarray(cand), scores=np.asarray(scores.astype(mx.float32)), anchor=kw["anchor_id"]
            )
            return cand, scores, hidden

        def shadow(dt, cache, tap):
            index = len(actual)
            cand, scores, anchor = live["cand"], live["scores"], live["anchor"]
            offset = exp11.inkling_offset(cache)
            if not direct:
                rec = rounds[index]
                assert (
                    np.array_equal(rec["cand_a"], cand)
                    and np.array_equal(rec["sc_a"], scores)
                    and offset == rec["prefix_kv_offset"]
                    and anchor == rec["pending"]
                )
            before = np.array(mx.random.state[0])
            vectors = uniforms(seed, index)
            scales = {
                scale for c in configs for scale in (c.prop_scale, c.dcut_scale, c.prop_scale_sib2) if scale
            }
            distributions = {scale: probabilities(scores, scale) for scale in scales}
            tau = np.asarray(TS._tau_schedule_linear(TS.dcut_tau_t1(), TS.dcut_depth_gamma_t1(), len(cand)))
            memo = {}
            for c in configs:
                for trial, u in enumerate(vectors):
                    sim = simulate(
                        cand, anchor, distributions, np.asarray(u), c, tau, np.float32(TS.SAMPLED_TREE_ALPHA)
                    )
                    at = get_target(cache, tap, verify, sim, memo)
                    if parity:
                        metal = kernel_tree(cand[: c.slots], scores[: c.slots], anchor, u)
                        old = rec["arms"][1]["E_committed_trials"][trial] if c.slots == 7 else None
                        checks[c].compare(sim, metal, at, old)
                    aggregates[c].add(sim, at)
            assert np.array_equal(before, np.asarray(mx.random.state[0]))
            actual.append(dict(offset=offset, anchor=anchor, distinct_target_trees=len(memo)))
            return verify(dt, cache, tap)

        with exp11.method(draft, "select_lattice", capture), exp11.method(target, "verify_tree", shadow):
            result = exp11.generate(cfg, ids, seed, 256)
        if not direct:
            assert result.token_ids == exp11.baseline[exp11.CHAT, seed] and len(actual) == len(rounds)
        thinking = result.token_ids.count(exp11.special["thinking"])
        if direct:
            assert thinking == 0 and ids[-2:] == exp11.suffix and result.num_tokens == 256
            assert result.token_ids == DIRECT_IDS[seed]
        runs.append(
            dict(
                seed=seed,
                rounds=actual,
                token_ids=result.token_ids,
                prompt_ids=ids,
                generated_thinking_tokens=thinking,
            )
        )
        print("replay", "direct" if direct else "legacy", seed, len(actual), flush=True)
    return {c: a.report() for c, a in aggregates.items()}, {c: p.report() for c, p in checks.items()}, runs


def cache_copy(cache):
    """Fork the MLX array handles. Slice updates can rebind a handle in place."""
    result = []
    for entry in cache:
        kv, conv = entry.caches
        k, c = copy(kv), copy(conv)
        assert kv._buf is kv.keys
        k.keys, k.values = mx.array(kv.keys), mx.array(kv.values)
        k._buf = k.keys
        c.cache = list(conv.cache)
        new = copy(entry)
        new.caches = (k, c)
        result.append(new)
    return result


def forward(dt, cache, tap, mask):
    with T.row_mask_scope(mask):
        return exp11.tgt.verify_tree(dt, cache, tap)


def device_tree(tokens, parents):
    dt = to_device(DraftTree(tokens, parents), exp11.tgt._tree_conv_k())
    mx.eval(dt.tokens, dt.parent, dt.depth, dt.bits, dt.anc, dt.conv_idx)
    return dt


def ladder(cache, tap, archive):
    cases = [(8, a) for a in range(2, 9)] + [(4, 4)]
    raw = defaultdict(list)
    trees = {w: device_tree(archive["tree_tokens"][:w], archive["tree_parents"][:w]) for w in (4, 8)}
    masks = {a: mx.array([1] * a + [0] * (8 - a), mx.uint8) for a in range(2, 9)}
    mx.eval(list(masks.values()))
    rng = np.random.default_rng(711)
    for rep in range(13):
        rng.shuffle(cases)
        for w, a in cases:
            c = cache_copy(cache)
            mx.synchronize()
            start = perf_counter()
            out = forward(trees[w], c, tap, masks[a] if w == 8 else None)
            host = millis(start)
            mx.eval(out)
            wall = millis(start)
            exp11.tgt.abort_tree(c, w)
            if rep >= 2:
                raw[w, a].append(dict(host_ms=host, total_ms=wall))
    return (
        {
            f"{w}/{a}": dict(median_ms=float(np.median([r["total_ms"] for r in rows])), samples=rows)
            for (w, a), rows in raw.items()
        },
        trees,
        masks,
    )


STAGES = (
    "embedding_setup",
    "dense_projections",
    "short_conv",
    "attention_core",
    "mega_moe",
    "controllers_residuals",
    "norm_head",
)


class StageTape:
    """Cut the real lazy graph at semantic boundaries. Preserve serial dependencies.

    Capture exact tensors once. A bypass substitutes a materialized tensor at the cut.
    An explicit dependency keeps every upstream group live across each bypass.
    """

    def __init__(self, mask):
        self.mask = mask
        self.reference = []
        self.begin(None)

    def check_mask(self, observed):
        assert observed is self.mask, "MegaMoE received a different mask"
        self.mask_visits += 1

    def begin(self, enabled):
        self.mask_visits = 0
        self.enabled = enabled
        self.index = 0
        self.previous = []
        self.counts = Counter()

    def cut(self, label, *values):
        arr = [x for x in values if x is not None]
        assert arr
        self.counts[label] += 1
        if self.enabled is None:
            self.reference.append((label, arr))
            replaced = arr
        else:
            tag, saved = self.reference[self.index]
            assert tag == label and len(arr) == len(saved)
            chosen = arr if label in self.enabled else saved
            replaced = mx.depends(chosen, self.previous) if self.previous else chosen
            self.previous = replaced
        self.index += 1
        result = iter(replaced)
        mapped = tuple(next(result) if x is not None else None for x in values)
        return mapped[0] if len(mapped) == 1 else mapped


@contextmanager
def record_boundaries(tape):
    """Add observers in memory to the pinned Python functions. Keep the native kernels."""
    import inspect
    from textwrap import dedent, indent as indent_source

    lm = exp11.tgt.model.language_model
    layers = lm.model.layers
    cut = tape.cut

    def annotated(stack, cls, edits):
        original = cls.__call__
        source = dedent(inspect.getsource(original))
        for needle, insert in edits:
            lines = source.splitlines()
            hits = [i for i, line in enumerate(lines) if line.strip() == needle]
            assert len(hits) == 1, (cls, needle, hits)
            i = hits[0]
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            lines.insert(i, indent + insert)
            source = "\n".join(lines)
        # Keep the production globals live, including row_mask_scope and patched fused kernels.
        bindings = inspect.getclosurevars(original).nonlocals | {"_cut": cut, "_check_mask": tape.check_mask}
        factory = (
            "def bind("
            + ", ".join(bindings)
            + "):\n"
            + indent_source(source, "    ")
            + "\n    return __call__"
        )
        local = {}
        exec(compile(factory, "<exp12b-in-memory-observer>", "exec"), original.__globals__, local)
        stack.enter_context(patch.object(cls, "__call__", local["bind"](**bindings)))

    def wrap_after(fn, label):
        def measured(*args, **kwargs):
            result = fn(*args, **kwargs)
            if isinstance(result, (tuple, list)):
                return cut(label, *result)
            return cut(label, result)

        return measured

    with ExitStack() as stack:
        # Build complete graphs before timing their evaluation. Measure native scheduling separately.
        stack.enter_context(patch.object(F, "SCHEDULE_EVERY", 0))
        # The sliding kernel combines two convolutions and head preparation.
        stack.enter_context(
            patch.object(T, "fused_kv_sconv_head_prep", wrap_after(T.fused_kv_sconv_head_prep, "short_conv"))
        )
        for cls in {type(layer.self_attn) for layer in layers}:
            annotated(
                stack,
                cls,
                [
                    (
                        'pack = self.__dict__.get("_turbo_qrsg") if length <= 16 else None',
                        'x, key_input, value_input = _cut("controllers_residuals", x, key_input, value_input)',
                    ),
                    (
                        "if self.is_sliding:",
                        'q_raw, k_raw, v_raw, r_raw, sinks, gate = _cut("dense_projections", q_raw, k_raw, v_raw, r_raw, sinks, gate)',
                    ),
                ],
            )
        for cls in {type(layer) for layer in layers}:
            annotated(
                stack,
                cls,
                [
                    ("rows = int(mlp_in.shape[1])", 'mlp_in = _cut("controllers_residuals", mlp_in)'),
                    ("gate = K._gate_f32(self.mlp)", "_check_mask(row_mask)"),
                    ("conv.advance(x.shape[1])", 'out = _cut("mega_moe", out)'),
                ],
            )
        for obj, name, label in (
            (F, "_dyn_sconv_step", "short_conv"),
            (F, "_sconv_step", "short_conv"),
        ):
            stack.enter_context(patch.object(obj, name, wrap_after(getattr(obj, name), label)))
        projections = {id(layer.self_attn.o_proj) for layer in layers}
        final = lm.model.final_input

        def observe(cls):
            original = cls.__call__

            def measured(module, *args, **kw):
                if id(module) in projections:
                    return cut("dense_projections", original(module, cut("attention_core", args[0]), **kw))
                result = original(module, *args, **kw)
                return cut("controllers_residuals", result) if module is final else result

            return measured

        for cls in {type(final), *(type(layer.self_attn.o_proj) for layer in layers)}:
            stack.enter_context(patch.object(cls, "__call__", observe(cls)))
        stack.enter_context(exp11.method(lm.model, "embed", wrap_after(lm.model.embed, "embedding_setup")))
        yield


def stage_profile(cache, tap, dt, mask):
    tape = StageTape(mask)
    counts = {}
    raw = defaultdict(list)
    rng = np.random.default_rng(1212)

    def graph(enabled):
        tape.begin(enabled)
        c = cache_copy(cache)
        logits, fused = forward(dt, c, tap, mask)
        assert tape.mask_visits == 48
        logits, fused = tape.cut("norm_head", logits, fused)
        exp11.tgt.abort_tree(c, dt.width)
        return logits, fused

    with record_boundaries(tape):
        reference = graph(None)
        mx.eval(reference, [a for _, a in tape.reference])
        counts = dict(tape.counts)
    native_cache = cache_copy(cache)
    actual = forward(dt, native_cache, tap, mask)
    try:
        assert all(mx.array_equal(a, b).item() for a, b in zip(actual, reference)), (
            "Native logits or taps differ"
        )
    finally:
        exp11.tgt.abort_tree(native_cache, dt.width)
    assert counts == dict(
        embedding_setup=1,
        controllers_residuals=97,
        dense_projections=96,
        short_conv=104,
        attention_core=48,
        mega_moe=48,
        norm_head=1,
    ), counts

    def native(deferred):
        c = cache_copy(cache)
        with ExitStack() as stack:
            if deferred:
                stack.enter_context(patch.object(F, "SCHEDULE_EVERY", 0))
            start = perf_counter()
            out = forward(dt, c, tap, mask)
            build = millis(start)
            mx.eval(out)
            total = millis(start)
        exp11.tgt.abort_tree(c, dt.width)
        return dict(total_ms=total, host_return_ms=build, post_return_ms=total - build)

    # Compare each case in randomized order within each block. Cases -1 and -2
    # use the uninstrumented engine with native and deferred dispatch, respectively.
    order = list(range(-2, len(STAGES) + 1))
    native_pairs = []
    for rep in range(19):
        rng.shuffle(order)
        pair = {}
        for n in order:
            mx.synchronize()
            if n < 0:
                pair["native" if n == -1 else "deferred"] = native(n == -2)
                continue
            with record_boundaries(tape):
                out = graph(set(STAGES[:n]))
                assert tape.index == len(tape.reference)
                start = perf_counter()
                mx.eval(out)
                elapsed = millis(start)
                if rep == 0:
                    assert all(mx.array_equal(a, b).item() for a, b in zip(out, reference))
            if rep >= 3:
                raw[n].append(elapsed)
        if rep >= 3:
            native_pairs.append(pair)
    # Means preserve additivity across randomized paired contrasts. The ladder
    # is independently sampled, so its residual can expose sampling or setup bias.
    values = [float(np.mean(raw[n])) for n in range(len(STAGES) + 1)]
    costs = {s: values[i + 1] - values[i] for i, s in enumerate(STAGES)}
    full = float(np.mean([p["native"]["total_ms"] for p in native_pairs]))
    deferred_build = float(np.mean([p["deferred"]["host_return_ms"] for p in native_pairs]))
    deferred_eval = float(np.mean([p["deferred"]["post_return_ms"] for p in native_pairs]))
    overhead = dict(
        empty_graph_eval_ms=values[0],
        deferred_graph_build_ms=deferred_build,
        native_schedule_effect_ms=full - deferred_build - deferred_eval,
        native_eval_minus_serial_eval_ms=deferred_eval - values[-1],
    )
    costs["dispatch_build_sync"] = sum(overhead.values())
    return dict(
        component_ms=costs,
        counts=counts,
        native_logits_and_taps_bit_exact=True,
        native_mask_visits=48,
        overhead=overhead,
        cumulative_stage_eval_samples_ms=dict(raw),
        native_and_deferred_samples=native_pairs,
        paired_verify_mean_ms=full,
        paired_residual_ms=full - sum(costs.values()),
        paired_residual_pct=100 * (full - sum(costs.values())) / full,
        conv_accounting=dict(
            sliding_kv_pairs=40,
            global_dynamic_kv_convs=16,
            attention_output_convs=48,
            moe_fused_convs=48,
            conv_states=192,
        ),
    )


def measure_floor(cache, tap, archive):
    raw, trees, masks = ladder(cache, tap, archive)
    profiles = {}
    for w, a in ((8, 8), (8, 4), (4, 4)):
        print("verify floor", w, a, flush=True)
        profile = stage_profile(cache, tap, trees[w], masks[a] if w == 8 else None)
        full = raw[f"{w}/{a}"]["median_ms"]
        total = sum(profile["component_ms"].values())
        profile.update(
            verify_tree_ms=full,
            sum_components_ms=total,
            residual_ms=full - total,
            residual_pct=100 * (full - total) / full,
        )
        profiles[f"{w}/{a}"] = profile
    return dict(
        ladder=raw,
        components=profiles,
        prefix=archive["prefix"],
        tree_tokens=archive["tree_tokens"],
        tree_parents=archive["tree_parents"],
        interpretation=[
            "One production greedy prefix at 198 tokens. Each sample starts from a fork of the same KV and conv state.",
            "W=8 masks keep the first active rows. W=4 uses the native hard-width path. The tree builder precedes verify_tree.",
            "Stage costs are marginal wall times for prebuilt MLX graphs on a serial dependency chain across all 48 visits.",
            "All cases use identical cut sites. Bypassed stages return frozen exact tensors with dependencies on previous stages. Outputs match at every stage count.",
            "Raw native and deferred forwards measure graph build and scheduling overlap. The serialized empty graph measures the residual evaluation cost.",
            "Paired mean accounting closes by construction. The separately warmed ladder median gives the independent residual. Shared-kernel and scheduling effects can give signed marginal costs.",
            "Dense includes the packed relation, sink and gate projections. Sliding KV convolution includes fused head prep. MegaMoE includes its inseparable MLP convolution.",
            "Attention core includes KV update, tree masking and packed attention or SDPA. The final group includes tap assembly, final norm and full target logits. FR-Spec applies to the drafter.",
        ],
    )


def buffer_arrays(cache):
    return [
        a
        for entry in cache
        for a in (entry.caches[0].keys, entry.caches[0].values, *entry.caches[1].cache)
        if isinstance(a, mx.array)
    ]


def commit_audit(cache, tap, archive):
    tokens = archive["tree_tokens"]
    # This geometry contains both requested paths, plus a length-matched contiguous control.
    dt = device_tree(tokens, [-1, 0, 1, 2, 1, 4, 0, 6])
    mask = mx.ones(W, mx.uint8)
    mx.eval(mask)
    paths = {"contiguous3": [0, 1, 2], "contiguous4": [0, 1, 2, 3], "side4": [0, 1, 4, 5]}
    modes = ["complete", "next_verify", "conv_only", "kv_only", "kv_without_zero"]
    order = [(k, mode) for k in paths for mode in modes if k == "side4" or mode != "kv_without_zero"]
    rng = np.random.default_rng(1213)
    samples = defaultdict(list)
    from mlx_dspark import inkling_cache as IC

    observed = {}
    for rep in range(15):
        rng.shuffle(order)
        for key, mode in order:
            path = paths[key]
            assert dt.to_host().path_to(path[-1]) == path
            c = cache_copy(cache)
            out = forward(dt, c, tap, mask)
            txn = exp11.tgt._txn
            mx.eval(out, [(k, v) for _, k, v in txn.kvs], [w for _, _, w in txn.convs], buffer_arrays(c))
            assert len(txn.convs) == 192 and len(txn.kvs) == 48
            if mode == "conv_only":
                txn.kvs = []
            if mode.startswith("kv_"):
                txn.convs = []
            if mode == "kv_without_zero":
                # A private counterfactual for attribution only. Discard the fork.
                for kv, _, _ in txn.kvs:
                    kv._dirty = getattr(kv, "_end", kv.offset) - W + len(path)
            mx.synchronize()
            with ExitStack() as observation:
                if rep == 0 and mode == "complete":
                    zeros = observation.enter_context(patch.object(IC, "_zeros", wraps=IC._zeros))
                start = perf_counter()
                exp11.tgt.commit_tree(c, path)
                host = millis(start)
                if mode == "next_verify":
                    # No fence after commit. This next target reads the committed KV and conv state.
                    logits, fused = forward(dt, c, tap, mask)
                    mx.eval(logits, fused)
                else:
                    mx.eval(buffer_arrays(c))
                wall = millis(start)
                if rep == 0 and mode == "complete":
                    observed[key] = dict(
                        zero_array_calls=zeros.call_count,
                        gathered_kv_visits=48 if key == "side4" else 0,
                        conv_states=192,
                        zero_rows=[call.args[1] for call in zeros.call_args_list],
                    )
                    assert zeros.call_count == (96 if key == "side4" else 0)
            if mode == "next_verify":
                exp11.tgt.abort_tree(c, W)
            if rep >= 4:
                samples[key, mode].append(dict(host_ms=host, end_to_end_ms=wall))
    medians = {
        key: {
            mode: {
                field: float(np.median([r[field] for r in samples[key, mode]]))
                for field in ("host_ms", "end_to_end_ms")
            }
            for k, mode in order
            if k == key
        }
        for key in paths
    }

    def delta(field, mode, control="contiguous3"):
        return medians["side4"][mode][field] - medians[control][mode][field]

    stages = {}
    for field in ("host_ms", "end_to_end_ms"):
        zero = medians["side4"]["kv_only"][field] - medians["side4"]["kv_without_zero"][field]
        conv = delta(field, "conv_only")
        kv_ex_zero = delta(field, "kv_only") - zero
        full = delta(field, "complete")
        stages[field] = dict(
            conv_gathers_delta=conv,
            kv_trim_gather_update_delta_excluding_zero=kv_ex_zero,
            dirty_sink_zero_increment=zero,
            measured_full_delta=full,
            residual=full - conv - kv_ex_zero - zero,
        )
    return dict(
        paths=paths,
        tree_tokens=tokens,
        tree_parents=dt.to_host().parent,
        observed=observed,
        medians=medians,
        decomposition=stages,
        samples={k: {mode: samples[k, mode] for key, mode in order if key == k} for k in paths},
        next_verify_delta_ms=delta("end_to_end_ms", "next_verify"),
        equal_length_full_delta_ms=delta("end_to_end_ms", "complete", "contiguous4"),
        methodology="Full commit includes all cache buffers through GPU completion. The next-verify case runs without a commit fence. Conv and KV subgroups run on private forks. A KV-only control suppresses only the dirty-sink rewrite and never feeds another round.",
    )


def on_real_prefix(fn):
    """Enter the same generation scopes, greedy trajectory and 198-token cache as Experiment 11."""
    archive = read(exp11.ARCHIVE / "denominator_audit.json")
    result = []
    original = exp11.tgt.verify_tree

    class Captured(Exception):
        pass

    def visit(dt, cache, tap):
        if exp11.inkling_offset(cache) == len(archive["prefix"]):
            tree = dt.to_host()
            assert tree.tokens == archive["tree_tokens"] and tree.parent == archive["tree_parents"]
            mx.eval(buffer_arrays(cache))
            # Shadow calls must see the underlying verifier.
            with exp11.method(exp11.tgt, "verify_tree", original):
                result.append(fn(cache, tap, archive))
            raise Captured
        return original(dt, cache, tap)

    cfg = exp11.Config()
    exp11.warm(cfg)
    try:
        with exp11.method(exp11.tgt, "verify_tree", visit), exp11.configured(cfg):
            exp11.generate(cfg, exp11.prompts[exp11.CHAT], None, 256)
    except Captured:
        pass
    finally:
        exp11.tgt.reset_spec()
    assert len(result) == 1
    return result[0]


def frequencies():
    rows = []
    target = exp11.tgt
    original = target.commit_tree
    for name, direct in [(name, False) for name in (exp11.CHAT, *exp11.OTHERS)] + [(exp11.CHAT, True)]:
        for temp in (0.0, 1.0):
            cfg = exp11.Config(temp=temp)
            exp11.warm(cfg, name, direct)
            for seed in SEEDS if temp else (None,):
                ids = exp11.prompts[name] + (exp11.suffix if direct else [])
                events, stamps = [], []

                def callback(**kw):
                    stamps.append(perf_counter())

                def commit(cache, path):
                    start = perf_counter()
                    original(cache, path)
                    events.append(
                        dict(
                            path=list(path),
                            side=list(path) != list(range(len(path))),
                            commit_host_ms=millis(start),
                        )
                    )

                with exp11.configured(cfg), exp11.method(target, "commit_tree", commit):
                    r = exp11.generate(cfg, ids, seed, 256, callback)
                assert len(events) == len(stamps) == r.num_rounds
                for event, before, after in zip(events, stamps, stamps[1:]):
                    event["to_next_callback_ms"] = (after - before) * 1000
                if not direct and (name, seed) in exp11.baseline:
                    assert r.token_ids == exp11.baseline[name, seed]
                if direct:
                    assert r.token_ids.count(exp11.special["thinking"]) == 0
                rows.append(
                    dict(
                        workload=name,
                        direct=direct,
                        T=temp,
                        seed=seed,
                        rounds=len(events),
                        side=sum(e["side"] for e in events),
                        events=events,
                        generated_tokens=r.num_tokens,
                        decode_ms=r.decode_seconds * 1000,
                    )
                )
            print("commit frequency", name, direct, temp, flush=True)
    return rows


def prices(rows, baseline, live_geometry, floor, observations, direct):
    cohort = [
        r for r in observations if r["workload"] == exp11.CHAT and r["direct"] == direct and r["T"] == 1.0
    ]
    measured_ms = sum(r["decode_ms"] for r in cohort) / sum(r["rounds"] for r in cohort)

    def verify_cost(row):
        return (
            sum(floor["ladder"][f"8/{a}"]["median_ms"] * n for a, n in row["active_histogram"].items())
            / row["trees"]
        )

    base_cost = verify_cost(baseline)
    nonverify = measured_ms - verify_cost(live_geometry)
    base_tps = 1000 * baseline["E_committed"] / (nonverify + base_cost)
    for row in rows.values():
        cost = verify_cost(row)
        row.update(
            delta_E_committed=row["E_committed"] - baseline["E_committed"],
            verify_ms=cost,
            predicted_round_ms=nonverify + cost,
            estimated_nonverify_ms=nonverify,
            baseline_measured_round_ms=measured_ms,
        )
        row["predicted_tps"] = 1000 * row["E_committed"] / row["predicted_round_ms"]
        row["delta_predicted_tps"] = row["predicted_tps"] - base_tps
        row["passes_bar"] = (
            row["delta_E_committed"] >= 0.1
            and row["delta_predicted_tps"] >= 3.0
            and row["active_rows"] <= baseline["active_rows"]
        )


def sweep_configs(slots):
    return list(
        dict.fromkeys(
            [
                *(Config(slots, prop_scale=s, max_branch=b) for s in (0.85, 1.0, 1.15, 1.30) for b in (2, 3)),
                *(Config(slots, prop_scale_sib2=s) for s in (1.0, 1.15, 1.30, 1.50)),
                *(Config(slots, sib_bonus=b) for b in (0.50, 0.85, 1.0, 1.35)),
            ]
        )
    )


def cross_configs(rows, slots):
    base = rows[Config(slots)]

    def best(group):
        return max(group, key=lambda c: rows[c]["E_committed"])

    bonus = best(
        [
            c
            for c in rows
            if c.slots == slots and c.prop_scale == 0.85 and c.prop_scale_sib2 is None and c.max_branch == 2
        ]
    ).sib_bonus
    proposed = []
    for sibling in (False, True):
        choices = [
            c
            for c in rows
            if c.slots == slots
            and (c.prop_scale_sib2 is not None) == sibling
            and c.max_branch == 2
            and c.sib_bonus == 1.35
        ]
        c = best(choices)
        if rows[c]["E_committed"] > base["E_committed"]:
            proposed.append(Config(**(asdict(c) | {"sib_bonus": bonus})))
    return proposed


def ranking(rows, slots):
    base = Config(slots)
    chosen = []
    # Collapse identical measured arms. Branch 3 can duplicate the default or a winner.
    fingerprints = set()
    for c in [
        base,
        *sorted(
            (c for c in rows if c.slots == slots and c != base),
            key=lambda c: rows[c]["E_committed"],
            reverse=True,
        ),
    ]:
        signature = tuple(
            rows[c][k]
            for k in (
                "E_committed",
                "active_rows",
                "active_max_depth",
                "sib2_reach_rate",
                "sib2_cond_accept_rate",
            )
        )
        if signature not in fingerprints:
            fingerprints.add(signature)
            chosen.append(c)
        if len(chosen) == 3:
            break
    return chosen


def export_rows(rows):
    return [dict(config=asdict(c), **r) for c, r in rows.items()]


def frequency_report(rows, micro):
    incremental = micro["decomposition"]["end_to_end_ms"]["measured_full_delta"]
    out = []
    for name, direct, temp in dict.fromkeys((r["workload"], r["direct"], r["T"]) for r in rows):
        group = [r for r in rows if (r["workload"], r["direct"], r["T"]) == (name, direct, temp)]
        events = [e for r in group for e in r["events"]]
        n, side = len(events), sum(e["side"] for e in events)
        ratio = side / n
        timing = {}
        for branch in (False, True):
            times = [
                e["to_next_callback_ms"] for e in events if e["side"] == branch and "to_next_callback_ms" in e
            ]
            timing["side" if branch else "contiguous"] = dict(
                intervals=len(times),
                mean_ms=float(np.mean(times)) if times else None,
                median_ms=float(np.median(times)) if times else None,
            )
        out.append(
            dict(
                workload=name,
                direct=direct,
                T=temp,
                rounds=n,
                side=side,
                frequency=ratio,
                upper_bound_ms_per_round=ratio * max(0.0, incremental),
                callback_intervals=timing,
            )
        )
    return out


def main():
    start_lock = environment()
    ast.parse(SCRIPT.read_text())
    folder = EXPERIMENT / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-exp12b-probes")
    old_runs = [f for f in (ROOT / "experiments").glob("*/runs/**/*") if f.is_file()]

    def manifest():
        h = hashlib.sha256()
        for f in sorted(old_runs):
            h.update(str(f.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
        return h.hexdigest()

    old_digest = manifest()
    folder.mkdir(exist_ok=False)
    cmd = ["env", "HF_HUB_OFFLINE=1", str(PYTHON), "-B", str(SCRIPT)]
    meta = dict(
        start_lock=start_lock,
        previous_run_files=len(old_runs),
        previous_runs_sha256_before=old_digest,
        project_head=git("rev-parse", "HEAD", cwd=ROOT),
        command=shlex.join(cmd),
        python=sys.version,
        executable=sys.executable,
        mlx=version("mlx"),
        numpy=version("numpy"),
        device=mx.device_info(),
        host_start=exp11.prior.host(),
        ast_parse=True,
        script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
    )

    def checkpoint(stage):
        meta["stage"] = stage
        save(folder, "runtime", meta)
        print(stage, folder, flush=True)

    try:
        checkpoint("load")
        exp11.init()
        global DIRECT_IDS
        DIRECT_IDS = {
            r["seed"]: r["token_ids"]
            for r in read(FOLLOWUP / "channel_split.json")["direct"]
            if r["workload"] == exp11.CHAT and r["seed"] in SEEDS
        }
        assert TS.metal_tree_enabled() and os.environ["MLX_DSPARK_INKLING_MXFP8_TO_NVFP4"] == "0"
        meta["turbo"] = exp11.tgt.inkling_turbo
        archive = read(FOLLOWUP / "t1_proposal_calibration.json")["fixed_prefix"]
        seeds = archive["seeds"]
        assert tuple(row["seed"] for row in seeds) == SEEDS and sum(len(s["rounds"]) for s in seeds) == 272
        checkpoint("parity")
        _, checks, legacy_runs = replay([Config(7), Config(5)], seeds, parity=True)
        archived = archive["pooled"][1]["E_committed"]
        for check in checks.values():
            assert check["trees"] == 2176 and check["max_abs_E_sim_vs_kernel"] < 1e-5
        primary = checks[Config(7)]
        assert abs(primary["E_kernel"] - archived) < 1e-5 and primary["max_abs_E_vs_archive"] < 1e-5, primary
        result = dict(
            validation={str(c.slots): r for c, r in checks.items()},
            archived_E=archived,
            legacy_prefixes=legacy_runs,
            priority_method="D-Cut uses the fixed reference distribution. Each draw and its stored child_q use the same eligible proposal distribution. Scheduling uses the proposal mass.",
            alpha=TS.SAMPLED_TREE_ALPHA,
            tau=float(TS.dcut_tau_t1()),
            gamma=float(TS.dcut_depth_gamma_t1()),
            numeric_method="NumPy tree, float32 pair reductions, exclusive SIMD prefix plus lane. Only the scalar Metal precise::exp function supplies lookup values.",
            slots_note="The archived baseline has S=7. The S=5 control truncates the same recorded seven-slot lattice. Each geometry has its own matched Metal default.",
            sibling_metrics="Reach is the probability of at least one sibling-2 test. Tests per tree also counts repeated tests. Zero residual and conditional acceptance use test probability weights.",
            forecast="Price the complete active-row histogram with the measured W=8 ladder. Anchor non-verify time to pooled live default T=1 round time in the same channel.",
        )
        save(folder, "decoupled_t1_replay", result)
        checkpoint("verify and commit")
        floor, micro = on_real_prefix(lambda c, t, a: (measure_floor(c, t, a), commit_audit(c, t, a)))
        observations = frequencies()
        frequency = frequency_report(observations, micro)
        save(
            folder,
            "verify_floor_and_commit",
            dict(verify=floor, commit=micro, frequency=frequency, frequency_runs=observations),
        )
        checkpoint("proposal sweeps")
        configs = [c for slots in (7, 5) for c in sweep_configs(slots)]
        rows, _, _ = replay(configs, seeds)
        extra = list(dict.fromkeys(c for s in (7, 5) for c in cross_configs(rows, s) if c not in rows))
        if extra:
            more, _, _ = replay(extra, seeds)
            rows.update(more)
        selected = [c for s in (7, 5) for c in ranking(rows, s)]
        direct, _, direct_runs = replay(selected, seeds, direct=True)
        for slots in (7, 5):
            for group, vis in [(rows, False), (direct, True)]:
                prices(
                    {c: r for c, r in group.items() if c.slots == slots},
                    group[Config(slots)],
                    group[Config(7)],
                    floor,
                    observations,
                    vis,
                )
        result.update(legacy=export_rows(rows), direct=export_rows(direct), direct_prefixes=direct_runs)
        save(folder, "decoupled_t1_replay", result)
        max_savings = max(r["upper_bound_ms_per_round"] for r in frequency)
        summary = dict(
            proposal_bar=dict(
                delta_tokens_per_round=0.10,
                delta_predicted_tps=3.0,
                active_rows="at or below same-geometry default",
            ),
            proposal_by_slots={},
            commit_bar_ms_per_round=1.5,
            max_observed_commit_upper_bound_ms_per_round=max_savings,
            commit_decision="GO" if max_savings >= 1.5 else "NO-GO",
            verify_residuals={
                k: {n: v[n] for n in ("verify_tree_ms", "residual_ms", "residual_pct")}
                for k, v in floor["components"].items()
            },
        )
        for s in (7, 5):
            best = ranking(rows, s)[1]
            summary["proposal_by_slots"][str(s)] = dict(
                legacy="GO" if any(r["passes_bar"] for c, r in rows.items() if c.slots == s) else "NO-GO",
                direct="GO" if any(r["passes_bar"] for c, r in direct.items() if c.slots == s) else "NO-GO",
                best_legacy=export_rows({best: rows[best]})[0],
                selected_direct=export_rows({c: r for c, r in direct.items() if c.slots == s}),
            )
        summary["baseline_proposal_decision"] = summary["proposal_by_slots"]["7"]["legacy"]
        save(folder, "summary", summary)
        checkpoint("complete")
    except BaseException as error:
        meta.update(failed_stage=meta["stage"], failure=type(error).__name__, stage="incomplete")
        raise
    finally:
        meta.update(
            previous_runs_sha256_after=manifest(),
            end_lock=environment(),
            host_end=exp11.prior.host(),
            warmups=exp11.WARM_LOG,
            host_checks=exp11.CHECKS,
            ast_parse=isinstance(ast.parse(SCRIPT.read_text()), ast.Module),
        )
        save(folder, "runtime", meta)
        assert old_digest == meta["previous_runs_sha256_after"]


if __name__ == "__main__":
    main()
