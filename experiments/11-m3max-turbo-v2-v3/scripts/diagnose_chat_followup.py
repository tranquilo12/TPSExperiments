"""Targeted Turbo v3 chat diagnostics. Run on one offline GPU."""

import ast
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import re
from statistics import mean, median, stdev
import sys
import time
from unittest.mock import patch

# Keep imports read-only in the protected engine checkout.
# ruff: noqa: E402
sys.dont_write_bytecode = True
import mlx.core as mx
import numpy as np
from mlx_dspark import dflash_model as DM, generate as G, tree_sampling as TS
from mlx_dspark import inkling_fused as F, inkling_turbo as T
from bench_m3max_turbo2 import build_throughput_prompts, format_prompt, wait_quiet_host
from quality_stack import EXPERIMENT, load_v3
import diagnose_chat_throughput as prior

ARCHIVE = EXPERIMENT / "runs/20261130T184456Z-chat-diagnosis"
SEEDS = (42, 137, 999, 2025, 7777)
REPS = (137, 999, 2025)
ARMS = tuple(itertools.product((0.85, 1.0, 1.15), (1, 2, 3)))
CHAT = "chat_prose"
OTHERS = ("short_code", "long_code", "math_reasoning")
DEFAULT = (0.85, 3)
WARMED = {}
CHECKS = []
WARM_LOG = []


def manifest():
    return {
        str(p.relative_to(prior.ROOT)): prior.digest(p.read_bytes())
        for p in sorted(ARCHIVE.rglob("*"))
        if p.is_file()
    }


def check_host():
    load = wait_quiet_host(max_load=15)
    h = prior.host()
    CHECKS.append(h)
    therm = h["thermal"].lower()
    warning = any(
        "warning level" in s and "no " not in s and not re.search(r"\b(normal|nominal|0)\b", s)
        for s in therm.splitlines()
    )
    limited = any(int(x) < 100 for x in re.findall(r"(?:speed_limit|scheduler_limit)\s*=\s*(\d+)", therm))
    if max(load, h["load"][0]) > 15 or limited or warning:
        raise RuntimeError(f"Host stop condition {h}")
    return h


def save(name, obj):
    path = folder / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class Config:
    temp: float = 0.0
    cap: int = 7
    tree: int | None = 0
    nodes: int = 0
    dcut: int = 1
    tau: float = 0.20
    scale: float = 0.85
    branch: int = 3
    sampled: bool = True


@contextmanager
def proposal(scale, branch, enabled):
    original = TS.device_sampled_tree

    def configured(*args, **kwargs):
        return original(*args, **dict(kwargs, proposal_temp_scale=scale, max_branch=branch))

    with (
        patch.object(TS, "SAMPLED_TREE_ENABLED", enabled),
        patch.object(TS, "device_sampled_tree", configured),
    ):
        yield


@contextmanager
def configured(c):
    with (
        prior.settings(
            MLX_DSPARK_DCUT=c.dcut,
            MLX_DSPARK_DCUT_TAU_T0=c.tau,
            MLX_DSPARK_DCUT_GAMMA_T0=1.0,
            MLX_DSPARK_TREE_NODES_T0=c.nodes,
            MLX_DSPARK_TREE_NODES_T1=0,
            MLX_DSPARK_FRSPEC=1,
        ),
        proposal(c.scale, c.branch, c.sampled),
    ):
        yield


def warm_shape(key, run_fn):
    if key not in WARMED:
        check_host()
        result = run_fn(16)
        assert result.num_rounds > 0
        mx.synchronize()
        mx.clear_cache()
        WARMED[key] = len(WARM_LOG)
        WARM_LOG.append(
            dict(
                id=WARMED[key],
                key=key,
                max_new_tokens=16,
                rounds=result.num_rounds,
                utc=prior.utc().isoformat(),
            )
        )
    return WARMED[key]


def generate(c, ids, seed, budget, callback=None):
    return G.dflash_generate(
        tgt,
        tok,
        draft,
        prompt_ids=ids,
        max_new_tokens=budget,
        max_draft_tokens=c.cap,
        temperature=c.temp,
        tree=c.tree,
        seed=seed,
        top_p=1.0,
        top_k=0,
        lookup_drafts=False,
        on_round=callback,
    )


def warm(c, name=CHAT, direct=False):
    ids = prompts[name] + (suffix if direct else [])
    key = (
        c.temp,
        c.cap,
        c.tree,
        c.nodes or c.cap,
        bool(c.dcut and (c.tau if not c.temp else 0.08)),
        True,
        c.sampled,
        c.branch,
        c.scale,
        name,
        direct,
    )
    with configured(c):
        return warm_shape(key, lambda budget: generate(c, ids, 137 if c.temp else None, budget))


def timed(c, name=CHAT, seed=None, budget=256, direct=False, trace=False):
    warm_id = warm(c, name, direct)
    check_host()
    ids = prompts[name] + (suffix if direct else [])
    events = []
    cumulative = 1

    def callback(**kw):
        nonlocal cumulative
        stamp = time.time()
        cumulative += kw["committed"]
        events.append(dict(time=stamp, raw_end=cumulative, **kw))

    with configured(c):
        call = time.time()
        r = generate(c, ids, seed, budget, callback if trace else None)
    row = dict(
        config=asdict(c),
        workload=name,
        seed=seed,
        warmup_id=warm_id,
        generated_tokens=r.num_tokens,
        num_rounds=r.num_rounds,
        decode_s=r.decode_seconds,
        decode_tps=r.decode_tokens_per_sec,
        ms_per_round=1000 * r.decode_seconds / r.num_rounds,
        mean_accept_len=r.mean_accept_len,
        token_ids=r.token_ids,
    )
    if trace:
        err = events[-1]["time"] - (call + r.seconds)
        assert abs(err) < 0.05, err
        start = call + r.prefill_seconds
        pos = 1
        for ev in events:
            end = min(ev["raw_end"], r.num_tokens)
            ev.update(start=pos, end=end, ms=(ev["time"] - start) * 1000)
            start, pos = ev["time"], end
        assert pos == r.num_tokens and len(events) == r.num_rounds
        row.update(
            t_call=call,
            prefill_seconds=r.prefill_seconds,
            seconds=r.seconds,
            last_round_clock_error_s=err,
            events=events,
        )
    return row


def identity(row, ref):
    return prior.identity(row["token_ids"], ref)


def sweeps():
    caps = [Config(cap=k, dcut=d) for k in range(3, 8) for d in (1, 0)]
    caps += [Config(cap=k, tree=None) for k in (4, 7)]
    widths = [Config(nodes=n, tau=t) for n in (7, 9, 10, 11) for t in (0.06, 0.10, 0.14, 0.20)]
    widths.append(Config(nodes=12, tau=0.10))
    assert F.PACKED_MAX_ROWS == 12 and tgt.tree_max_nodes >= 12
    for c in caps + widths:
        warm(c)
    rows, confirm = [], []
    for group, configs in (("cap", caps), ("width", widths)):
        for c in configs:
            row = timed(c)
            row.update(group=group, baseline_identity=identity(row, baseline[CHAT, None]))
            rows.append(row)
    for row in rows:
        if row["decode_tps"] > 96:
            c = Config(**row["config"])
            for name in (CHAT, *OTHERS):
                repeat = timed(c, name)
                repeat.update(
                    trigger_index=rows.index(row), baseline_identity=identity(repeat, baseline[name, None])
                )
                confirm.append(repeat)
    monotonic = {}
    for d in (0, 1):
        ms = [
            r["ms_per_round"]
            for r in rows
            if r["group"] == "cap" and r["config"]["dcut"] == d and r["config"]["tree"] == 0
        ]
        monotonic[d] = dict(ms=ms, nondecreasing=all(a <= b for a, b in zip(ms, ms[1:])))
    edge = [r for r in rows if r["config"]["nodes"] in (11, 12) and r["config"]["tau"] == 0.10]
    return dict(
        runs=rows,
        confirmations=confirm,
        monotonic_by_dcut=monotonic,
        W13_minus_W12_ms=edge[1]["ms_per_round"] - edge[0]["ms_per_round"],
        W13_minus_W12_tps=edge[1]["decode_tps"] - edge[0]["decode_tps"],
        all_greedy_identical=all(r["baseline_identity"]["identical"] for r in rows + confirm),
    )


def phase(events, lo, hi):
    tokens, rounds, ms = 0, 0.0, 0.0
    for ev in events:
        overlap = max(0, min(ev["end"], hi) - max(ev["start"], lo))
        if overlap:
            fraction = overlap / (ev["end"] - ev["start"])
            tokens += overlap
            rounds += fraction
            ms += ev["ms"] * fraction
    return dict(
        interval=[lo, hi],
        tokens=tokens,
        round_equivalents=rounds,
        elapsed_ms=ms,
        committed_per_round=tokens / rounds if rounds else None,
        ms_per_round=ms / rounds if rounds else None,
        tps=1000 * tokens / ms if ms else None,
    )


def channels():
    names = (CHAT, *extra)
    out = {}
    for direct in (False, True):
        runs = []
        for name, seed in [(n, None) for n in names] + [(CHAT, s) for s in (SEEDS if direct else REPS)]:
            row = timed(
                Config(temp=float(seed is not None)), name, seed, 256 if direct else 768, direct, True
            )
            ids, ev = row["token_ids"], row["events"]
            end = len(ids)
            markers = {k: [i for i, t in enumerate(ids) if t == v] for k, v in special.items()}
            row.update(markers=markers, decoded_snippet=tok.decode(ids[:80], skip_special_tokens=False))
            if direct:
                row.update(
                    zero_thinking=not markers["thinking"],
                    prompt_tail=tok.decode((prompts[name] + suffix)[-12:], skip_special_tokens=False),
                    early_late=[phase(ev, 1, min(128, end)), phase(ev, min(128, end), end)],
                )
            else:
                visible = next(iter(markers["text"]), None)
                thinking = next(iter(markers["thinking"]), None)

                def channel_end(marker):
                    return min((i for loc in markers.values() for i in loc if i > marker), default=end)

                echo_end = min(
                    64,
                    end,
                    channel_end(thinking) if thinking is not None else end,
                    visible if visible is not None else end,
                )
                row.update(
                    text_marker_index=visible,
                    phases=dict(
                        prompt_echo=phase(ev, 1, echo_end),
                        steady_thinking=phase(ev, max(64, thinking + 1), max(64, channel_end(thinking)))
                        if thinking is not None
                        else phase(ev, 0, 0),
                        visible_answer=phase(ev, visible + 1, channel_end(visible))
                        if visible is not None
                        else phase(ev, end, end),
                    ),
                )
                row["unassigned_decode_tokens"] = end - 1 - sum(x["tokens"] for x in row["phases"].values())
                if name == CHAT:
                    row["first_256_match_archive"] = ids[:256] == baseline[name, seed]
            runs.append(row)
        out["direct" if direct else "long"] = runs
    out.update(
        marker_ids=special,
        suffix_ids=suffix,
        suffix=tok.decode(suffix, skip_special_tokens=False),
        method="Token 0 comes from prefill. Intervals are zero-based and half-open. Crossing rounds share time in proportion to emitted tokens. The first 63 decode tokens define the prompt-echo window. Channel delimiters outside that window are unassigned.",
    )
    return out


def aggregate(rows):
    pooled = prior.pooled(rows)
    stats = {
        k: dict(mean=mean(r[k] for r in rows), sd=stdev(r[k] for r in rows))
        for k in ("decode_tps", "ms_per_round", "mean_accept_len")
    }
    return dict(pooled=pooled, arithmetic=stats)


def calibration():
    configs = [Config(temp=1.0, scale=s, branch=b) for s, b in ARMS] + [Config(temp=1.0, sampled=False)]
    for c in configs:
        warm(c)

    def group(c, name):
        rows = [timed(c, name, s) for s in SEEDS]
        return dict(config=asdict(c), workload=name, runs=rows, **aggregate(rows))

    groups = [group(c, CHAT) for c in configs]
    default = groups[ARMS.index(DEFAULT)]
    winners = [
        g
        for g in groups[:-1]
        if max(g["pooled"][k] - default["pooled"][k] for k in ("tps", "arithmetic_mean_tps")) >= 2.0
    ]
    collateral = []
    if winners:
        for name in OTHERS:
            for g in [default, *winners]:
                collateral.append(group(Config(**g["config"]), name))
    return dict(groups=groups, winners=[g["config"] for g in winners], collateral=collateral)


def init():
    global tgt, tok, draft, prompts, extra, special, suffix, baseline
    tgt, tok, draft = load_v3()
    assert Path(G.__file__).resolve().is_relative_to(prior.ENGINE)
    extra = prior.read(ARCHIVE / "sweeps_and_generalization.json")["extra_prompts"]
    prompts = {n: format_prompt(tok, p) for n, p in (build_throughput_prompts() | extra).items()}
    strings = dict(
        model="<|message_model|>",
        text="<|content_text|>",
        thinking="<|content_thinking|>",
        end="<|end_message|>",
    )
    special = {k: tok.convert_tokens_to_ids(s) for k, s in strings.items()}
    assert all(tok.decode([special[k]], skip_special_tokens=False) == s for k, s in strings.items())
    suffix = [special["model"], special["text"]]
    assert all(
        tok.decode(ids + suffix, skip_special_tokens=False).endswith(
            strings["end"] + strings["model"] + strings["text"]
        )
        for ids in prompts.values()
    )
    baseline = {
        (r["workload"], r["seed"]): r["token_ids"] for r in prior.read(ARCHIVE / "baseline.json")["runs"]
    }


def main():
    global folder
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", type=Path)
    parser.add_argument("--timed-only", action="store_true")
    parser.add_argument("--resume-audit", type=Path)
    args = parser.parse_args()
    if args.verify_only:
        folder = args.verify_only.resolve()
        assert folder.parent == EXPERIMENT / "runs" and folder.name.endswith("-chat-followup")
        verify_run()
        return
    folder = args.resume_audit or (
        EXPERIMENT / "runs" / (prior.utc().strftime("%Y%m%dT%H%M%SZ") + "-chat-followup")
    )
    if args.resume_audit:
        assert folder.resolve().parent == EXPERIMENT / "runs" and folder.name.endswith("-chat-followup")
        meta = prior.read(folder / "runtime.json")
        assert meta["source_manifest"] == manifest()
        WARM_LOG.extend(meta["warmups"])
        CHECKS.extend(meta["host_checks"])
    else:
        folder.mkdir(exist_ok=False)
        meta = dict(
            source_manifest=manifest(),
            diff_sha256_before=prior.engine_hash(),
            main_head=prior.command("git", "rev-parse", "HEAD"),
            engine_head=prior.command("git", "-C", prior.ENGINE, "rev-parse", "HEAD"),
            versions={k: version(k) for k in ("mlx", "mlx-vlm", "mlx-dspark", "numpy", "transformers")},
            executable=sys.executable,
            device=mx.device_info(),
            host_start=prior.host(),
            invocations=[],
        )
    print(folder, flush=True)
    meta["invocations"].append(dict(argv=sys.argv, script_sha256=prior.digest(Path(__file__).read_bytes())))
    try:
        assert prior.engine_hash() == meta["diff_sha256_before"]
        check_host()
        init()
        meta.update(
            turbo=tgt.inkling_turbo,
            selector_top_k=draft.candidate_selector.top_k,
            packed_max_rows=F.PACKED_MAX_ROWS,
            tree_max_nodes=tgt.tree_max_nodes,
            warm_key_fields=[
                "temperature",
                "cap",
                "tree",
                "tree_nodes",
                "dcut_nonzero",
                "frspec",
                "sampled_tree_enabled",
                "max_branch",
                "proposal_temp_scale",
                "workload",
                "direct_suffix",
            ],
        )
        if not args.resume_audit:
            for name, fn in (
                ("warmed_sweeps", sweeps),
                ("channel_split", channels),
                ("t1_proposal_calibration", calibration),
            ):
                print(name, flush=True)
                save(name + ".json", fn())
                meta.update(warmups=WARM_LOG, host_checks=CHECKS)
                save("runtime.json", meta)
        if not args.timed_only:
            audit_and_summarize()
        check_host()
    finally:
        ast.parse(Path(__file__).read_text())
        meta.update(
            host_end=prior.host(),
            host_checks=CHECKS,
            warmups=WARM_LOG,
            diff_sha256_after=prior.engine_hash(),
            source_manifest_after=manifest(),
            script_sha256=prior.digest(Path(__file__).read_bytes()),
        )
        save("runtime.json", meta)
        assert meta["source_manifest"] == meta["source_manifest_after"]
    if not args.timed_only:
        verify_run()


@contextmanager
def method(obj, name, replacement):
    """Patch an instance without MLX Module parameter registration."""
    missing = object()
    old = vars(obj).get(name, missing)
    object.__setattr__(obj, name, replacement)
    try:
        yield
    finally:
        if old is missing:
            object.__delattr__(obj, name)
        else:
            object.__setattr__(obj, name, old)


def tree_expectation(at, parents, mask, qs, indices):
    # Integrate every verifier path, conditional on this concrete proposal tree.
    # The chance of testing a sibling includes its parent's reach probability.
    reach = np.zeros(len(parents))
    reach[0] = 1.0
    tested = np.zeros(3)
    zero = np.zeros(3)
    accepted = np.zeros(3)
    for parent in range(len(parents)):
        mass = at[parent].astype(np.float64)
        outside = max(0.0, 1.0 - float(mass.sum()))
        remaining = reach[parent]
        kids = [i for i in range(1, len(parents)) if parents[i] == parent and mask[i]]
        for pos, child in enumerate(kids):
            idx, q = indices[child], qs[child].astype(np.float64)
            if q[idx] <= 0:
                continue
            p = mass[idx]
            prob = min(1.0, float(p / q[idx]))
            residual = np.maximum(0.0, mass - q)
            z = residual.sum() + outside
            if z <= 1e-12:
                prob = 1.0
            tested[pos] += remaining
            zero[pos] += remaining * float(p <= 0.0)
            reach[child] = remaining * prob
            accepted[pos] += reach[child]
            remaining *= 1.0 - prob
            if remaining <= 0:
                break
            mass, outside = residual / z, outside / z
    return float(reach.sum()), tested, zero, accepted


def inkling_offset(cache):
    offsets = {int(layer.caches[0].offset) for layer in cache}
    assert len(offsets) == 1
    return offsets.pop()


def conv_state_ids(cache):
    return tuple(tuple(map(id, layer.caches[1].cache)) for layer in cache)


def replay_round(seed, index, cand, scores, anchor, cache, tap, original_verify):
    import struct

    # A fixed MLX key gives each arm the same uniform vector for a trial.
    # Using an explicit key leaves the live trajectory's MLX RNG alone.
    uniform = mx.random.uniform
    memo = {}
    results = []
    offset = inkling_offset(cache)
    conv_ids = conv_state_ids(cache)
    rng_before = np.array(mx.random.state[0], copy=True)
    for scale, branch in ARMS:
        expected, active, depths, active_depths = [], [], [], []
        totals = np.zeros((3, 3))
        for trial in range(8):
            payload = struct.pack(">III", seed, index, trial)
            key = mx.random.key(int.from_bytes(hashlib.sha256(payload).digest()[:4], "big"))
            with patch.object(mx.random, "uniform", lambda *a, **kw: uniform(*a, **kw, key=key)):
                dt, q, ci, pc = TS.device_sampled_tree(
                    cand,
                    scores,
                    7,
                    anchor,
                    1.0,
                    conv_k=tgt._tree_conv_k(),
                    proposal_temp_scale=scale,
                    max_branch=branch,
                )
            mx.eval(dt.tokens, dt.parent, dt.depth, dt.row_mask, q, ci, pc)
            parents, mask, depth = dt.parent.tolist(), dt.row_mask.tolist(), dt.depth.tolist()
            # Reuse logits only for identical ordered trees, masks and candidate maps on this prefix.
            signature = (tuple(dt.tokens.tolist()), tuple(parents), tuple(mask), np.asarray(pc).tobytes())
            if signature not in memo:
                with T.row_mask_scope(dt.row_mask):
                    logits, _ = original_verify(dt, cache, tap)
                try:
                    p = mx.softmax(logits[0].astype(mx.float32), axis=-1)
                    at = mx.take_along_axis(p, pc, axis=-1)
                    memo[signature] = np.array(at, copy=True)
                finally:
                    tgt.abort_tree(cache, dt.width)
                assert inkling_offset(cache) == offset and conv_state_ids(cache) == conv_ids
            e, tests, zeros, accepts = tree_expectation(
                memo[signature], parents, mask, np.asarray(q), np.asarray(ci)
            )
            expected.append(e)
            totals += np.stack((tests, zeros, accepts))
            active.append(sum(mask))
            depths.append(max(depth))
            active_depths.append(max(d for d, m in zip(depth, mask) if m))
        results.append(
            dict(
                scale=scale,
                max_branch=branch,
                E_committed=mean(expected),
                E_committed_trials=expected,
                active_rows=mean(active),
                max_depth=mean(depths),
                active_max_depth=mean(active_depths),
                test_weights=totals[0].tolist(),
                zero_weights=totals[1].tolist(),
                accept_weights=totals[2].tolist(),
            )
        )
    assert np.array_equal(rng_before, np.asarray(mx.random.state[0]))
    return dict(prefix_kv_offset=offset, arms=results, distinct_verify_trees=len(memo), rng_unchanged=True)


def classify(e):
    if e["depth"] > 7:
        return "full_depth_bonus"
    if not e["shortlist"]:
        return "outside_shortlist"
    if not e["top_k"]:
        return "outside_top_k"
    if e["in_tree"]:
        assert not e["active_match"]
        return "matching_child_masked"
    if e["has_active_children"]:
        return "true_sibling_miss"
    return "dcut_parent_exhausted" if e["has_children"] else "leaf_depth_exhausted"


def archive_counts():
    out = {}
    for r in prior.read(ARCHIVE / "funnel_and_stages.json")["runs"]:
        if r["temperature"]:
            continue
        counts = Counter()
        for rd in r["rounds"]:
            terminal = rd["events"][-1]
            assert not terminal["accepted"] and r["shortlist_active"]
            counts[classify(terminal)] += 1
        out[r["workload"]] = {
            k: counts[k]
            for k in (
                "outside_shortlist",
                "outside_top_k",
                "true_sibling_miss",
                "leaf_depth_exhausted",
                "dcut_parent_exhausted",
                "matching_child_masked",
                "full_depth_bonus",
            )
        }
    return out


def outcome(active, children):
    if active:
        return "active_children_rejected"
    return "all_children_masked" if children else "leaf"


def causal_run(seed):
    c = Config(temp=float(seed is not None))
    warm(c)
    check_host()
    live, terminals, replays, sibling_tests = {}, [], [], []
    original_select, original_verify = draft.select_lattice, tgt.verify_tree
    original_topk = DM.topk_ids
    original_sample = TS.verify_sampled_tree_sparse_gpu
    original_walk = TS.walk_masked
    prefix = []
    fr = vars(draft)["_turbo_frspec"]

    def topk(logits, k, *args, **kwargs):
        assert k == 16 and fr["prompt_active"]
        mapping = fr["sids_mx"]
        if fr["extra_ids"] is not None:
            mapping = mx.concatenate((mapping, fr["extra_ids"]))
        live.update(top32=mapping[original_topk(logits, 32)], shortlist=mapping)
        return original_topk(logits, k, *args, **kwargs)

    def select(*a, **kw):
        # Time a drafter-only replay on a copy of the pre-round draft cache.
        # This measurement is outside the clean production and commit timing passes.
        isolated = None
        if seed is None:
            block, ctx, dc = a
            copied = deepcopy(dc)
            mx.eval(block, ctx)
            mx.synchronize()
            with patch.object(DM, "topk_ids", original_topk):
                begin = time.perf_counter()
                ids, scores, _ = original_select(block, ctx, copied, **kw)
                mx.eval(ids, scores)
                live["isolated_drafter_ms"] = 1000 * (time.perf_counter() - begin)
                isolated = ids
        cs, sc, h = original_select(*a, **kw)
        if isolated is not None:
            assert np.array_equal(np.asarray(isolated), np.asarray(cs))
        assert cs.shape == (7, 16)
        live.update(cand=cs, scores=sc, anchor=kw["anchor_id"])
        return cs, sc, h

    def verify(dt, cache, tap):
        if seed is not None:
            if len(replays) % 12 == 0:
                check_host()
            offset = inkling_offset(cache)
            anchor = live["anchor"]
            assert offset == len(prompts[CHAT]) + len(prefix)
            expected = baseline[CHAT, seed]
            assert prefix == expected[: len(prefix)] and anchor == expected[len(prefix)]
            rec = replay_round(
                seed, len(replays), live["cand"], live["scores"], anchor, cache, tap, original_verify
            )
            rec.update(
                round=len(replays) + 1,
                pending=anchor,
                cand_a=live["cand"].tolist(),
                sc_a=live["scores"].tolist(),
            )
            replays.append(rec)
        live["dt"] = dt
        return original_verify(dt, cache, tap)

    def candidates(depth):
        if depth == 7:
            return None, None
        return live["cand"][depth].tolist(), live["top32"][depth].tolist()

    def walk(tree, targets, mask):
        path, bonus = original_walk(tree, targets, mask)
        small, wide = candidates(len(path) - 1)
        terminals.append(
            dict(
                round=len(terminals) + 1,
                path=path,
                bonus=bonus,
                depth=len(path),
                in_top16=None if small is None else bonus in small,
                in_top32=None if wide is None else bonus in wide,
                top16=small,
                top32=wide,
                isolated_drafter_ms=live["isolated_drafter_ms"],
            )
        )
        return path, bonus

    def sample(p, at, tokens, parents, qs, idx, pc, rng, row_mask=None):
        args = (p, at, tokens, parents, qs, idx, pc)
        path, tests = prior.trace_proposals(args, deepcopy(rng), row_mask)
        actual, bonus = original_sample(*args, rng, row_mask=row_mask)
        assert path == actual
        sibling_ord = Counter()
        for e in tests:
            parent = e["parent"]
            sibling_ord[parent] += 1
            sibling_tests.append(dict(round=len(terminals) + 1, ordinal=sibling_ord[parent], **e))
        parent = path[-1]
        children = [j for j in range(1, len(parents)) if parents[j] == parent]
        active = [j for j in children if row_mask[j]]
        masked = [j for j in children if not row_mask[j]]
        target = np.asarray(p[parent]).astype(np.float64)
        small, wide = candidates(len(path) - 1)

        def mass(ids):
            return float(target[list(ids)].sum()) if len(ids) else 0.0

        shortlist = np.asarray(live["shortlist"])
        placed = {tokens[j] for j in children}
        atoks = {tokens[j] for j in active}
        mtoks = {tokens[j] for j in masked}
        assert not (atoks & mtoks)
        if small is not None:
            assert placed.issubset(small)
        rec = dict(
            round=len(terminals) + 1,
            depth=len(path),
            parent=parent,
            has_children=bool(children),
            has_active_children=bool(active),
            outcome=outcome(active, children),
            path=path,
            outside_shortlist_mass=1.0 - mass(shortlist),
            outside_top16_mass=None if small is None else 1.0 - mass(small),
            outside_top32_mass=None if wide is None else 1.0 - mass(wide),
            active_children_mass=mass(atoks),
            masked_children_mass=mass(mtoks),
            unplaced_top16_mass=None if small is None else mass(set(small) - placed),
            top16=small,
            top32=wide,
            top16_subset_top32=None if small is None else set(small).issubset(wide),
        )
        if small is not None:
            assert (
                abs(
                    sum(
                        rec[k]
                        for k in (
                            "outside_top16_mass",
                            "active_children_mass",
                            "masked_children_mass",
                            "unplaced_top16_mass",
                        )
                    )
                    - 1.0
                )
                < 1e-6
            )
        terminals.append(rec)
        prefix.extend(tokens[j] for j in path)
        return actual, bonus

    with ExitStack() as stack:
        stack.enter_context(method(draft, "select_lattice", select))
        stack.enter_context(patch.object(DM, "topk_ids", topk))
        stack.enter_context(method(tgt, "verify_tree", verify))
        stack.enter_context(patch.object(TS, "walk_masked", walk))
        stack.enter_context(patch.object(TS, "verify_sampled_tree_sparse_gpu", sample))
        # Use the unwrapped sampled-tree constructor so the replay sets its own kwargs.
        r = generate(c, prompts[CHAT], seed, 256)
    match = prior.identity(r.token_ids, baseline[CHAT, seed])
    assert match["identical"] and len(terminals) == r.num_rounds
    return dict(seed=seed, baseline_identity=match, terminal=terminals, tests=sibling_tests), replays


def replay_stats(rounds):
    result = []
    for i, (scale, branch) in enumerate(ARMS):
        arms = [r["arms"][i] for r in rounds]
        t, z, a = [
            np.sum([x[k] for x in arms], axis=0) for k in ("test_weights", "zero_weights", "accept_weights")
        ]
        stats = []
        for j in range(3):
            stats.append(
                dict(
                    sibling=j + 1,
                    test_weight=float(t[j]),
                    zero_rate=float(z[j] / t[j]) if t[j] else None,
                    acceptance_probability=float(a[j] / t[j]) if t[j] else None,
                )
            )
        result.append(
            dict(
                scale=scale,
                max_branch=branch,
                rounds=len(arms),
                siblings=stats,
                **{
                    k: mean(x[k] for x in arms)
                    for k in ("E_committed", "active_rows", "max_depth", "active_max_depth")
                },
            )
        )
    return result


def funnel_stats(runs):
    rows = [rd for r in runs for rd in r["terminal"]]
    keys = (
        "outside_shortlist_mass",
        "outside_top16_mass",
        "outside_top32_mass",
        "active_children_mass",
        "masked_children_mass",
        "unplaced_top16_mass",
    )

    def summarize(x):
        out = {}
        for k in keys:
            vals = [r[k] for r in x if r[k] is not None]
            out[k] = dict(n=len(vals), mean=mean(vals) if vals else None)
        return dict(count=len(x), means=out)

    tests = [t for r in runs for t in r["tests"] if t["ordinal"] == 2]
    return dict(
        all=summarize(rows),
        by_outcome={
            s: summarize([r for r in rows if r["outcome"] == s])
            for s in ("active_children_rejected", "all_children_masked", "leaf")
        },
        sibling2=dict(
            tests=len(tests),
            zero=sum(t["probability"] == 0 for t in tests),
            zero_rate=mean(t["probability"] == 0 for t in tests),
            mean_conditional_accept=mean(t["probability"] for t in tests),
        ),
    )


def clean_timing():
    c = Config()
    warm(c)
    check_host()
    records = []
    current = {}
    start = 0.0

    def timed_method(fn, field):
        def wrapped(*args, **kw):
            nonlocal current, start
            if field == "select_lattice_dispatch_ms":
                current = {}
                start = time.perf_counter()
            t = time.perf_counter()
            result = fn(*args, **kw)
            current[field] = 1000 * (time.perf_counter() - t)
            if field == "walk_ms":
                current["select_to_walk_end_ms"] = 1000 * (time.perf_counter() - start)
            if field == "commit_dispatch_ms":
                path = args[1]
                current.update(path=list(path), contiguous=list(path) == list(range(len(path))))
                records.append(current)
            return result

        return wrapped

    with ExitStack() as stack:
        for obj, attr, field in (
            (draft, "select_lattice", "select_lattice_dispatch_ms"),
            (TS, "device_tree_dcut", "tree_build_dispatch_ms"),
            (tgt, "verify_tree", "verify_tree_dispatch_ms"),
            (TS, "walk_masked", "walk_ms"),
            (tgt, "commit_tree", "commit_dispatch_ms"),
        ):
            wrap = method if obj is tgt or obj is draft else patch.object
            stack.enter_context(wrap(obj, attr, timed_method(getattr(obj, attr), field)))
        r = generate(c, prompts[CHAT], None, 256)
    prod = timed(c, trace=True)
    archive = next(
        r
        for r in prior.read(ARCHIVE / "funnel_and_stages.json")["runs"]
        if r["temperature"] == 0 and r["workload"] == CHAT
    )
    assert r.token_ids == prod["token_ids"] == baseline[CHAT, None] and len(records) == len(prod["events"])
    assert [x["path"] for x in records] == [x["path"] for x in archive["rounds"]]
    group = defaultdict(list)
    for i, (rd, ev, arch) in enumerate(zip(records, prod["events"], archive["rounds"], strict=True)):
        assert (ev["source"] == "tree") == arch["branched"] and ev["committed"] == len(rd["path"])
        for name, ms in (("commit_dispatch", rd["commit_dispatch_ms"]), ("same_callback", ev["ms"])):
            group[name + ("_contiguous" if rd["contiguous"] else "_side_branch")].append(ms)
        if i + 1 < len(records):
            group["next_callback_after_" + ("contiguous" if rd["contiguous"] else "side_branch")].append(
                prod["events"][i + 1]["ms"]
            )
    return dict(
        instrumented=records,
        production=prod,
        baseline_and_paths_identical=True,
        medians={k: median(r[k] for r in records) for k in records[0] if k.endswith("_ms")},
        groups={k: dict(n=len(v), mean_ms=mean(v), median_ms=median(v)) for k, v in group.items()},
        method="Production retains its native synchronization. The select and commit timers measure host dispatch. Select-to-walk includes GPU completion. The callback precedes commit. Its next interval includes the previous commit and the next round. Source tree describes tree topology. The actual commit path determines the contiguous and side-branch groups.",
    )


def audit_and_summarize():
    cal = prior.read(folder / "t1_proposal_calibration.json")
    partial_funnel = folder / "clean_funnel.json"
    causal = prior.read(partial_funnel)["sampled_runs"] if partial_funnel.exists() else []
    replay = cal.get("fixed_prefix", {}).get("seeds", [])
    complete_seeds = {r["seed"] for r in causal} & {r["seed"] for r in replay}
    causal = [r for r in causal if r["seed"] in complete_seeds]
    replay = [r for r in replay if r["seed"] in complete_seeds]
    for seed in REPS:
        if seed in complete_seeds:
            continue
        print("Fixed-prefix replay", seed, flush=True)
        run, rounds = causal_run(seed)
        causal.append(run)
        replay.append(
            dict(
                seed=seed,
                rounds=rounds,
                summary=replay_stats(rounds),
                token_ids_match_archive=run["baseline_identity"]["identical"],
            )
        )
        cal["fixed_prefix"] = dict(seeds=replay)
        save("t1_proposal_calibration.json", cal)
        save("clean_funnel.json", dict(sampled_runs=causal))
    sample_stats = replay_stats([rd for r in replay for rd in r["rounds"]])
    cal["fixed_prefix"] = dict(
        seeds=replay,
        pooled=sample_stats,
        trials_per_arm_and_round=8,
        method="Every arm uses the same eight keyed uniform vectors at each recorded production prefix. Expected path length integrates every rejection decision analytically on each tree. Zero and acceptance rates weight the chance of reaching and testing that sibling. Expected length counts raw committed tokens including the bonus, before final budget clipping.",
    )
    save("t1_proposal_calibration.json", cal)
    print("Greedy candidate coverage and commit timing", flush=True)
    greedy, _ = causal_run(None)
    testable = [r for r in greedy["terminal"] if r["in_top16"] is not None]
    wide = dict(
        total=len(greedy["terminal"]),
        eligible=len(testable),
        outside_top16=sum(not r["in_top16"] for r in testable),
        recovered=sum(r["in_top32"] and not r["in_top16"] for r in testable),
        outside_top32=sum(not r["in_top32"] for r in testable),
    )
    clean = dict(
        greedy_archive=archive_counts(),
        sampled_runs=causal,
        sampled_summary=funnel_stats(causal),
        greedy_top32=greedy,
        greedy_top32_summary=wide,
        timing=clean_timing(),
        method="Target mass comes from the original unmodified softmax row at the terminal parent. Top 32 uses the same FR-Spec drafter logits as top 16. Full-depth bonuses have no candidate row. Outside-shortlist, outside-top16 and outside-top32 are nested losses. Unplaced top16, active and masked masses are disjoint.",
    )
    clean["timing"]["isolated_drafter"] = dict(
        n=len(greedy["terminal"]),
        median_ms=median(r["isolated_drafter_ms"] for r in greedy["terminal"]),
        mean_ms=mean(r["isolated_drafter_ms"] for r in greedy["terminal"]),
        method="Paired drafter-only replay on a copy of each real draft cache during the top-32 audit. One final synchronization covers selector outputs. Each candidate array matched the live round. The clean timing pass has no extra synchronization.",
    )
    save("clean_funnel.json", clean)
    sweep = prior.read(folder / "warmed_sweeps.json")
    ch = prior.read(folder / "channel_split.json")
    best = max(sweep["runs"], key=lambda r: r["decode_tps"])

    def without(r, *keys):
        return {k: v for k, v in r.items() if k not in keys}

    summary = dict(
        greedy=dict(
            rows=len(sweep["runs"]),
            best=without(best, "token_ids"),
            confirmation_rows=len(sweep["confirmations"]),
            confirmations=[without(r, "token_ids") for r in sweep["confirmations"]],
            all_greedy_identical=sweep["all_greedy_identical"],
            chat_greedy_match_count=sum(r["baseline_identity"]["identical"] for r in sweep["runs"]),
            greedy_mismatches=[
                dict(
                    config=r["config"],
                    workload=r["workload"],
                    first_difference=r["baseline_identity"]["first_difference"],
                )
                for r in sweep["runs"] + sweep["confirmations"]
                if not r["baseline_identity"]["identical"]
            ],
            monotonic=sweep["monotonic_by_dcut"],
            W13_minus_W12_ms=sweep["W13_minus_W12_ms"],
            W13_minus_W12_tps=sweep["W13_minus_W12_tps"],
        ),
        channels=dict(
            long=[
                {
                    k: r[k]
                    for k in (
                        "workload",
                        "seed",
                        "generated_tokens",
                        "text_marker_index",
                        "phases",
                        "unassigned_decode_tokens",
                    )
                }
                for r in ch["long"]
            ],
            direct=[
                {k: r[k] for k in ("workload", "seed", "decode_tps", "early_late", "zero_thinking")}
                for r in ch["direct"]
            ],
        ),
        calibration=dict(
            groups=[without(g, "runs") for g in cal["groups"]],
            winners=cal["winners"],
            collateral=[without(g, "runs") for g in cal["collateral"]],
            fixed_prefix=sample_stats,
        ),
        funnel=dict(
            greedy_archive=clean["greedy_archive"], sampled=clean["sampled_summary"], greedy_top32=wide
        ),
        timing={k: clean["timing"][k] for k in ("groups", "medians", "method", "isolated_drafter")},
        verification=dict(
            engine_diff=prior.engine_hash(),
            archived_files=len(manifest()),
            ast_parse=True,
            warmups=len(WARM_LOG),
            archive_prefix_match=all(r["token_ids_match_archive"] for r in replay),
            direct_zero_thinking=all(r["zero_thinking"] for r in ch["direct"]),
            callback_checks=len(ch["direct"]) + len(ch["long"]) + 1,
            jit_limit="Each measured configuration had a prior 16-token warmup. MLX exposes no compiler-event count in these records. Later sequence lengths or data-dependent paths can trigger further compilation.",
        ),
    )
    default = cal["groups"][ARMS.index(DEFAULT)]
    for result, group in zip(summary["calibration"]["groups"], cal["groups"], strict=True):
        result["delta_default_pooled_tps"] = group["pooled"]["tps"] - default["pooled"]["tps"]
        result["delta_default_mean_tps"] = (
            group["pooled"]["arithmetic_mean_tps"] - default["pooled"]["arithmetic_mean_tps"]
        )
        result["pooled_without_seed_42"] = prior.pooled([r for r in group["runs"] if r["seed"] != 42])
    for kind in ("prompt_echo", "steady_thinking", "visible_answer"):
        for temp in (0, 1):
            parts = [r["phases"][kind] for r in ch["long"] if r["config"]["temp"] == temp]
            tokens = sum(p["tokens"] for p in parts)
            ms = sum(p["elapsed_ms"] for p in parts)
            rounds = sum(p["round_equivalents"] for p in parts)
            summary["channels"].setdefault("pooled_long_phases", {}).setdefault(str(temp), {})[kind] = dict(
                runs_with_tokens=sum(p["tokens"] > 0 for p in parts),
                tokens=tokens,
                tps=tokens * 1000 / ms if ms else None,
                ms_per_round=ms / rounds if rounds else None,
                committed_per_round=tokens / rounds if rounds else None,
            )
    archived_rounds = next(
        r["rounds"]
        for r in prior.read(ARCHIVE / "funnel_and_stages.json")["runs"]
        if r["temperature"] == 0 and r["workload"] == CHAT
    )
    summary["timing"]["historical_comparison"] = dict(
        archived_drafter_with_hidden_barrier_median_ms=median(
            r["stages"]["drafter_select_lattice_ms"] for r in archived_rounds
        ),
        archived_commit_with_forced_cache_eval_ms={
            label: dict(n=len(values), median=median(values), mean=mean(values))
            for label, side in (("contiguous", False), ("side_branch", True))
            if (
                values := [
                    r["stages"]["commit_and_misc_ms"]
                    for r in archived_rounds
                    if (r["path"] != list(range(len(r["path"])))) == side
                ]
            )
        },
        branched_trees=sum(r["branched"] for r in archived_rounds),
        noncontiguous_commits=sum(r["path"] != list(range(len(r["path"]))) for r in archived_rounds),
    )
    source = prior.read(ARCHIVE / "runtime.json")
    archive_inputs_ok = all(
        prior.digest((prior.ROOT / k).read_bytes()) == v for k, v in source["source_manifest"].items()
    )
    archive_script_ok = prior.digest(Path(prior.__file__).read_bytes()) == source["script_sha256"]
    assert archive_inputs_ok and archive_script_ok
    summary["verification"].update(
        historical_input_hashes_matched=len(source["source_manifest"]),
        historical_diagnostic_script_matches_record=True,
    )
    ast.parse(Path(__file__).read_text())
    save("summary.json", summary)


def verify_run():
    """Check the saved records without loading a model or generating tokens."""
    meta, sweep, ch, cal, clean, summary = [
        prior.read(folder / (name + ".json"))
        for name in (
            "runtime",
            "warmed_sweeps",
            "channel_split",
            "t1_proposal_calibration",
            "clean_funnel",
            "summary",
        )
    ]
    assert manifest() == meta["source_manifest"] == meta["source_manifest_after"]
    assert prior.engine_hash() == meta["diff_sha256_before"] == meta["diff_sha256_after"]
    ast.parse(Path(__file__).read_text())
    assert len(sweep["runs"]) == 29 and len(ch["long"]) == 7 and len(ch["direct"]) == 9
    assert len(cal["groups"]) == 10 and all(
        [r["seed"] for r in g["runs"]] == list(SEEDS) for g in cal["groups"]
    )
    assert [r["seed"] for r in cal["fixed_prefix"]["seeds"]] == list(REPS)
    assert [r["seed"] for r in clean["sampled_runs"]] == list(REPS)
    replay_rounds = [r for seed in cal["fixed_prefix"]["seeds"] for r in seed["rounds"]]
    assert all(len(r["arms"]) == 9 and r["rng_unchanged"] for r in replay_rounds)
    assert all(len(a["E_committed_trials"]) == 8 for r in replay_rounds for a in r["arms"])
    traced = ch["long"] + ch["direct"] + [clean["timing"]["production"]]
    max_error = max(abs(r["last_round_clock_error_s"]) for r in traced)
    assert max_error < 0.05
    rows = (
        sweep["runs"]
        + sweep["confirmations"]
        + traced
        + [r for g in cal["groups"] + cal["collateral"] for r in g["runs"]]
    )
    for r in rows:
        record = meta["warmups"][r["warmup_id"]]
        c = Config(**r["config"])
        key = [
            c.temp,
            c.cap,
            c.tree,
            c.nodes or c.cap,
            bool(c.dcut and (c.tau if not c.temp else 0.08)),
            True,
            c.sampled,
            c.branch,
            c.scale,
            r["workload"],
            "zero_thinking" in r,
        ]
        assert key == record["key"] and record["max_new_tokens"] == 16 and record["rounds"] > 0
    six_way = {}
    for name, buckets in clean["greedy_archive"].items():
        counts = buckets.copy()
        counts["leaf_depth_exhausted"] += counts.pop("full_depth_bonus")
        assert sum(counts.values()) == sum(buckets.values())
        six_way[name] = counts
    clean["greedy_all_terminal_six_way"] = six_way
    clean["greedy_all_terminal_note"] = (
        "The six-way table counts full-depth bonuses as exhausted leaves. The greedy_archive table separates them because depth eight has no selector row."
    )
    summary["funnel"]["greedy_all_terminal_six_way"] = six_way
    verification = summary["verification"]
    verification.update(
        timed_rows_with_matching_warmup=len(rows),
        max_abs_callback_clock_error_s=max_error,
        replay_rounds=len(replay_rounds),
        prefix_matched_tree_samples=len(replay_rounds) * 9 * 8,
        distinct_target_tree_verifications=sum(r["distinct_verify_trees"] for r in replay_rounds),
        archive_manifest_equal=True,
    )
    save("clean_funnel.json", clean)
    save("summary.json", summary)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
