"""Experiment 13A. Measure shared-weight decode on the pinned MXFP8 engine."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import copy
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
from statistics import mean, median
from textwrap import dedent, indent
from time import perf_counter, sleep
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
EXP = SCRIPT.parents[1]
ROOT = EXP.parents[1]
ENGINE = ROOT / "mlx-dspark"
LOCK = "fcc1d889d124d5c1f5036bfa963dd7adf3308eae"
PYTHON = Path("/Users/shriramsunder/.local/share/inkling-mlx/venv/bin/python")
assert Path(sys.executable) == PYTHON and sys.flags.dont_write_bytecode
assert os.environ.get("HF_HUB_OFFLINE") == "1"
ENV = {
    "INKLING_TURBO": "1",
    "INKLING_TURBO_PRECISION": "qvgo8",
    "DRAFTER_Q8": "1",
    "FRSPEC": "1",
    "METAL_TREE": "1",
    "DCUT": "1",
    "INKLING_MXFP8_TO_NVFP4": "0",
    "TREE_NODES_T0": "0",
    "TREE_NODES_T1": "0",
    "SMART_LOOKUP": "0",
}
os.environ.update({"MLX_DSPARK_" + k: v for k, v in ENV.items()})


def cmd(*args):
    return subprocess.check_output(args, text=True).rstrip("\n")


def lock():
    state = {
        k: cmd("git", "--no-optional-locks", "-C", str(ENGINE), *args)
        for k, args in (
            ("head", ("rev-parse", "HEAD")),
            ("status_short", ("status", "--short")),
        )
    }
    assert state == {"head": LOCK, "status_short": ""}, state
    return state


# Protect the checkout before the first import from the local engine.
# ruff: noqa: E402
START_LOCK = lock()
sys.path.insert(0, str(ROOT / "experiments/11-m3max-turbo-v2-v3/scripts"))
import mlx.core as mx
import numpy as np
import diagnose_chat_followup as archive
from mlx_dspark import generate as G, inkling_batch as IB, inkling_fused as F
from mlx_dspark import inkling_turbo as T, inkling_kernels as K, tree_sampling as TS
from mlx_dspark.dflash_model import topk_ids, walk_greedy

assert Path(IB.__file__).resolve().is_relative_to(ENGINE)
CANON = ("chat_prose", "short_code", "long_code", "math_reasoning")
BALANCED = (
    "chat_prose",
    "short_code",
    "math_reasoning",
    "chat_tcp",
    "chat_memo",
    "chat_compare",
    "coding_queue",
    "coding_counter",
)
CHAT = (
    "chat_prose",
    "chat_tcp",
    "chat_memo",
    "chat_compare",
    "chat_travel",
    "chat_library",
    "chat_music",
    "chat_garden",
)
MIX = ("chat_prose", "short_code", "math_reasoning", "long_code", *BALANCED[3:7])
DIRECT = tuple("direct_chat" if n == "chat_prose" else "direct_" + n for n in CHAT)
WIDTHS = (3, 4, 5, 6, 8)
PAIRS = [(b, 1) for b in range(1, 9)] + [
    (2, 3),
    (2, 4),
    (2, 6),
    (3, 4),
    (4, 3),
    (4, 4),
    (1, 4),
    (1, 8),
]
BUDGET = 128
SEEDS = (137, 999, 2025)
CHECKS = []
WARM = Counter()
TAP = []
PROMPTS = {}

REPS = 5


def utc():
    return datetime.now(timezone.utc)


def host(tag):
    # Experiment 11 used a 15.0 bound on the one-minute system load on this 16-core Mac.
    while True:
        power, thermal = cmd("pmset", "-g", "batt"), cmd("pmset", "-g", "therm")
        loads = os.getloadavg()
        clean = all(
            "no " in line.lower() or re.search(r"\b(normal|nominal|0)\b", line.lower())
            for line in thermal.splitlines()
            if "warning" in line.lower()
        )
        limited = any(
            int(v) < 100
            for v in re.findall(
                r"(?:Speed_Limit|Scheduler_Limit)\s*=\s*(\d+)", thermal, re.I
            )
        )
        ok = "'AC Power'" in power and clean and not limited and loads[0] <= 15
        CHECKS.append(
            dict(
                utc=utc().isoformat(),
                tag=tag,
                ac=power,
                thermal=thermal,
                load=list(loads),
                passed=bool(ok),
            )
        )
        if ok:
            return
        print("Wait for quiet host", CHECKS[-1], flush=True)
        sleep(10)


def observed(tag, call, warm=None):
    """Repeat an entire measurement after any host gate excursion at a boundary."""
    while True:
        host(tag + "/warm")
        (warm or call)()
        mx.synchronize()
        WARM[tag] += 1
        host(tag + "/start")
        first = len(CHECKS)
        result = call()
        mx.synchronize()
        host(tag + "/end")
        if len(CHECKS) == first + 1:
            return result


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fork_cache(cache):
    result = []
    for entry in cache:
        kv, conv = entry.caches
        k, c = copy(kv), copy(conv)
        assert kv.keys is kv._buf
        k.keys, k.values = mx.array(kv.keys), mx.array(kv.values)
        k._buf = k.keys
        c.cache = list(conv.cache)
        new = copy(entry)
        new.caches = (k, c)
        result.append(new)
    return result


def protected_digest():
    roots = [
        p
        for p in (ROOT / "experiments").glob("[0-9][0-9]-*")
        if 1 <= int(p.name[:2]) <= 12
    ]
    paths = [
        f
        for path in (*roots, ROOT / "bench/qa-harness")
        for f in path.rglob("*")
        if f.is_file()
    ]
    paths.append(ROOT / "docs/voice-calibration.html")
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files": len(paths), "sha256": digest.hexdigest()}


def ready():
    global tgt, tok, draft, lm
    archive.init()
    tgt, tok, draft = archive.tgt, archive.tok, archive.draft
    lm = tgt.model.language_model
    TAP[:] = draft.config.target_layer_ids
    PROMPTS.update(archive.prompts)
    assert IB.supported(lm) and len(lm.model.layer_indices) == 48
    assert all(os.environ["MLX_DSPARK_" + k] == v for k, v in ENV.items())
    assert all(
        K.layer_spec(layer.mlp.switch_mlp.up_proj)[0] == 8
        for layer in lm.model.layers[20:24]
    )
    PROMPTS["direct_chat"] = PROMPTS["chat_prose"] + archive.suffix
    for name, subject in zip(
        CHAT[4:], ("a rail journey", "a lending library", "a concert", "a garden")
    ):
        PROMPTS[name] = archive.format_prompt(
            tok, f"Write a practical guide to planning {subject}. Include examples."
        )
    for name, task in zip(BALANCED[-2:], ("worker queue", "rolling counter")):
        example = "\n".join(f"    ({i}, 'worker_{i % 4}', {i % 7})," for i in range(15))
        PROMPTS[name] = archive.format_prompt(
            tok,
            f"Implement a {task} in Python. "
            "Use these sample events. Explain your ordering guarantees and include unit tests.\n"
            f"events = [\n{example}\n]\nReturn a complete module. Document each public method.",
        )
        assert 256 <= len(PROMPTS[name]) <= 400, (name, len(PROMPTS[name]))
    for n, direct in zip(CHAT, DIRECT):
        PROMPTS[direct] = PROMPTS[n] + archive.suffix
    print("ready", {k: len(v) for k, v in PROMPTS.items()}, flush=True)


def session(names, temp, budget):
    mx.random.seed(137)
    s = IB.Session(tgt, tok, draft, solo=None)
    # The public tick can interleave long prefill chunks and decode. Drain the same
    # prefill primitive first so all B requests enter the first measured step together.
    requests = [
        IB.Request(PROMPTS[n], max_new_tokens=budget, temperature=temp, meta=n)
        for n in names
    ]
    for r in requests:
        s.admit(r)
    mx.synchronize()
    start = perf_counter()
    per_prompt = []
    while s.filling:
        q = s.filling.pop(0)
        before = perf_counter()
        while not s._read_chunk(q):
            pass
        mx.eval(s.states, s.y)
        per_prompt.append(perf_counter() - before)
    decode = perf_counter()
    done, occupancy, finish_time = [], Counter(), {}
    while s.rows:
        occupancy[len(s.rows)] += 1
        for r, result in s.tick():
            done.append((r, result))
            finish_time[r.meta] = perf_counter() - decode
    mx.synchronize()
    end = perf_counter()
    assert (
        len(done) == len(requests)
        and s.solo is None
        and all(r.solo_rounds == 0 for r in requests)
    )
    counts = {r.meta: res.num_tokens for r, res in done}
    return dict(
        names=names,
        B=len(names),
        T=temp,
        prompt_tokens=[len(PROMPTS[n]) for n in names],
        counts=counts,
        decode_s=end - decode,
        prefill_s=decode - start,
        prefill_s_by_prompt=per_prompt,
        steps=s.steps,
        occupancy=dict(occupancy),
        aggregate_tps=sum(counts.values()) / (end - decode),
        per_user_tps=sum(counts.values()) / (end - decode) / len(names),
        individual_tps={n: counts[n] / finish_time[n] for n in names},
        finish_reason={r.meta: res.finish_reason for r, res in done},
    )


def spec(name, temp, width, mode, dcut, seed, budget):
    with (
        patch.dict(os.environ, MLX_DSPARK_DCUT=str(int(dcut))),
        patch.object(TS, "SAMPLED_TREE_ENABLED", mode == "tree"),
    ):
        result = G.dflash_generate(
            tgt,
            tok,
            draft,
            prompt_ids=PROMPTS[name],
            max_new_tokens=budget,
            max_draft_tokens=width - 1,
            temperature=temp,
            top_p=1.0,
            top_k=0,
            seed=seed,
            tree=0 if mode == "tree" else None,
            lookup_drafts=False,
        )
    tokens = result.num_tokens
    rounds = result.num_rounds
    assert rounds == len(result.accept_lengths) and rounds > 0
    return dict(
        name=name,
        T=temp,
        W=width,
        mode=mode,
        dcut=int(dcut),
        seed=seed,
        tokens=tokens,
        rounds=rounds,
        committed=sum(result.accept_lengths),
        E_committed=sum(result.accept_lengths) / rounds,
        delivered_per_round=(tokens - 1) / rounds,
        prefill_s=result.prefill_seconds,
        decode_s=result.decode_seconds,
        tps=result.decode_tokens_per_sec,
        ms_per_round=1000 * result.decode_seconds / rounds,
        tree_rounds=result.tree_rounds,
        token_sha256=sha(np.asarray(result.token_ids, "<i4").tobytes()),
        accept_hist=dict(Counter(result.accept_lengths)),
        reused_tokens=0,
    )


def batch_baseline():
    rows, solos = [], []
    for temp in (0, 1):
        for name in dict.fromkeys((*CANON, *BALANCED, "direct_chat")):
            fn = partial(spec, name, temp, 8, "tree", 1, 137)
            row = observed(
                f"solo/{name}/{temp}", lambda: fn(BUDGET), lambda: fn(BUDGET)
            )
            row.update(
                prompt_tokens=len(PROMPTS[name]),
                aggregate_tps=row["tps"],
                per_user_tps=row["tps"],
            )
            solos.append(row)
        cases = [("balanced", BALANCED[:b]) for b in range(1, 9)]
        cases += [("canonical", CANON), ("canonical_plus", CANON + BALANCED[3:7])]
        cases += [("canonical_single", (n,)) for n in (*CANON[1:], "direct_chat")]
        cases += [("canonical_pair", ("long_code", "math_reasoning"))]
        for label, names in cases:
            fn = partial(session, names, temp)
            row = observed(
                f"session/{label}/{len(names)}/{temp}/" + ",".join(names),
                lambda: fn(BUDGET),
                lambda: fn(BUDGET),
            )
            refs = [r for r in solos if r["name"] in names and r["T"] == temp]
            solo = sum(r["tokens"] for r in refs) / sum(r["decode_s"] for r in refs)
            row.update(
                cohort=label,
                matched_sequential_spec_tps=solo,
                aggregate_minus_single_spec_tps=row["aggregate_tps"] - solo,
                per_user_minus_single_spec_tps=row["per_user_tps"] - solo,
            )
            rows.append(row)
            print(
                "session",
                label,
                len(names),
                temp,
                round(row["aggregate_tps"], 2),
                flush=True,
            )
    return dict(
        supported=True,
        solo=None,
        drafter_taps=True,
        budget=BUDGET,
        session=rows,
        single_spec=solos,
    )


def snapshots():
    states = {}
    for name in dict.fromkeys((*MIX, *CHAT, *DIRECT)):
        ids = list(PROMPTS[name])
        # Use the actual conversational continuation, including thinking tokens.
        if len(ids) < 200:
            r = G.dflash_generate(
                tgt,
                tok,
                draft,
                prompt_ids=ids,
                max_new_tokens=201 - len(ids),
                temperature=0.0,
                tree=0,
                max_draft_tokens=7,
            )
            ids += r.token_ids
        if len(ids) < 200:
            # A completed short reply can end before token 200. Add a real follow-up turn.
            follow = archive.format_prompt(
                tok,
                "Please expand on your answer and explain each step in more detail.",
            )
            while len(ids) < 200:
                ids += follow
        ids = ids[:200]
        tgt.reset_spec()
        cache = tgt.make_cache()
        logits, ctx = G._prefill_tapped(tgt, ids, cache, TAP)
        anchor = int(mx.argmax(logits[0, -1]).item())
        draft.prepare_frspec_prompt(ids)
        config = dict(vars(draft)["_turbo_frspec"])
        assert config["prompt_active"]
        block = mx.array(
            [[anchor] + [draft.config.mask_token_id] * (draft.draft_width(7) - 1)]
        )
        dc = draft.make_cache()
        draft.append_ctx(draft.project_ctx(ctx[:, :-3]), dc)
        cand, scores, chain = draft.select_lattice(
            block, ctx[:, -3:], [copy(c) for c in dc], cap=7, anchor_id=anchor
        )
        mx.eval(
            cand,
            scores,
            chain,
            G._cache_arrays(cache),
            [c.keys for c in dc],
            [c.values for c in dc],
        )
        states[name] = dict(
            ids=ids,
            cache=cache,
            ctx=ctx[:, -3:],
            anchor=anchor,
            dc=dc,
            fr=config,
            proposal=[anchor] + chain.tolist(),
            cand=cand,
            scores=scores,
        )
        print("prefix", name, len(ids), flush=True)
    return states


def cat(xs, axis=1):
    return xs[0] if len(xs) == 1 else mx.concatenate(xs, axis=axis)


def identity(label, *values):
    return values[0] if len(values) == 1 else values


class Cuts:
    """Cut the lazy graph at stage boundaries. Replay materialized boundaries for disabled stages."""

    def __init__(self):
        self.saved = []
        self.reset(None)

    def reset(self, enabled):
        self.enabled, self.index, self.last = enabled, 0, []

    def __call__(self, label, *values):
        arrays = [v for v in values if v is not None]
        if self.enabled is None:
            self.saved.append((label, arrays))
        else:
            tag, known = self.saved[self.index]
            assert tag == label and len(known) == len(arrays)
            arrays = arrays if label in self.enabled else known
            if self.last:
                arrays = mx.depends(arrays, self.last)
            self.last = arrays
        self.index += 1
        src = iter(arrays)
        out = tuple(next(src) if v is not None else None for v in values)
        return out[0] if len(values) == 1 else out


def bind_source(name, args, body, scope):
    # The source fragments below come only from the checked, hash-locked local engine.
    local = {}
    source = f"def {name}({args}):\n" + indent(dedent(body).strip("\n"), "    ")
    exec(compile(source, "<exp13-" + name + ">", "exec"), scope, local)
    return local[name]


def between(source, first, last):
    lines = source.splitlines(True)
    i = next(i for i, line in enumerate(lines) if line.strip() == first)
    j = next(i for i, line in enumerate(lines[i + 1 :], i + 1) if line.strip() == last)
    return "".join(lines[i:j])


class TargetProbe:
    """Shared row projections and expert weights. Each request retains its own sequence state."""

    def __init__(self, tables):
        self.tables = tables
        self.cut, self.capture = identity, None
        self.cap = 32
        layer = lm.model.layers[0]
        src = inspect.getsource(type(layer.self_attn).__call__)
        gl = {**vars(T), "lang_mod": IB._lang()}
        dense = between(
            src,
            "single_in = (key_input is None and value_input is None)",
            "if self.is_sliding:",
        )
        self.project = bind_source(
            "project",
            "self, x, key_input, value_input, length",
            dedent(dense) + "\nreturn q_raw, k_raw, v_raw, r_raw, sinks, gate",
            gl,
        )
        # Anchor on the complete stand-alone line, independent of nesting indentation.
        lines = src.splitlines()
        tail = dedent(
            "\n".join(
                lines[
                    next(
                        i
                        for i, line in enumerate(lines)
                        if line.strip() == "if self.is_sliding:"
                    ) :
                ]
            )
        )
        pivot = "if tree is not None:\n    tree.kvs.append((kv, k, v))"
        assert pivot in tail
        tail = tail.replace(pivot, 'q,k,v,r = cut("conv_and_prep",q,k,v,r)\n' + pivot)

        # Move the output projection outside the per-request attention call.
        class Unproject(ast.NodeTransformer):
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "o_proj":
                    return node.args[0]
                return node

        tail = ast.unparse(Unproject().visit(ast.parse(tail)))
        self.core = bind_source(
            "core",
            "self,x,key_input,value_input,kv,conv,q_raw,k_raw,v_raw,r_raw,sinks,gate,cut",
            "b,length,_=x.shape\ncfg=self.config\ntree=F._TREE\n"
            "pack=self.__dict__.get('_turbo_qrsg')\n" + tail,
            gl,
        )
        src = inspect.getsource(type(layer).__call__)
        begin = src.index("self.is_sliding\n")
        start = src.rindex("if (", 0, begin)
        # Preserve the same residual, controller and normalization paths up to the router.
        block = dedent(
            src[
                src.rfind("\n", 0, start) + 1 : src.index("rows = int(mlp_in.shape[1])")
            ].rstrip()
        )
        block = block.replace("self.self_attn(", "attention(self.self_attn, ")
        block = block.replace("cache=cache", "cache=entries")
        a, b = (
            block.index("residual = F._sconv_step("),
            block.index("if self.is_block_boundary:"),
        )
        block = block[:a] + "residual = conv_out(self, attn, entries, x)\n" + block[b:]
        self.body = bind_source(
            "body",
            "self,x,blocks,entries,messages,attention,conv_out",
            block + "\nreturn mlp_in,residual",
            vars(T),
        )
        self.step = make_model_step(self.layer)
        self.trees = None
        self.mask = self.conv_idx = None
        self.use_mega = self.use_qrsg = True

    def attention(
        self, attn, x, key_input=None, value_input=None, cache=None, conv_mask=None
    ):
        x, key_input, value_input = self.cut(
            "controllers_residuals", x, key_input, value_input
        )
        if self.use_qrsg:
            projected = self.project(attn, x, key_input, value_input, x.shape[1])
        else:
            projected = (
                attn.q_proj(x),
                attn.k_proj(x if key_input is None else key_input),
                attn.v_proj(x if value_input is None else value_input),
                attn.r_proj(x),
                attn.sink_proj(x),
                attn.gate_proj(x),
            )
        projected = self.cut("dense_projections", *projected)
        key_input = x if key_input is None else key_input
        value_input = x if value_input is None else value_input
        outs = []
        for i, entry in enumerate(cache):
            sl = slice(i * self.width, (i + 1) * self.width)
            parts = [v[:, sl] if v is not None else None for v in projected]
            F._TREE = self.trees[i] if self.trees else None
            out = self.core(
                attn,
                x[:, sl],
                key_input[:, sl],
                value_input[:, sl],
                *entry.caches,
                *parts,
                self.cut,
            )
            outs.append(self.cut("kv_attention", out))
        F._TREE = None
        return self.cut("dense_projections", attn.o_proj(cat(outs)))

    def conv_out(self, layer, attn, entries, x):
        parts = []
        for i, entry in enumerate(entries):
            sl = slice(i * self.width, (i + 1) * self.width)
            F._TREE = self.trees[i] if self.trees else None
            parts.append(
                F._sconv_step(
                    layer.attn_sconv,
                    attn[:, sl],
                    entry[1],
                    None if layer.is_block_boundary else x[:, sl],
                    mx.float32,
                )
            )
        F._TREE = None
        return self.cut("conv_and_prep", cat(parts))

    def layer(self, layer, lang, x, blocks, entries, unused, messages):
        mlp, res = self.body(
            layer, x, blocks, entries, messages, self.attention, self.conv_out
        )
        mlp = self.cut("controllers_residuals", mlp)
        if not self.use_mega:
            expert = layer.mlp(mlp)
            outputs = []
            for i, entry in enumerate(entries):
                sl = slice(i * self.width, (i + 1) * self.width)
                outputs.append(
                    F._sconv_step(
                        layer.mlp_sconv, expert[:, sl], entry[1], res[:, sl], x.dtype
                    )
                )
                entry[1].advance(self.width)
            return cat(outputs)
        h = mlp.reshape(-1, mlp.shape[-1])
        logits = (K._gate_f32(layer.mlp) @ h.astype(mx.float32)[..., None])[..., 0]
        logits = self.cut("router", logits)
        idx = layer.__dict__["_turbo_layer_idx"]
        ci = layer.mlp_sconv.conv_idx
        state = entries[0][1][ci]
        if self.capture is not None:
            self.capture.append((idx, h, state, res, logits))
        out, window = self.tables[self.cap][idx].forward(
            h, state, res, logits=logits, cidx=self.conv_idx, row_mask=self.mask
        )
        out, window = self.cut("mega_moe", out, window)
        # The native op accepts ONE history. Its window also exposes exact rounded
        # pre-convolution expert outputs. Reapply the real convolution for requests 2..B.
        w = self.width
        parts = [out[:, :w]]
        if self.trees:
            self.trees[0].convs.append((entries[0][1], ci, window[:, : 3 + w]))
        entries[0][1][ci] = window[:, w : w + 3]
        for i, entry in enumerate(entries[1:], 1):
            sl = slice(i * w, (i + 1) * w)
            raw = window[:, 3 + i * w : 3 + (i + 1) * w].astype(mx.bfloat16)
            F._TREE = self.trees[i] if self.trees else None
            y = F._sconv_step(layer.mlp_sconv, raw, entry[1], res[:, sl], x.dtype)
            if self.mask is not None:
                y = mx.where(
                    self.mask[sl][None, :, None], y, res[:, sl].astype(x.dtype)
                )
            parts.append(y)
        F._TREE = None
        for entry in entries:
            entry[1].advance(w)
        return self.cut("request_mlp_conv", cat(parts))

    def __call__(self, tokens, caches, width, trees=None):
        self.width = width
        self.trees = (
            [F.TreeRound(tree, cache) for tree, cache in zip(trees, caches)]
            if trees
            else None
        )
        try:
            logits, tap = self.step(lm, tokens, caches, [None] * 48, TAP)
            if self.trees:
                assert all(t.complete(48) for t in self.trees)
            return self.cut("norm_head", logits, tap)
        finally:
            F._TREE = None
            self.trees = None


def make_model_step(layer_fn):
    src = inspect.getsource(IB.step)
    src = src.replace("[c[visit][0] for c in caches]", "[c[visit] for c in caches]")
    scope = dict(vars(IB), _layer=layer_fn)
    exec(compile(src, "<exp13-shared-step>", "exec"), scope)
    return scope["step"]


def ms(fn):
    mx.synchronize()
    start = perf_counter()
    out = fn()
    mx.eval(out)
    return 1000 * (perf_counter() - start)


def series(tag, cases, n=REPS):
    """Interleave cases in a deterministic shuffled order, with a twin warmup for each sample."""
    rng = random.Random(137)
    raw = defaultdict(list)

    def run():
        raw.clear()
        for _ in range(n):
            keys = list(cases)
            rng.shuffle(keys)
            for k in keys:
                cases[k]()
                WARM[tag + "/" + str(k)] += 1
                raw[k].append(cases[k]())
        return {k: list(v) for k, v in raw.items()}

    return observed(tag, run, lambda: [c() for c in cases.values()])


def eval_profile(tag, fresh, cut_setter, stages):
    tape = Cuts()
    cut_setter(tape)
    try:
        expected = fresh()()
        mx.eval(expected, [arrays for _, arrays in tape.saved])

        def timing(i):
            tape.reset(set(stages) - {"mega_moe"} if i == -1 else set(stages[:i]))
            fn = fresh()
            out = fn()
            assert tape.index == len(tape.saved)
            if i == len(stages) and not hasattr(tape, "verified"):
                assert all(mx.array_equal(x, y).item() for x, y in zip(out, expected))
                tape.verified = True
                tape.reset(set(stages))
                out = fresh()()
            return ms(lambda: out)

        with patch.object(F, "SCHEDULE_EVERY", 0):
            indices = range(-1 if "mega_moe" in stages else 0, len(stages) + 1)
            samples = series(tag, {i: partial(timing, i) for i in indices}, 3)
        cum = [mean(samples[i]) for i in range(len(stages) + 1)]
        return dict(
            component_ms={s: cum[i + 1] - cum[i] for i, s in enumerate(stages)},
            measured_without_mega_eval_ms=mean(samples[-1]) if -1 in samples else None,
            empty_eval_ms=cum[0],
            full_serial_eval_ms=cum[-1],
            samples_ms=samples,
            counts=dict(Counter(s for s, _ in tape.saved)),
            all_enabled_equal=True,
        )
    finally:
        cut_setter(identity)


def diff(a, b):
    d = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
    return float(mx.max(d).item())


def row_experts(visits, active=None):
    # Match the native Metal sigmoid, bias add and stable expert-id tie break.
    k = mx.fast.metal_kernel(
        name="exp13_route_keys",
        input_names=["l", "bias"],
        output_names=["y"],
        source="""uint i=thread_position_in_grid.x; float v=l[i];
        float s=1.0f/(1.0f+metal::precise::exp(metal::abs(v)));
        y[i]=(v<0.0f?s:1.0f-s)+bias[i%128];""",
    )
    keys = []
    for idx, _, _, _, logits in visits:
        bias = lm.model.layers[idx].mlp.e_score_correction_bias.astype(mx.float32)
        keys.append(
            k(
                inputs=[logits, bias],
                grid=(logits.size, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[logits.shape],
                output_dtypes=[mx.float32],
            )[0]
        )
    top = np.argsort(-np.asarray(mx.stack(keys)), axis=-1, kind="stable")[..., :8]
    if active is not None:
        top = top[:, active]
    return [len(np.unique(visit)) for visit in top]


def ladder(tag, probe, visits):
    def run(cap, keep=False):
        prev, outputs = [], []
        for idx, h, state, res, logits in visits:
            if prev:
                h = mx.depends([h], prev)[0]
            outs = probe.tables[cap][idx].forward(h, state, res, logits=logits)
            prev = list(outs)
            if keep:
                outputs.extend(outs)
        return outputs if keep else prev

    a, b = run(32, True), run(64, True)
    mx.eval(a, b)
    errors = [diff(x, y) for x, y in zip(a, b)]
    assert max(errors) == 0, (tag, errors)
    measured = series(tag, {c: partial(ms, partial(run, c)) for c in (32, 64)})
    return dict(
        samples_ms=measured,
        median_ms={k: median(v) for k, v in measured.items()},
        max_abs_by_output_and_window=errors,
    )


def target_shape(tag, states, names, width, probe):
    rows = [states[name] for name in names]
    tokens = mx.array([t for s in rows for t in s["proposal"][:width]])
    mx.eval(tokens)

    def fresh():
        caches = [fork_cache(s["cache"]) for s in rows]
        return partial(probe, tokens, caches, width)

    probe.cap = 32
    probe.mask = probe.conv_idx = None
    probe.capture = []
    full = fresh()()
    visits, probe.capture = probe.capture, None
    assert len(visits) == 48
    mx.eval(full, [list(row[1:]) for row in visits])
    union = row_experts(visits)
    refs = []
    for s in rows:
        logits, tapped = tgt.run(
            mx.array([s["proposal"][:width]]), fork_cache(s["cache"]), TAP
        )
        refs.append((logits[0], tapped))
    reference = (cat([r[0] for r in refs], 0), cat([r[1] for r in refs]))
    err = [diff(x, y) for x, y in zip(full, reference)]
    agrees = float(
        mx.mean(
            (mx.argmax(full[0], -1) == mx.argmax(reference[0], -1)).astype(mx.float32)
        ).item()
    )

    def native(cap):
        probe.cap = cap
        return ms(fresh())

    times = series(tag + "/target", {c: partial(native, c) for c in (32, 64)})
    probe.cap = 32
    costs = ladder(tag + "/op", probe, visits)
    stages = (
        "controllers_residuals",
        "dense_projections",
        "conv_and_prep",
        "kv_attention",
        "router",
        "mega_moe",
        "request_mlp_conv",
        "norm_head",
    )
    profile = eval_profile(
        tag + "/stages", fresh, lambda f: setattr(probe, "cut", f), stages
    )
    full_ms = median(times[32])
    profile["native_wall_minus_serial_eval_ms"] = (
        full_ms - profile["full_serial_eval_ms"]
    )
    extra = {}
    if width == 1 and len(rows) in (2, 4, 8):

        def ablate(mega, qrsg):
            probe.use_mega, probe.use_qrsg = mega, qrsg
            return ms(fresh())

        try:
            arms = {
                f"mega{m}_qrsg{q}": partial(ablate, m, q)
                for m in (0, 1)
                for q in (0, 1)
            }
            raw = series(tag + "/ablation", arms)
            med = {k: median(v) for k, v in raw.items()}
            extra["ablation"] = dict(
                samples_ms=raw,
                median_ms=med,
                saving_mega_with_qrsg_ms=med["mega0_qrsg1"] - med["mega1_qrsg1"],
                saving_qrsg_with_mega_ms=med["mega1_qrsg0"] - med["mega1_qrsg1"],
            )
        finally:
            probe.use_mega = probe.use_qrsg = True
    return dict(
        **extra,
        B=len(rows),
        W=width,
        rows=len(rows) * width,
        names=names,
        prefix_tokens=[len(s["ids"]) for s in rows],
        exact_union_by_visit=union,
        mean=mean(union),
        p50=median(union),
        p95=float(np.percentile(union, 95)),
        max=max(union),
        fraction_gt32=sum(v > 32 for v in union) / 48,
        mega=costs,
        target_ms={k: median(v) for k, v in times.items()},
        target_samples_ms=times,
        non_moe_inclusive_ms=full_ms - costs["median_ms"][32],
        stages=profile,
        reference_max_abs_logits_taps=err,
        reference_top1_row_agreement=agrees,
    )


@contextmanager
def plain_cuts(getcut):
    """Use the production step. Classify its MLP, complete attention, outer conv and remaining graph."""
    orig_layer = IB._layer
    src = inspect.getsource(orig_layer).replace(
        "hidden = layer.mlp(F.fused_norm_cast(layer.post_attention_layernorm, hidden))",
        'hidden = cut("mlp", layer.mlp(cut("dense_norms_controllers_head", F.fused_norm_cast(layer.post_attention_layernorm, hidden))))',
    )
    scope = dict(vars(IB))

    def cut(label, *vals):
        return getcut()(label, *vals)

    def attention(attn, lang, x, k, v, kvs, states):
        x, k, v = cut("dense_norms_controllers_head", x, k, v)
        return cut(
            "attention_including_qrsg_and_kv_conv",
            IB._attention(attn, lang, x, k, v, kvs, states),
        )

    def outer_conv(*args):
        return cut("outer_slot_conv", IB._sconv(*args))

    assert 'cut("mlp"' in src
    scope.update(cut=cut, _attention=attention, _sconv=outer_conv)
    exec(compile(src, "<exp13-plain-layer>", "exec"), scope)
    with patch.object(IB, "_layer", scope["_layer"]):
        yield


def plain_ablations(tag, fresh, probe):
    # Change only these two call sites of inkling_batch.step inside this process.
    # Keep the model loop, head, controllers, request KV access and all other convolutions.
    attention = inspect.getsource(IB._attention)
    lo = attention.index("    key_input = x if")
    hi = attention.index("    if attn.is_sliding:", lo)
    attention = (
        attention[:lo]
        + (
            "    q,k,v,r,sinks,gate = project(attn,x,key_input,value_input,x.shape[1])\n"
            "    key_input = x if key_input is None else key_input\n"
            "    value_input = x if value_input is None else value_input\n"
        )
        + attention[hi:]
    )
    attention = attention.replace("attn.q_proj(x), k, v, attn.r_proj(x)", "q, k, v, r")
    attention = attention.replace("    sinks = attn.sink_proj(x)\n", "").replace(
        "attn.gate_proj(x)", "gate"
    )
    gl = dict(vars(IB), project=probe.project)
    exec(compile(attention, "<exp13-plain-qrsg>", "exec"), gl)
    packed = gl["_attention"]

    def mega(layer, h, res, states):
        h = F.fused_norm_cast(layer.post_attention_layernorm, h)[0]
        logits = (K._gate_f32(layer.mlp) @ h.astype(mx.float32)[..., None])[..., 0]
        ci = layer.mlp_sconv.conv_idx
        native = probe.tables[32][layer.__dict__["_turbo_layer_idx"]]
        _, window = native.forward(h, states[ci][:1], res, logits=logits)
        y, states[ci] = IB.slot_short_convolution(
            states[ci],
            layer.mlp_sconv.conv.weight,
            window[:, 3:].astype(mx.bfloat16),
            4,
            res,
            mx.bfloat16,
        )
        return y

    original_src = inspect.getsource(IB._layer)
    src = original_src
    src = (
        src[: src.index("    hidden = layer.mlp(F.fused_norm_cast")]
        + "    return mega(layer,hidden,residual,states)"
    )
    ref = fresh()()
    mx.eval(ref)
    arm_errors = {}

    def run(m, q):
        attn = packed if q else IB._attention
        scope = dict(vars(IB), _attention=attn, mega=mega)
        exec(
            compile(src if m else original_src, "<exp13-plain-ablation>", "exec"), scope
        )
        with patch.object(IB, "_layer", scope["_layer"]):
            fn = fresh()
            key = f"mega{m}_qrsg{q}"
            if key not in arm_errors:
                output = fn()
                arm_errors[key] = [diff(x, y) for x, y in zip(output, ref)]
                fn = fresh()
            return ms(fn)

    arms = {f"mega{m}_qrsg{q}": partial(run, m, q) for m in (0, 1) for q in (0, 1)}
    raw = series(tag + "/step_ablation", arms)
    med = {k: median(v) for k, v in raw.items()}
    return dict(
        samples_ms=raw,
        median_ms=med,
        max_abs_logits_and_taps=arm_errors,
        saving_mega_alone_ms=med["mega0_qrsg0"] - med["mega1_qrsg0"],
        saving_qrsg_alone_ms=med["mega0_qrsg0"] - med["mega0_qrsg1"],
        saving_together_ms=med["mega0_qrsg0"] - med["mega1_qrsg1"],
    )


def plain_profile(states, names, probe):
    tag = "plain_profile/" + str(len(names))
    rows = [states[n] for n in names]
    tokens = mx.array([s["anchor"] for s in rows])
    orig_states = IB.stack_states(lm, [r["cache"] for r in rows])
    mx.eval(orig_states, tokens)
    current = [identity]

    def fresh():
        caches = [fork_cache(r["cache"]) for r in rows]
        stacked = [list(row) for row in orig_states]

        def run():
            out = IB.step(lm, tokens, caches, stacked, TAP)
            return current[0]("dense_norms_controllers_head", *out)

        return run

    wall = series(tag + "/wall", {0: lambda: ms(fresh())})[0]
    with plain_cuts(lambda: current[0]):
        parts = eval_profile(
            tag,
            fresh,
            lambda f: current.__setitem__(0, f),
            (
                "mlp",
                "attention_including_qrsg_and_kv_conv",
                "outer_slot_conv",
                "dense_norms_controllers_head",
            ),
        )
    return dict(
        B=len(names),
        names=names,
        plain_wall_samples_ms=wall,
        wall_ms=median(wall),
        bypass_ablation=plain_ablations(tag, fresh, probe),
        **parts,
    )


def tree_prices(tag, states, names, width, probe):
    rows = [states[n] for n in names]
    result = {}
    cap = width - 1
    for temp in (0, 1):
        for dc in (0, 1):
            trees, masks = [], []
            with patch.dict(os.environ, MLX_DSPARK_DCUT=str(dc)):
                mx.random.seed(137)
                for s in rows:
                    args = (s["cand"][:cap], s["scores"][:cap], cap, s["anchor"])
                    if temp:
                        tree, *_ = TS.device_sampled_tree(*args, 1.0, conv_k=4)
                        mask = tree.row_mask
                    else:
                        tree, mask = TS.device_tree_dcut(*args, conv_k=4)
                    trees.append(tree)
                    masks.append(mx.ones((width,), mx.uint8) if mask is None else mask)
            probe.mask = cat(masks, 0)
            probe.conv_idx = cat(
                [
                    mx.where(t.conv_idx < 3, t.conv_idx, t.conv_idx + i * width)
                    for i, t in enumerate(trees)
                ],
                0,
            )
            tokens = cat([t.tokens for t in trees], 0)
            mx.eval(
                probe.mask,
                probe.conv_idx,
                tokens,
                [t.depth for t in trees],
                [t.bits for t in trees],
            )

            def prepared(slots):
                probe.cap = slots
                caches = [fork_cache(s["cache"]) for s in rows]
                return partial(probe, tokens, caches, width, trees)

            try:
                probe.capture = []
                actual = prepared(32)()
                visits, probe.capture = probe.capture, None
                mx.eval(actual)
                expected = []
                for s, t, mask in zip(rows, trees, masks):
                    cache = fork_cache(s["cache"])
                    with T.row_mask_scope(mask):
                        logits, fused = tgt.verify_tree(t, cache, TAP)
                    mx.eval(logits, fused)
                    tgt.abort_tree(cache, width)
                    expected.append(logits[0])
                ref = cat(expected, 0)
                active = np.flatnonzero(np.asarray(probe.mask)).tolist()
                ai = mx.array(active)
                error = diff(actual[0][ai], ref[ai])
                top1 = float(
                    mx.mean(
                        (mx.argmax(actual[0][ai], -1) == mx.argmax(ref[ai], -1)).astype(
                            mx.float32
                        )
                    ).item()
                )
                union = row_experts(visits, active)
                raw = series(
                    tag + f"/tree/T{temp}/dc{dc}",
                    {c: lambda c=c: ms(prepared(c)) for c in (32, 64)},
                )
                result[f"T{temp}/dc{dc}"] = dict(
                    target_ms={k: median(v) for k, v in raw.items()},
                    samples_ms=raw,
                    active_rows=active,
                    active_union_by_visit=union,
                    tokens=tokens.tolist(),
                    parents=[t.parent.tolist() for t in trees],
                    active_ref_max_abs=error,
                    active_top1_agreement=top1,
                )
            finally:
                probe.mask = probe.conv_idx = probe.capture = None
                probe.cap = 32
    return result


def fork_dc(cache):
    result = []
    for entry in cache:
        c = copy(entry)
        c.keys, c.values = mx.array(entry.keys), mx.array(entry.values)
        result.append(c)
    return result


def fr_head(hidden, base_logits, row):
    fr = row["fr"]
    if fr["extra_q"] is not None:
        w, s, b, gs, bits = fr["extra_q"]
        extra = mx.quantized_matmul(
            hidden.astype(mx.float32), w, s, b, transpose=True, group_size=gs, bits=bits
        )
        logits = mx.concatenate([base_logits, extra], -1)
        ids = mx.concatenate([fr["sids_mx"], fr["extra_ids"]])
    else:
        logits, ids = base_logits, fr["sids_mx"]
    local = topk_ids(logits, draft.candidate_selector.top_k)
    unary = draft._transform_unary(mx.take_along_axis(logits, local, axis=-1))
    cand = ids[local]
    scores = draft.candidate_selector.lattice(cand, unary, hidden, row["anchor"])
    if draft._softcap_after:
        cap = draft.config.final_logit_softcapping
        scores = mx.tanh(scores / cap) * cap
    return cand, scores, walk_greedy(scores, cand)


def draft_matrix_bytes(fr):
    arrays = []

    def matrix(layer):
        arrays.extend([layer.weight, layer.scales, layer.biases])

    for layer in draft.layers:
        attn, mlp = layer.self_attn, layer.mlp
        matrix(attn.q_proj)
        arrays.extend(attn.__dict__["_turbo_kv_pack"][:3])
        matrix(attn.o_proj)
        arrays.extend(mlp.__dict__["_turbo_gu_pack"][:3])
        matrix(mlp.down_proj)
    matrix(draft.fc)
    backbone = sum(a.nbytes for a in arrays if a is not None)
    head = fr["sub_q"]
    return {
        "backbone": backbone,
        "shortlist_head": sum(
            x.nbytes for x in (head.weight, head.scales, head.biases) if x is not None
        ),
    }


def drafter_shape(tag, states, names, width):
    rows = [states[n] for n in names]
    cap = width - 1
    blocks = [
        mx.array(
            [
                [s["anchor"]]
                + [draft.config.mask_token_id] * (draft.draft_width(cap) - 1)
            ]
        )
        for s in rows
    ]
    b = len(rows)
    block, ctx = cat(blocks, 0), cat([s["ctx"] for s in rows], 0)
    base = fork_dc(rows[0]["dc"])
    for i, layer in enumerate(base):
        parts = [s["dc"][i] for s in rows]
        assert len({(c.offset, c._start, c._end) for c in parts}) == 1
        layer.keys, layer.values = (
            cat([c.keys for c in parts], 0),
            cat([c.values for c in parts], 0),
        )
    mx.eval(blocks, block, ctx, [c.keys for c in base], [c.values for c in base])

    def prepare(mode):
        if mode == "serial":
            copies = [fork_dc(s["dc"]) for s in rows]

            def run():
                outs = []
                for s, ids, cache in zip(rows, blocks, copies):
                    vars(draft)["_turbo_frspec"] = s["fr"]
                    out = draft.select_lattice(
                        ids, s["ctx"], cache, cap=cap, anchor_id=s["anchor"]
                    )
                    mx.eval(out)
                    outs.extend(out)
                return outs

            return run
        cache = fork_dc(base)

        def run():
            hidden = draft.forward_hidden(block, ctx, cache, logits_start=1)[:, :cap]
            if mode == "backbone":
                return hidden
            logits = K.quantized_head_rows(
                hidden.reshape(b * cap, -1).astype(mx.bfloat16), rows[0]["fr"]["sub_q"]
            ).reshape(b, cap, -1)
            return [
                a for i, s in enumerate(rows) for a in fr_head(hidden[i], logits[i], s)
            ]

        return run

    previous = vars(draft)["_turbo_frspec"]
    try:
        a, c = prepare("serial")(), prepare("batched")()
        mx.eval(a, c)
        # topk_ids is unordered. Compare top-K membership and the walked token path.
        overlap = []
        for i in range(b):
            left, right = np.asarray(a[3 * i]), np.asarray(c[3 * i])
            overlap.extend(len(set(x) & set(y)) / len(x) for x, y in zip(left, right))
        chain = [
            float(np.mean(np.asarray(a[3 * i + 2]) == np.asarray(c[3 * i + 2])))
            for i in range(b)
        ]
        samples = series(
            tag,
            {k: lambda k=k: ms(prepare(k)) for k in ("serial", "batched", "backbone")},
        )
    finally:
        vars(draft)["_turbo_frspec"] = previous
    return dict(
        B=b,
        W=width,
        names=names,
        layers=len(draft.layers),
        block_width=draft.draft_width(cap),
        pending_ctx_rows=3,
        major_matrix_bytes=draft_matrix_bytes(rows[0]["fr"]),
        effective_backbone_GBps=draft_matrix_bytes(rows[0]["fr"])["backbone"]
        / (median(samples["backbone"]) * 1e6),
        serial_over_batched=median(samples["serial"]) / median(samples["batched"]),
        median_ms={k: median(v) for k, v in samples.items()},
        samples_ms=samples,
        topk_overlap=mean(overlap),
        chain_match_fraction=chain,
    )


def acceptance():
    # Retain complete fresh-prefill semantics and first-round context while eliminating
    # repeated 6214-token prefill from this decode-only grid. Reuse immutable arrays,
    # not previously decoded tokens or acceptance records.
    original = G._prefill_tapped
    name = "long_code"
    ids = PROMPTS[name]
    cached = {}

    class Collector:
        @staticmethod
        def update_context(fused, ctx_offset=0, ctx_caches=None):
            cached.setdefault("pieces", []).append((ctx_offset, fused))

    base = tgt.make_cache()
    logits, _ = original(tgt, ids, base, TAP, drafter=Collector)
    mx.eval(logits, G._cache_arrays(base), [a for _, a in cached["pieces"]])

    def replay_prefill(target, tokens, cache, tap, drafter=None, **kw):
        if tokens != ids:
            return original(target, tokens, cache, tap, drafter=drafter, **kw)
        assert (
            kw.get("ctx_offset", 0) == 0
            and tap == TAP
            and not kw.get("marks")
            and not kw.get("on_mark")
        )
        cache[:] = fork_cache(base)
        for offset, hidden in cached["pieces"]:
            drafter.update_context(hidden, ctx_offset=offset)
        return logits, cached["pieces"][-1][1]

    runs = []
    with patch.object(G, "_prefill_tapped", replay_prefill):
        for width in WIDTHS:
            for name in (*CANON, "direct_chat"):
                for temp in (0, 1):
                    for mode in ("chain", "tree"):
                        for dc in (0, 1):
                            for seed in SEEDS if temp else (137,):
                                fn = partial(spec, name, temp, width, mode, dc, seed)
                                tag = f"accept/{name}/{temp}/{width}/{mode}/{dc}/{seed}"
                                row = observed(
                                    tag, lambda: fn(BUDGET), lambda: fn(BUDGET)
                                )
                                row["prefill_from_frozen_tensors"] = name == "long_code"
                                runs.append(row)
            print("acceptance width", width, len(runs), flush=True)
    return runs


def current_plain_ms(states, names):
    rows = [states[n] for n in names]
    ids = mx.array([s["anchor"] for s in rows])
    stacked = IB.stack_states(lm, [s["cache"] for s in rows])
    mx.eval(ids, stacked)

    def run():
        caches = [fork_cache(s["cache"]) for s in rows]
        st = [list(x) for x in stacked]
        return ms(lambda: IB.step(lm, ids, caches, st, TAP))

    return series("matched_plain/" + ",".join(names), {"step": run})["step"]


def summary(baseline, target, accepted, draft_rows):
    predictions, plain, gates = [], [], {}
    for price in target:
        b, w, cohort = price["B"], price["W"], price["cohort"]
        for temp in (0, 1):
            if w == 1:
                full = price["target_ms"][32]
                paired = median(price["matched_plain_step_ms"])
                sess = [
                    r
                    for r in baseline["session"]
                    if r["B"] == b and r["T"] == temp and r["cohort"] == "balanced"
                ][0]
                plain.append(
                    dict(
                        B=b,
                        T=temp,
                        cohort=cohort,
                        turbo_agg_tps=1000 * b / full,
                        turbo_user_tps=1000 / full,
                        same_prefix_plain_step_agg_tps=1000 * b / paired,
                        same_prefix_plain_step_user_tps=1000 / paired,
                        delta_vs_same_prefix_user_tps=1000 / full - 1000 / paired,
                        delta_vs_same_prefix_agg_tps=1000 * b / full
                        - 1000 * b / paired,
                        session_agg_tps=sess["aggregate_tps"],
                        delta_vs_session_agg_tps=1000 * b / full
                        - sess["aggregate_tps"],
                        delta_vs_session_user_tps=1000 / full - sess["per_user_tps"],
                    )
                )
                continue
            for regime, workloads in (
                [("mixed", CANON)]
                if cohort == "mixed"
                else [(cohort, ("chat_prose" if cohort == "chat" else "direct_chat",))]
            ):
                d = next(
                    r
                    for r in draft_rows
                    if (r["B"], r["W"], r["cohort"]) == (b, w, cohort)
                )
                for mode in ("tree", "chain"):
                    for dc in (0, 1):
                        arms = [
                            r
                            for r in accepted
                            if (r["W"], r["T"], r["mode"], r["dcut"])
                            == (w, temp, mode, dc)
                        ]
                        rates = [
                            sum(r["committed"] for r in arms if r["name"] == n)
                            / sum(r["rounds"] for r in arms if r["name"] == n)
                            for n in workloads
                        ]
                        e = mean(rates)
                        ref = [
                            r
                            for r in baseline["single_spec"]
                            if r["name"] in workloads and r["T"] == temp
                        ]
                        solo = sum(r["tokens"] for r in ref) / sum(
                            r["decode_s"] for r in ref
                        )
                        for drafter in ("serial", "batched"):
                            for slots in (32, 64):
                                target_ms = (
                                    price["tree_prices"][f"T{temp}/dc{dc}"][
                                        "target_ms"
                                    ][slots]
                                    if mode == "tree"
                                    else price["target_ms"][slots]
                                )
                                t = target_ms + d["median_ms"][drafter]
                                user = 1000 * e / t
                                predictions.append(
                                    dict(
                                        B=b,
                                        W=w,
                                        T=temp,
                                        regime=regime,
                                        mode=mode,
                                        dcut=dc,
                                        slots=slots,
                                        drafter=drafter,
                                        E_committed=e,
                                        round_ms=t,
                                        aggregate_tps=b * user,
                                        per_user_tps=user,
                                        matched_spec_tps=solo,
                                        gain_pct=100 * (b * user / solo - 1),
                                        passes=(
                                            b * user >= 145
                                            and user >= 50
                                            and b * user >= 1.3 * solo
                                            and 2 <= b <= 4
                                        ),
                                    )
                                )
    for temp in (0, 1):
        for regime in ("mixed", "chat", "direct_chat"):
            choices = [
                r
                for r in predictions
                if r["regime"] == regime and r["T"] == temp and 2 <= r["B"] <= 4
            ]
            for policy in ("locked_tree_serial", "locked_tree_batched", "any_tested"):
                selected = (
                    choices
                    if policy == "any_tested"
                    else [
                        r
                        for r in choices
                        if r["mode"] == "tree"
                        and r["dcut"] == 1
                        and r["drafter"] == policy.rsplit("_", 1)[1]
                        and r["slots"] == 32
                    ]
                )
                winner = max(
                    selected,
                    key=lambda r: min(
                        r["aggregate_tps"] / 145,
                        r["per_user_tps"] / 50,
                        r["aggregate_tps"] / (1.3 * r["matched_spec_tps"]),
                    ),
                )
                gates[f"T{temp}/{regime}/{policy}"] = dict(
                    result="PASS" if winner["passes"] else "FAIL",
                    closest_or_winning=winner,
                )
    return dict(
        strict_gate=gates,
        forecasts=predictions,
        plain=plain,
        interpretation="Forecasts combine measured target and draft wall times with measured single-user yield. "
        "Each tree price uses a per-request DFlash proposal, ancestry and row mask at a fixed prefix. Batch sampling, rollback, "
        "request scheduling and overlap can change a live result. Direct chat uses direct-channel target and "
        "draft prices. The comparison uses the matching workload's measured single-stream rate. "
        "The batched drafter can change proposals. Its forecasts assume serial acceptance. "
        "For mixed requests each workload has equal weight. Per-user TPS is the mean over requests.",
    )


def save(folder, name, value):
    path = folder / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Verify representative paths without output files.",
    )
    parser.add_argument(
        "--retry-run",
        metavar="UTC_RUN",
        help="Repeat all measurements in this incomplete run directory.",
    )
    args = parser.parse_args()
    start = utc()
    protected = protected_digest()
    ast.parse(SCRIPT.read_text())
    host("startup")
    ready()
    tables = {c: T._build_mega_moe_layers(lm.model.layers, c) for c in (32, 64)}
    probe = TargetProbe(tables)
    states = snapshots()
    if args.smoke:
        names = MIX[:2]
        check = target_shape("smoke", states, names, 3, probe)
        print(
            "shape",
            check["reference_max_abs_logits_taps"],
            check["reference_top1_row_agreement"],
        )
        print(
            "tree",
            tree_prices("smoke/tree", states, names, 3, probe)["T1/dc1"]["target_ms"],
        )
        print(
            "draft",
            drafter_shape("smoke/draft", states, names, 3)["chain_match_fraction"],
        )
        print("decomposition", plain_profile(states, names, probe)["counts"])
        print("session", session(names, 1, 4)["occupancy"])
        print("spec", spec("short_code", 1, 3, "chain", 0, 137, 12))
        print("final lock", lock())
        return
    folder = EXP / "runs" / (start.strftime("%Y%m%dT%H%M%SZ") + "-exp13a-probe")
    prior_attempts = []
    if args.retry_run:
        assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-exp13a-probe", args.retry_run)
        folder = EXP / "runs" / args.retry_run
        old = json.loads((folder / "runtime.json").read_bytes())
        assert old["stage"] == "incomplete" and old["end_lock"] == START_LOCK
        assert old["protected_end"] == protected
        prior_attempts = old.get("prior_attempts", []) + [
            {
                k: old[k]
                for k in (
                    "start",
                    "end",
                    "script_sha256",
                    "start_lock",
                    "end_lock",
                    "stage",
                    "command",
                )
            }
        ]
    else:
        folder.mkdir(parents=True, exist_ok=False)
    runtime = dict(
        start=start.isoformat(),
        prior_attempts=prior_attempts,
        start_lock=START_LOCK,
        protected_start=protected,
        expert_storage=[
            K.layer_spec(layer.mlp.switch_mlp.up_proj)[0] for layer in lm.model.layers
        ],
        root_head=cmd("git", "rev-parse", "HEAD"),
        command=shlex.join(
            ["env", "HF_HUB_OFFLINE=1", str(PYTHON), "-B", str(SCRIPT), *sys.argv[1:]]
        ),
        executable=sys.executable,
        python=sys.version,
        versions={p: version(p) for p in ("mlx", "mlx-vlm", "mlx-dspark", "numpy")},
        engine_file=IB.__file__,
        device=mx.device_info(),
        turbo=tgt.inkling_turbo,
        flags=ENV,
        ast_parse=True,
        script_sha256=sha(SCRIPT.read_bytes()),
        host_load_limit_1m=15,
        warmup="Full 128-token twin for Session and solo. Full same-seed 128-token warmup for each acceptance arm. "
        "Each microbenchmark sample has an immediately preceding discarded twin.",
        prefix_tokens={n: s["ids"] for n, s in states.items()},
        prompt_ids=PROMPTS,
    )

    def checkpoint(stage):
        runtime.update(stage=stage, warmups=dict(WARM), host_checks=CHECKS)
        save(folder, "runtime", runtime)
        print(stage, folder, flush=True)

    try:
        checkpoint("Session baseline")
        base = batch_baseline()
        base["decomposition"] = [
            plain_profile(states, MIX[:b], probe) for b in (2, 4, 8)
        ]
        save(folder, "batch_baseline", base)
        targets, drafts = [], []
        record = dict(
            cases=targets,
            router="Native sigmoid and correction bias, top eight per row, stable tie order.",
            slots="Bridge sets slots=min(slots_cap,8*rows) for projection grid depth. Scratch offsets depend on "
            "8*rows. Routing enumerates all active routes and distinct expert runs. Projection threads "
            "iterate u += groups.z until count[0]. Slots limit concurrent workgroups, not experts or routes.",
            core="Shared QRSG and output projections; separate real KV and convolution histories. W>=3 uses "
            "packed attention at eligible depths; W=1 uses SDPA. Price includes the request-specific MLP "
            "convolution repair because the native operation accepts only one initial history.",
            attribution="Serial cumulative graph-cut contrasts. Wall minus serial evaluation includes graph "
            "construction, scheduling and overlap. The 48-call MegaMoE ladder excludes the router matmul.",
        )
        checkpoint("Target and drafter microbenchmarks")
        for cohort, pool in (("mixed", MIX), ("chat", CHAT), ("direct_chat", DIRECT)):
            for b, w in PAIRS:
                tag = f"{cohort}/{b}/{w}"
                names = pool[:b]
                row = target_shape(tag, states, names, w, probe)
                row["cohort"] = cohort
                if w > 1:
                    row["tree_prices"] = tree_prices(tag, states, names, w, probe)
                if w == 1:
                    row["matched_plain_step_ms"] = current_plain_ms(states, names)
                targets.append(row)
                print(
                    "target",
                    tag,
                    round(row["target_ms"][32], 2),
                    row["max"],
                    flush=True,
                )
                save(folder, "expert_union_and_latency", record)
            for b, w in sorted(
                {(b, w) for b, w in PAIRS if w > 1}
                | {(b, w) for b in (1, 2, 3, 4) for w in (3, 4, 6)}
            ):
                row = drafter_shape(f"draft/{cohort}/{b}/{w}", states, pool[:b], w)
                drafts.append(dict(row, cohort=cohort))
        for row in targets:
            row["single_stream_controls"] = {
                str(w): {
                    "delta_mean_unique": row["mean"] - r["mean"],
                    "delta_mega_ms_cap32": row["mega"]["median_ms"][32]
                    - r["mega"]["median_ms"][32],
                }
                for w in (4, 8)
                for r in targets
                if (r["B"], r["W"], r["cohort"]) == (1, w, row["cohort"])
            }
        save(folder, "expert_union_and_latency", record)
        checkpoint("Acceptance grid")
        accepted = acceptance()
        save(
            folder,
            "short_width_acceptance",
            dict(
                runs=accepted,
                drafter=drafts,
                budget=BUDGET,
                bandwidth_note="Effective GB/s counts major quantized backbone weights once per batched call. Device DRAM transactions and bandwidth saturation were not measured.",
                warmup_tokens=BUDGET,
                seeds_T1=SEEDS,
                method="Chain explicitly disables sampled trees at T=1. Its D-Cut flag has no active tree. "
                "Raw committed counts include the last round before clipping to budget. "
                "The long prompt uses the original full-prefill caches, logits and hidden tensors. "
                "Batched DFlash runs the five layers on an aligned B-axis cache, shares the 65k head, "
                "and applies prompt-specific extra IDs and selector walks separately. This is a probe path.",
            ),
        )
        save(folder, "summary", summary(base, targets, accepted, drafts))
        runtime["completed"] = True
    finally:
        runtime.update(
            end=utc().isoformat(),
            end_lock=lock(),
            protected_end=protected_digest(),
            ast_parse=isinstance(ast.parse(SCRIPT.read_text()), ast.Module),
        )
        assert runtime["protected_end"] == protected
        assert runtime["script_sha256"] == sha(SCRIPT.read_bytes())
        checkpoint("complete" if runtime.get("completed") else "incomplete")


if __name__ == "__main__":
    main()
