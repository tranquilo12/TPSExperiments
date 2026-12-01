"""Measure the archived Experiment 11 stack on one quiet M3 Max GPU."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import gc
import gzip
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

sys.dont_write_bytecode = True
import mlx.core as mx
import numpy as np
from mlx_dspark import generate as G, inkling_turbo as T, inkling_kernels as K
from mlx_dspark import tree_sampling as TS
from mlx_dspark.tree import DraftTree, to_device
from mlx_dspark.sampling import truncate_probs
from bench_m3max_turbo2 import build_throughput_prompts, format_prompt, wait_quiet_host
from quality_stack import EXPERIMENT, REPLAY, load_v3

ROOT = EXPERIMENT.parents[1]
ENGINE = ROOT / "mlx-dspark"
RUNS = EXPERIMENT / "runs"
EXPECTED = "5746deaa6699aeeec8bb38ffd28157aab7e093caf2a45d6d14f48744024ab083"
SEEDS = (42, 137, 999, 2025, 7777)
EXTRA = {
    "chat_tcp": "Explain TCP congestion control clearly for a systems engineer. Cover AIMD, slow start, and the differences between CUBIC and BBR.",
    "chat_memo": "Write a concise engineering design memo on cache invalidation strategies for distributed read-through caches. Explain the trade-offs and recommend a strategy.",
    "chat_compare": "Compare SQLite and PostgreSQL for a local-first desktop application with sync. Explain the trade-offs for offline writes, conflict resolution, and deployment.",
}


def utc():
    return datetime.now(timezone.utc)


def command(*args):
    return subprocess.check_output(args).decode().strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def engine_hash():
    observed = digest(subprocess.check_output(["git", "-C", ENGINE, "diff", "HEAD", "--binary"]))
    if observed != EXPECTED:
        raise RuntimeError(f"Unexpected engine diff {observed}")
    return observed


def snapshot(folder):
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in EXPERIMENT.rglob("*")
            if p.is_file() and folder not in p.parents and "__pycache__" not in p.parts
            and p != Path(__file__).resolve()}


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def read(path):
    return json.loads(path.read_text())


def host():
    return dict(utc=utc().isoformat(), load=os.getloadavg(), thermal=command("pmset", "-g", "therm"),
                battery=command("pmset", "-g", "batt"))


def quiet():
    wait_quiet_host(max_load=15)
    h = host()
    thermal = h["thermal"].lower()
    limited = any(int(x) < 100 for x in re.findall(r"(?:speed_limit|scheduler_limit)\s*=\s*(\d+)", thermal))
    warning = any("warning level" in line and "no " not in line and not re.search(r"\b(normal|nominal|0)\b", line)
                  for line in thermal.splitlines())
    if limited or warning or h["load"][0] > 15:
        write(folder / ("host-stop-" + utc().strftime("%H%M%S%f") + ".json"), h)
        raise SystemExit(f"Host stop condition: {h}")
    return h


@contextmanager
def settings(**changes):
    previous = {k: os.environ.get(k) for k in changes}
    try:
        os.environ.update({k: str(v) for k, v in changes.items()})
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def identity(a, b):
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first is None and len(a) != len(b):
        first = min(len(a), len(b))
    return dict(identical=first is None, first_difference=first, comparable_length=min(len(a), len(b)))


def early_late(lengths, count):
    # Token 0 comes from prefill. Divide the crossing round by its emitted token share.
    out = []
    for low, high in ((0, min(count, 128)), (128, count)):
        pos, tokens, rounds, touched = 1, 0, 0., 0
        for raw in lengths:
            n = min(raw, count-pos)
            overlap = max(0, min(pos+n, high)-max(pos, low))
            if overlap:
                tokens += overlap
                touched += 1
                rounds += overlap/n
            pos += n
        out.append(dict(tokens=tokens, round_equivalents=rounds, touched_rounds=touched,
                        emitted_per_round=tokens/rounds if rounds else None))
    return out


def text_info(ids, prompt):
    raw = tok.decode(ids, skip_special_tokens=False)
    tail = tok.decode(prompt[-16:], skip_special_tokens=False)
    from mlx_dspark.anthropic_api import InklingChannelParser
    parser = InklingChannelParser()
    parts = parser.feed(raw, final=True)
    lengths = Counter()
    for channel, body in parts:
        body = re.sub(r"<\|[^|]+\|>", "", body)
        lengths["reasoning" if channel == "reasoning" else "visible"] += len(body.strip())
    return dict(prompt_tail=tail, first=raw[:220], last=raw[-220:],
                markers=re.findall(r"<\|content_(?:thinking|text)\|>", raw),
                text_characters=dict(lengths), starts_inside_think=False,
                ends_inside_think=parser.state=="content" and parser.channel=="reasoning")


def run_one(name, temp, seed=None, cap=7, tree=0):
    h = quiet()
    gc.collect()
    r = G.dflash_generate(tgt, tok, draft, prompt_ids=prompts[name], max_new_tokens=256,
                          max_draft_tokens=cap, temperature=float(temp), tree=tree, seed=seed,
                          top_p=1.0, top_k=0, lookup_drafts=False)
    return dict(workload=name, temperature=temp, seed=seed, max_draft_tokens=cap, tree=tree,
                decode_tps=r.decode_tokens_per_sec, ms_per_round=1000*r.decode_seconds/r.num_rounds,
                mean_accept_len=r.mean_accept_len, num_rounds=r.num_rounds, tree_rounds=r.tree_rounds,
                prefill_s=r.prefill_seconds, decode_s=r.decode_seconds, accept_lengths=r.accept_lengths,
                load1=h["load"][0], host=h, prompt_tokens=len(prompts[name]), generated_tokens=r.num_tokens,
                token_ids=r.token_ids, text=text_info(r.token_ids, prompts[name]),
                early_late=early_late(r.accept_lengths, r.num_tokens))


def pooled(rows):
    tokens = sum(r["generated_tokens"] for r in rows)
    rounds = sum(r["num_rounds"] for r in rows)
    sec = sum(r["decode_s"] for r in rows)
    return dict(accept=tokens/rounds, ms=sec*1000/rounds, tps=tokens/sec,
                arithmetic_mean_tps=mean(r["decode_tps"] for r in rows))


def decompose(data):
    result = {}
    for temp in (0, 1):
        p = {k: pooled([r for r in data if r["workload"] == k and r["temperature"] == temp]) for k in names}
        chat = p["chat_prose"]
        a, ms, tps = (chat[k] for k in ("accept", "ms", "tps"))
        vs = {}
        for name, other in p.items():
            if name == "chat_prose":
                continue
            alt_a = 1000*other["accept"]/ms
            alt_ms = 1000*a/other["ms"]
            diff = other["tps"]-tps
            numerator = .5*((alt_a-tps)+(other["tps"]-alt_ms))
            vs[name] = dict(other_accept_at_chat_ms_tps=alt_a, chat_accept_at_other_ms_tps=alt_ms,
                            gap_tps=diff, acceptance_contribution_tps=numerator,
                            latency_contribution_tps=diff-numerator)
        result[str(temp)] = dict(pooled=p, comparisons=vs, needed_accept_at_chat_ms=.1*ms,
                                 needed_ms_at_chat_accept=10*a, deficit_to_100=100-tps)
    return result


def baseline():
    rows = []
    for temp, seeds in ((0, (None, None)), (1, SEEDS)):
        for i, seed in enumerate(seeds, 1):
            for name in names:
                r = run_one(name, temp, seed)
                r["pass"] = i
                rows.append(r)
                print("baseline", temp, i, name, round(r["decode_tps"], 2), flush=True)
    archive = read(RUNS / "m3max_turbo3_final.json")
    with gzip.open(REPLAY, "rt") as f:
        replay = json.load(f)["rows"]
    with gzip.open(RUNS / "20261130T1745Z-v3-quality/tier3-v3-tokens.json.gz", "rt") as f:
        later = json.load(f)["rows"]
    checks = {}
    for name in names:
        a, b = [r for r in rows if r["temperature"] == 0 and r["workload"] == name]
        checks[name] = dict(pass_identity=identity(a["token_ids"], b["token_ids"]),
                            pass2_minus_pass1_tps=b["decode_tps"]-a["decode_tps"],
                            nov29_v2_vs_v3=archive["t0_summary"]["match_stats"][name])
        for rec in replay:
            if rec["workload"] == name:
                checks[name]["nov30_replay_"+rec["arm"]] = identity(a["token_ids"], rec["ids"])
        for rec in later:
            if rec["workload"] == name and rec["temp"] == 0 and rec["prompt_ids"] == prompts[name]:
                n = min(len(rec["ids"]), len(a["token_ids"]))
                checks[name]["nov30_quality_prefix"] = identity(a["token_ids"][:n], rec["ids"][:n])
        for t in (0, 1):
            old = archive[f"t{t}_summary"]["per_workload"][name]["turbo3_tps"]
            now = mean(r["decode_tps"] for r in rows if r["workload"] == name and r["temperature"] == t)
            checks[name][f"t{t}_timing"] = dict(nov29_tps=old, now_tps=now, delta=now-old)
    write(folder/"baseline.json", dict(runs=rows, checks=checks, decomposition=decompose(rows),
          historical_limit="Nov 29 saved no v3 token IDs. Nov 30 references are labeled separately.",
          accounting="accept_lengths include the raw final round. Token IDs include the first prefill token. Early/late excludes that token and prorates crossing rounds."))


def sweeps():
    rows = []
    def measure(group, name, temp, env=None, cap=7, tree=0):
        with settings(**(env or {})):
            for seed in (SEEDS[:3] if temp else (None,)):
                r = run_one(name, temp, seed, cap, tree)
                rows.append(dict(group=group, overrides=env or {}, **r))
        print(group, name, temp, cap, env, round(rows[-1]["decode_tps"], 2), flush=True)

    for enabled in (1, 0):
        for name in names:
            measure("frspec", name, 0, {"MLX_DSPARK_FRSPEC": enabled})
        measure("frspec", "chat_prose", 1, {"MLX_DSPARK_FRSPEC": enabled})
    for temp in (0, 1):
        params = ([(v, 1.) for v in (0., .1, .15, .2, .25, .3, .35)] + [(.15, 1.25), (.2, 1.25), (.2, 1.35)]
                  if not temp else [(v, 1.35) for v in (0., .04, .08, .12, .16, .2)] + [(.08, 1.)])
        for tau, gamma in params:
            measure("threshold", "chat_prose", temp, {f"MLX_DSPARK_DCUT_TAU_T{temp}": tau,
                    f"MLX_DSPARK_DCUT_GAMMA_T{temp}": gamma})
        for enabled in (1, 0):
            for cap in (3, 4, 5, 6, 7):
                measure("width", "chat_prose", temp, {"MLX_DSPARK_DCUT": enabled}, cap)
        for nodes in (10, 12):
            measure("wide", "chat_prose", temp, {f"MLX_DSPARK_TREE_NODES_T{temp}": nodes, "MLX_DSPARK_DCUT": 1})
        for name in EXTRA:
            measure("generalization", name, temp)
    for cap in (7, 4):
        measure("chain", "chat_prose", 0, cap=cap, tree=None)
    write(folder/"sweeps_and_generalization.json", dict(extra_prompts=EXTRA, runs=rows))


def main():
    global folder, tgt, tok, draft, prompts, names
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "start", "audit", "finish"), default="all")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    initial = engine_hash()
    if args.phase in ("start", "all"):
        if args.run_dir:
            parser.error("start creates a fresh run directory")
        folder = RUNS/(utc().strftime("%Y%m%dT%H%M%SZ")+"-chat-diagnosis")
        folder.mkdir()
        before = snapshot(folder)
        state = dict(utc=utc().isoformat(), main_head=command("git", "-C", ROOT, "rev-parse", "HEAD"),
                     engine_head=command("git", "-C", ENGINE, "rev-parse", "HEAD"), diff_sha256_before=initial,
                     versions={p:version(p) for p in ("mlx", "mlx-vlm", "mlx-dspark")},
                     device=mx.device_info(), host_start=host(), source_manifest=before,
                     main_diff_sha256=digest(subprocess.check_output(["git", "-C", ROOT, "diff", "HEAD", "--binary"])),
                     main_status=command("git", "-C", ROOT, "status", "--short"),
                     engine_status=command("git", "-C", ENGINE, "status", "--short"))
        write(folder/"runtime-start.json", state)
    else:
        folder = args.run_dir.resolve()
        assert folder.parent == RUNS and folder.name.endswith("-chat-diagnosis")
        state = read(folder/"runtime-start.json")
    print(args.phase, folder, flush=True)
    if args.phase == "finish":
        finish(state)
        return
    quiet()
    os.environ.update(MLX_DSPARK_TREE_NODES_T0="0", MLX_DSPARK_TREE_NODES_T1="0")
    tgt, tok, draft = load_v3()
    if Path(inspect.getfile(G)).resolve() != ENGINE/"src/mlx_dspark/generate.py":
        raise RuntimeError("Unexpected installed engine source")
    names = list(build_throughput_prompts())
    prompts = {k:format_prompt(tok, v) for k, v in (build_throughput_prompts() | EXTRA).items()}
    for t in (0., 1.):
        G.dflash_generate(tgt, tok, draft, prompt_ids=format_prompt(tok, "Say hi in 10 words."),
                          max_new_tokens=24, max_draft_tokens=7, temperature=t, tree=0,
                          top_p=1., top_k=0, seed=42 if t else None, lookup_drafts=False)
    mx.clear_cache()
    gc.collect()
    if args.phase in ("start", "all"):
        write(folder/"stack.json", tgt.inkling_turbo)
        baseline()
        sweeps()
    if args.phase in ("audit", "all"):
        audit()
    if args.phase == "all":
        finish(state)
    engine_hash()


def milliseconds(start):
    return (perf_counter()-start)*1000


@contextmanager
def split_hidden(enabled, numbers):
    original = draft.forward_hidden
    missing = object()
    prior = vars(draft).get("forward_hidden", missing)
    def measured(*args, **kwargs):
        start = perf_counter()
        result = original(*args, **kwargs)
        mx.eval(result)
        numbers["forward_hidden_ms"] = milliseconds(start)
        return result
    try:
        if enabled:
            object.__setattr__(draft, "forward_hidden", measured)
        yield
    finally:
        if enabled:
            if prior is missing:
                object.__delattr__(draft, "forward_hidden")
            else:
                object.__setattr__(draft, "forward_hidden", prior)


@contextmanager
def capture_mega():
    layers = tgt.model.language_model.model.layers
    table = inspect.getclosurevars(type(layers[0]).__call__).nonlocals["mega_layers"]
    original = list(table)
    captured = []
    class Probe:
        def __init__(self, i):
            self.i = i

        def forward(self, x, conv, residual, **kwargs):
            captured.append((layers[self.i], original[self.i], x, conv, residual, kwargs))
            return original[self.i].forward(x, conv, residual, **kwargs)
    try:
        table[:] = [Probe(i) for i in range(len(original))]
        yield captured
    finally:
        table[:] = original


def routing(visits, mask):
    assert len(visits) == 48
    indices = []
    for layer, _, x, _, _, kw in visits:
        moe = layer.mlp
        # logits is the actual K._gate_f32(moe) @ x.float32 supplied to MegaMoE.
        assert kw["logits"].shape == (8, 128) and x.shape[0] == 8 and moe.top_k == 8
        score = mx.sigmoid(kw["logits"]) + moe.e_score_correction_bias
        indices.append(mx.argpartition(-score, 7, axis=-1)[:, :8])
    top = mx.stack(indices)
    mx.eval(top)
    active = np.asarray(mask, dtype=bool)
    return [(len(np.unique(v)), len(np.unique(v[active]))) for v in np.asarray(top)]


def verify(dt, cache, tap, mask):
    with T.row_mask_scope(mask):
        logits, fused = tgt.verify_tree(dt, cache, tap)
    mx.eval(logits, fused)
    return logits, fused


def sampled_args(logits, tree, aux):
    q, idx, candidates = aux
    p = truncate_probs(mx.softmax(logits[0].astype(mx.float32), axis=-1), 1., 0)
    at = mx.take_along_axis(p, candidates, axis=-1)
    mx.eval(at, q, idx, candidates)
    return (p, np.asarray(at), tree.tokens, tree.parent, np.asarray(q), np.asarray(idx), np.asarray(candidates))


def trace_proposals(args, rng, mask):
    # Mirror just the sparse verifier's sibling tests. Check its path against production.
    _, at, tokens, parents, qs, indices, _ = args
    path, tests = [0], []
    while True:
        cur = path[-1]
        p = at[cur].astype(np.float64)
        outside = max(0., 1.-float(p.sum()))
        for child in range(1, len(tokens)):
            if parents[child] != cur or not mask[child]:
                continue
            k = indices[child]
            q = qs[child].astype(np.float64)
            if q[k] <= 0:
                continue
            u = float(rng.random())
            ratio = min(1., float(p[k]/q[k]))
            accepted = u < ratio
            if not accepted:
                p = np.maximum(0., p-q)
                z = float(p.sum())+outside
                accepted = z <= 1e-12
                if not accepted:
                    p /= z
                    outside /= z
            tests.append(dict(parent=cur, child=child, token=tokens[child], depth=len(path),
                              accepted=accepted, probability=ratio, uniform=u))
            if accepted:
                path.append(child)
                break
        else:
            return path, tests


def distributions(logits, rows):
    z = logits[0, mx.array(rows)].astype(mx.float32)
    lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
    p = mx.exp(lp)
    entropy = -mx.sum(p*lp, axis=-1)
    top = mx.max(p, axis=-1)
    mx.eval(entropy, top)
    return list(zip(entropy.tolist(), top.tolist()))


def trim(tokens, remaining, eos):
    result = []
    for t in tokens[:remaining]:
        result.append(t)
        if t in eos:
            break
    return result


@G._with_sdpa_split
@G._with_multirow
@G._with_small_m
def measured_loop(name, temp, shadow=False, audit_data=None):
    """The two production tree paths with optional untimed unmasked replay."""
    cfg = draft.config
    cap = 7
    tap = list(cfg.target_layer_ids)
    prompt = prompts[name]
    eos = G.eos_token_ids(tok)
    initial_host = quiet()
    if temp:
        mx.random.seed(42)
    rng = np.random.default_rng(42)
    draft.prepare_frspec_prompt(prompt)
    fr = vars(draft)["_turbo_frspec"]
    extra = [] if fr["extra_ids"] is None else fr["extra_ids"].tolist()
    short = fr["sids_set"] | set(extra)
    tgt.reset_spec()
    cache, dc = G._make_target_cache(tgt), draft.make_cache()
    logits, ctx = G._prefill_tapped(tgt, prompt, cache, tap)
    mx.eval(logits)
    G._release_prefill_scratch(tgt, len(prompt))
    if cfg.layer_types and all(t == "sliding_attention" for t in cfg.layer_types) and cfg.sliding_window:
        drop = max(0, ctx.shape[1]-(cfg.sliding_window-1))
        if drop:
            ctx = ctx[:, drop:]
            for c in dc:
                G.skip_ctx(c, drop)
    pending = G._pick(logits[0, -1], temp, 1., 0)
    h, p = distributions(logits[:, -1:], [0])[0]
    first = dict(token=pending, entropy=h, top1=p, shortlist=pending in short)
    output, rounds = [pending], []
    while len(output) < 256 and pending not in eos:
        n_before = len(output)
        audit_here = (shadow and not temp and name == "chat_prose" and n_before >= 128 and "ladder" not in audit_data)
        if audit_here:
            prior_dc = deepcopy(dc)
        stage = {}
        clock = perf_counter()
        width = draft.draft_width(cap)
        block = mx.array([[pending]+[cfg.mask_token_id]*(width-1)])
        with split_hidden(name == "chat_prose" and not shadow, stage):
            cand, scores, _ = draft.select_lattice(block, ctx, dc, cap=cap, anchor_id=pending)
            mx.eval(cand, scores)
        stage["drafter_select_lattice_ms"] = milliseconds(clock)
        if "forward_hidden_ms" in stage:
            stage["frspec_head_selector_ms"] = stage["drafter_select_lattice_ms"]-stage["forward_hidden_ms"]
        clock = perf_counter()
        if temp:
            dt, *aux = TS.device_sampled_tree(cand, scores, cap, pending, temp, conv_k=tgt._tree_conv_k())
            mask = dt.row_mask
            mx.eval(aux)
        else:
            dt, mask = TS.device_tree_dcut(cand, scores, cap, pending, tgt._tree_conv_k(), tau=TS.dcut_tau_t0())
        mx.eval(dt.tokens, dt.parent, dt.depth, dt.bits, dt.anc, dt.conv_idx, mask)
        stage["tree_build_ms"] = milliseconds(clock)
        if shadow:
            tree = dt.to_host()
            kept = mask.tolist()
            # Recompute inactive rows with all experts enabled. Masked logits are invalid there.
            if audit_here:
                audit_data.update(denominator(cache, tree, tap, prompt+output[:-1], prior_dc, ctx, pending))
            if not temp:
                with capture_mega() as visits:
                    full, _ = verify(dt, cache, tap, None)
                distinct = routing(visits, kept)
                del visits
            else:
                full, _ = verify(dt, cache, tap, None)
            tgt.abort_tree(cache, dt.width)
            if temp:
                # The production sampler draws at most one MLX categorical, for
                # an outside-shortlist bonus. Reuse its next key without advancing it.
                key = mx.random.split(mx.random.state[0], 2)[1]
                def sample_at_key(p):
                    return mx.random.categorical(mx.log(p + 1e-20), key=key)
                with patch.object(TS, "sample_probs", sample_at_key):
                    fp, fb = TS.verify_sampled_tree_sparse_gpu(
                        *sampled_args(full, tree, aux), deepcopy(rng), row_mask=None)
            else:
                fp, fb = TS.walk_masked(tree, mx.argmax(full[0], axis=-1).tolist(), None)
        clock = perf_counter()
        if shadow and not temp:
            with capture_mega() as masked_visits:
                logits, fused = verify(dt, cache, tap, mask)
            masked_distinct = routing(masked_visits, kept)
            del masked_visits
        else:
            logits, fused = verify(dt, cache, tap, mask)
        stage["target_verify_tree_ms"] = milliseconds(clock)
        clock = perf_counter()
        kept = mask.tolist()
        tree = dt.to_host()
        if temp:
            args = sampled_args(logits, tree, aux)
            rng_before = deepcopy(rng) if not shadow else None
            path, bonus = TS.verify_sampled_tree_sparse_gpu(*args, rng, row_mask=kept)
        else:
            tt = mx.argmax(logits[0], axis=-1).tolist()
            path, bonus = TS.walk_masked(tree, tt, kept)
        stage["post_verify_and_accept_ms"] = milliseconds(clock)
        clock = perf_counter()
        raw = [tree.tokens[k] for k in path[1:]] + [bonus]
        emitted = trim(raw, 256-n_before, eos)
        tgt.commit_tree(cache, path)
        ctx = fused[:, mx.array(path), :]
        output.extend(emitted)
        pending = output[-1]
        mx.eval(ctx, G._cache_arrays(cache))
        stage["commit_and_misc_ms"] = milliseconds(clock)
        if shadow:
            full_raw = [tree.tokens[k] for k in fp[1:]]+[fb]
            rec = dict(path=path, uncut_path=fp, masked_raw=len(raw), uncut_raw=len(full_raw),
                       masked_emitted=len(emitted), uncut_emitted=len(trim(full_raw, 256-n_before, eos)))
            if not temp:
                rec["distinct_by_visit"] = [(all_full, active_real) for (all_full,_),(_,active_real)
                                            in zip(distinct, masked_distinct, strict=True)]
                rec["masked_all_distinct"] = [all_masked for all_masked,_ in masked_distinct]
                rec["active_route_count_disagreements"] = sum(x[1]!=y[1] for x,y in zip(distinct,masked_distinct))
            rounds.append(rec)
            continue
        cand_ids = cand.tolist()
        stats = distributions(logits, path)
        events = []
        for j, (parent, token) in enumerate(zip(path, raw)):
            children = tree.children[parent]
            matching = [c for c in children if tree.tokens[c] == token]
            active = [c for c in children if kept[c]]
            entropy, top1 = stats[j]
            events.append(dict(depth=j+1, parent=parent, token=token, emitted=j<len(emitted),
                               shortlist=token in short, top_k=(token in cand_ids[j] if j<cap else None),
                               in_tree=bool(matching), cut_match=any(not kept[c] for c in matching),
                               active_match=any(kept[c] for c in matching), accepted=j<len(path)-1,
                               has_children=bool(children), has_active_children=bool(active),
                               entropy=entropy, top1=top1))
        tests = []
        if temp:
            check, tests = trace_proposals(args, rng_before, kept)
            assert check == path
        rounds.append(dict(stages=stage, tokens=tree.tokens, parents=tree.parent, mask=kept,
                           path=path, active=sum(kept), max_depth=max(tree.depth),
                           active_max_depth=max(d for d,k in zip(tree.depth,kept) if k),
                           branched=not tree.is_chain(), events=events, proposal_tests=tests))
    tgt.flush_pending()
    return dict(workload=name, temperature=temp, seed=42 if temp else None, host=initial_host,
                shortlist_active=fr["prompt_active"], shortlist_size=len(short), extra_ids=extra,
                prefill_token=first, token_ids=output, rounds=rounds)


def event_stats(events):
    if not events:
        return dict(n=0)
    return dict(n=len(events), shortlist_misses=sum(not e["shortlist"] for e in events),
                shortlist_miss_rate=mean(not e["shortlist"] for e in events),
                entropy_nats=mean(e["entropy"] for e in events), mean_top1=mean(e["top1"] for e in events),
                top1_lt_05=mean(e["top1"]<.5 for e in events), top1_lt_08=mean(e["top1"]<.8 for e in events))


def funnel(row, reference):
    rounds = row["rounds"]
    events = [e for r in rounds for e in r["events"]]
    rejected = [e for e in events if not e["accepted"] and e["depth"]<=7]
    def losses(e):
        if e["accepted"]:
            return "accepted"
        if e["depth"] > 7:
            return "full_depth_bonus"
        if not e["shortlist"] and row["shortlist_active"]:
            return "outside_shortlist"
        if not e["top_k"]:
            return "outside_top_k"
        if not e["in_tree"]:
            return "no_matching_child"
        if not e["active_match"]:
            return "matching_child_masked"
        return "active_child_resampled"
    depth = []
    for d in range(1, 8):
        reached = [e for e in events if e["depth"] == d]
        n = sum(e["accepted"] for e in reached)
        depth.append(dict(depth=d, reached=len(reached), accepted=n,
                          conditional=n/len(reached) if reached else None, survival=n/len(rounds),
                          funnel=dict(Counter(losses(e) for e in reached)), **event_stats(reached)))
    stages = {k:mean(r["stages"][k] for r in rounds) for k in rounds[0]["stages"]}
    total = sum(v for k,v in stages.items() if k not in ("forward_hidden_ms","frspec_head_selector_ms"))
    active = [r["active"] for r in rounds]
    return dict(depth=depth, funnel=dict(Counter(losses(e) for e in events)),
                first_reject=event_stats(rejected),
                terminal_with_active_proposal=event_stats([e for e in rejected if e["has_active_children"]]),
                all_raw_commits=event_stats(events),
                emitted_including_prefill=event_stats([row["prefill_token"]]+[e for e in events if e["emitted"]]),
                active=dict(mean=mean(active), min=min(active), max=max(active), histogram=dict(Counter(active))),
                mean_max_depth=mean(r["max_depth"] for r in rounds), branched_fraction=mean(r["branched"] for r in rounds),
                stage_means_ms=stages, sum_synced_ms=total, baseline_ms=reference["ms_per_round"],
                sync_minus_baseline_ms=total-reference["ms_per_round"])

def sample_times(fn, prepare=None, repeats=9):
    h = quiet()
    ts = []
    for i in range(repeats+2):
        arg = prepare() if prepare else None
        start = perf_counter()
        out = fn(arg)
        mx.eval(out)
        elapsed = milliseconds(start)
        if i>=2:
            ts.append(elapsed)
    return dict(median_ms=median(ts), samples_ms=ts, host=h)


@contextmanager
def capture_components(lm):
    # Capture production controller and residual calls once. The replay reuses their
    # original arguments, including the visit-specific number of residual blocks.
    calls = defaultdict(list)
    projections = []
    modules = {}
    for layer in lm.model.layers:
        modules[id(layer.self_attn)] = "attention"
        modules[id(layer.self_attn.o_proj)] = "o_proj"
        for mod in (layer.attention_input, layer.mlp_input):
            if mod is not None:
                modules[id(mod)] = "residual"
        for ctrl in (getattr(layer,"controllers",None) or {}).values():
            modules[id(ctrl)] = "controllers"
    modules[id(lm.model.final_input)] = "residual"
    classes = {type(x) for layer in lm.model.layers for x in
               (layer.self_attn, layer.self_attn.o_proj, layer.attention_input, layer.mlp_input,
                *(getattr(layer,"controllers",None) or {}).values()) if x is not None}
    classes.add(type(lm.model.final_input))

    def freeze(args):
        return tuple(list(a) if isinstance(a,list) else a for a in args)

    def observe_method(original):
        def wrapped(instance, *args, **kw):
            group = modules.get(id(instance))
            if group == "attention":
                projections.append(dict(layer=instance, inputs=args))
            elif group == "o_proj":
                projections[-1]["o_input"] = args[0]
            elif group:
                calls[group].append((original, (instance, *freeze(args)), kw.copy()))
            return original(instance, *args, **kw)
        return wrapped

    def observe_fn(original, group):
        def wrapped(*args, **kw):
            calls[group].append((original, freeze(args), kw.copy()))
            return original(*args, **kw)
        return wrapped

    with ExitStack() as stack:
        for cls in classes:
            stack.enter_context(patch.object(cls, "__call__", observe_method(cls.__call__)))
        for name, group in (("fused_attn_ctrl_norm_3","controllers"),("fused_mlp_ctrl_norm","controllers"),
                            ("fused_res_norm_cast","residual")):
            stack.enter_context(patch.object(T, name, observe_fn(getattr(T,name),group)))
        original_head = lm._logits_from_norm
        def capture_head(h):
            calls["head"].append((original_head, (h,), {}))
            return original_head(h)
        with patch.object(lm, "_logits_from_norm", capture_head):
            yield calls, projections


def components(dt, cache, tap, active, dc, pending_ctx, anchor):
    """Replay genuine MegaMoE arguments and the Turbo projection packs for this tree."""
    w = dt.width
    mask = mx.array([1]*active+[0]*(w-active), dtype=mx.uint8) if active is not None else None
    lm = tgt.model.language_model
    with capture_mega() as visits, capture_components(lm) as (calls, projections):
        verify(dt, cache, tap, mask)
    assert len(calls["head"])==1 and calls["residual"] and calls["controllers"]
    assert len(projections)==48 and all("o_input" in p for p in projections)
    tgt.abort_tree(cache, w)
    assert len(visits) == 48
    # Pre-resolve all non-timed arguments so cache allocation cannot enter component replay.
    mx.eval([(x,c,r,kw["cidx"],kw["logits"]) for _,_,x,c,r,kw in visits])
    def mega(_):
        outputs = []
        for layer, native, x, c, res, kw in visits:
            gate = K._gate_f32(layer.mlp)
            logits = (gate @ x.astype(mx.float32).reshape(w,-1,1)).reshape(w,-1)
            outputs.extend(native.forward(x, c, res, logits=logits, cidx=kw["cidx"], row_mask=mask))
        return outputs
    values = dict(mega_moe_48_ms=sample_times(mega))
    if w == 8 and active == 4:
        return values
    # As in the component profiler, isolate operator groups. Use a genuine per-visit
    # hidden state as the shape-matched input. Isolated kernels are not additive.
    def dense(_):
        out = []
        for projection in projections:
            a = projection["layer"]
            args = projection["inputs"]
            x = args[0]
            key_in, value_in = (x,x) if len(args) == 1 else args[1:3]
            pack = a.__dict__["_turbo_qrsg"]
            single = len(args) == 1
            if single and pack[0] == "q_split" and pack[5] is not None:
                _, (_,_,_,gs,bits,mode), _, nq, _, (qw,qs,qb), (kw,_,_) = pack
                qgv = mx.quantized_matmul(x,qw,qs,qb,transpose=True,group_size=gs,bits=bits,mode=mode)
                out.extend((qgv, x @ kw.T))
            else:
                out.extend((a.k_proj(key_in), a.v_proj(value_in)))
                if pack[0] == "bf16_all4":
                    _, weight, nq, _, _ = pack
                    all4 = x @ weight.T
                    out.append(all4)
                else:
                    _, (qw,qs,qb,gs,bits,mode), rs, nq, _, _, _ = pack
                    qg = mx.quantized_matmul(x,qw,qs,qb,transpose=True,group_size=gs,bits=bits,mode=mode)
                    out.extend((qg, x @ rs.T))
            out.append(a.o_proj(projection["o_input"]))
        return out

    def replay(group):
        return [fn(*args,**kw) for fn,args,kw in calls[group]]

    cap = w-1
    block = mx.array([[anchor]+[draft.config.mask_token_id]*(draft.draft_width(cap)-1)])
    mx.eval(block, pending_ctx)
    def lattice(c):
        ids, scores, _ = draft.select_lattice(block,pending_ctx,c,cap=cap,anchor_id=anchor)
        return ids, scores
    values.update(attention_dense_48_ms=sample_times(dense), lm_head_ms=sample_times(
        lambda _: replay("head")), loop_controllers_ms=sample_times(lambda _:replay("controllers")),
        residuals_ms=sample_times(lambda _:replay("residual")), drafter_select_lattice_ms=sample_times(lattice, lambda:deepcopy(dc)))
    values["loop_controllers_ms"]["calls"] = len(calls["controllers"])
    values["residuals_ms"]["calls"] = len(calls["residual"])
    return values


def denominator(cache, tree, tap, prefix, dc, ctx, pending):
    kk = tgt._tree_conv_k()
    trees = {w:to_device(DraftTree(tree.tokens[:w], tree.parent[:w]), kk) for w in range(2,9)}
    masks = {a:mx.array([1]*a+[0]*(8-a), dtype=mx.uint8) for a in range(2,9)}
    for dt in trees.values():
        mx.eval(dt.tokens, dt.depth, dt.parent, dt.conv_idx, dt.bits, dt.anc)
    mx.eval(list(masks.values()), G._cache_arrays(cache))
    raw = defaultdict(list)
    order = [(mode,a) for mode in ("masked","hard") for a in range(2,9)]
    rng = np.random.default_rng(711)
    quiet_checks = []
    for i in range(13):
        quiet_checks.append(quiet())
        rng.shuffle(order)
        for mode, a in order:
            w = 8 if mode=="masked" else a
            start = perf_counter()
            verify(trees[w], cache, tap, masks[a] if mode=="masked" else None)
            dt = milliseconds(start)
            tgt.abort_tree(cache, w)
            if i >= 2:
                raw[(mode,a)].append(dt)
    ladder = {}
    for mode in ("masked","hard"):
        times = {a:median(raw[(mode,a)]) for a in range(2,9)}
        ladder[mode] = {a:dict(median_ms=t, samples_ms=raw[(mode,a)],
                               saved_vs_8_ms=times[8]-t,
                               saved_per_pruned_row_ms=(times[8]-t)/(8-a) if a<8 else None,
                               marginal_saved_vs_next_row_ms=times[a+1]-t if a<8 else None)
                        for a,t in times.items()}
    comp = {label:components(trees[w], cache, tap, a, dc, ctx, pending)
            for label,w,a in (("hard4",4,None),("hard8",8,None),("mask4",8,4),("mask8",8,8))}
    return dict(ladder=ladder, component_timings=comp, prefix=prefix, context_tokens=len(prefix),
                tree_tokens=tree.tokens, tree_parents=tree.parent, host_checks=quiet_checks,
                methodology="One real mid-output greedy chat cache. Abort restores original KV offsets and convolution states. Eleven interleaved samples after two warmups. Hard trees retain the first W topological rows. Masked trees keep the first active rows. Component timings are isolated replays, not additive shares. MegaMoE includes its gate and fused convolution. Dense projections replay the Turbo packs. Controller and residual groups replay captured production calls with their original operands. Fused groups include their normalization.")


def refresh_channels():
    # Decode saved IDs with the installed tokenizer. This does not run the model.
    for filename in ("baseline.json", "sweeps_and_generalization.json"):
        path = folder/filename
        doc = read(path)
        if all(r["text"]["markers"] for r in doc["runs"]):
            continue
        for row in doc["runs"]:
            row["text"] = text_info(row["token_ids"], prompts[row["workload"]])
        temp_path = path.with_suffix(".channels")
        write(temp_path, doc)
        temp_path.replace(path)


def audit():
    refresh_channels()
    base = read(folder/"baseline.json")["runs"]
    b_rows, c_data = [], {}
    for temp in (0,1):
        for name in names:
            checkpoint = folder/f".audit-{temp}-{name}.json"
            if checkpoint.exists():
                saved = read(checkpoint)
                b_rows.append(saved["row"])
                for k,v in saved["audit_data"].items():
                    if k == "routing":
                        c_data.setdefault(k,{}).update(v)
                    else:
                        c_data[k] = v
                continue
            row = measured_loop(name, temp)
            reference = next(r for r in base if r["temperature"]==temp and r["workload"]==name)
            row["identity_vs_A"] = identity(row["token_ids"], reference["token_ids"])
            if not row["identity_vs_A"]["identical"]:
                raise RuntimeError(f"Instrumented tokens differ: {name}, {temp}, {row['identity_vs_A']}")
            row["aggregates"] = funnel(row, reference)
            shadow = measured_loop(name, temp, True, c_data)
            assert shadow["token_ids"] == row["token_ids"]
            visits = []
            for r, replay in zip(row["rounds"], shadow["rounds"], strict=True):
                assert r["path"] == replay["path"]
                if not temp:
                    visits.append(dict(active=r["active"], visits=replay.pop("distinct_by_visit")))
                r["uncut_replay"] = replay
            count = len(row["rounds"])
            agg = row["aggregates"]
            agg["replay_totals"] = {k:sum(r["uncut_replay"][k] for r in row["rounds"])
                                    for k in ("masked_raw","uncut_raw","masked_emitted","uncut_emitted")}
            if visits:
                flat = [(a,b,r["active"]) for r in visits for a,b in r["visits"]]
                c_data.setdefault("routing",{})[name] = dict(rounds=visits, visit_count=len(flat),
                    mean_distinct_all=mean(a for a,b,k in flat), mean_distinct_active=mean(b for a,b,k in flat),
                    mean_distinct_per_active_row=mean(b/k for a,b,k in flat),
                    pooled_distinct_per_active_row=sum(b for a,b,k in flat)/sum(k for a,b,k in flat),
                    mean_distinct_per_all_row=mean(a/8 for a,b,k in flat))
            b_rows.append(row)
            new_data = dict(routing={name:c_data["routing"][name]}) if not temp else {}
            if not temp and name == "chat_prose":
                new_data.update({k:v for k,v in c_data.items() if k!="routing"})
            write(checkpoint, dict(row=row, audit_data=new_data))
            print("audit", temp, name, count, "rounds; token identity verified", flush=True)
    overall_depth = {}
    for t in (0,1):
        all_rounds = [r for row in b_rows if row["temperature"]==t for r in row["rounds"]]
        by_depth = []
        for d in range(1,8):
            reached = [e for r in all_rounds for e in r["events"] if e["depth"]==d]
            n = sum(e["accepted"] for e in reached)
            by_depth.append(dict(depth=d, reached=len(reached), accepted=n,
                                 conditional=n/len(reached) if reached else None, survival=n/len(all_rounds)))
        overall_depth[t] = by_depth
    write(folder/"funnel_and_stages.json", dict(runs=b_rows, combined_depth=overall_depth,
        definitions="A round emits an accepted path and a terminal token. First-reject counts the terminal slot through depth 7, including exhausted trees. Terminal-with-active-proposal excludes leaves. Proposal tests retain individual rejected siblings. Raw includes final overshoot. Emitted includes the prefill token. Target entropy uses raw logits at temperature one. Unmasked replay uses the same prefix, tree and random stream with new unmasked logits. Summed synced stages exclude diagnostic statistics; their difference from baseline also contains synchronization and bookkeeping costs."))
    write(folder/"denominator_audit.json", c_data)


def finish(state):
    import ast
    ast.parse(Path(__file__).read_text())
    baseline_data = read(folder/"baseline.json")
    base = baseline_data["runs"]
    measured = read(folder/"funnel_and_stages.json")["runs"]
    costs = read(folder/"denominator_audit.json")
    sweep = read(folder/"sweeps_and_generalization.json")["runs"]
    assert (len(base),len(measured),len(sweep)) == (28,8,107), (len(base),len(measured),len(sweep))
    for row in base+sweep:
        n = row["generated_tokens"]
        assert n==len(row["token_ids"]) and row["num_rounds"]==len(row["accept_lengths"])
        assert abs(n/row["decode_s"]-row["decode_tps"])<1e-8
        assert abs(1000*row["mean_accept_len"]/row["ms_per_round"]-row["decode_tps"])<1e-8
        assert n-1 <= sum(row["accept_lengths"]) and sum(x["tokens"] for x in row["early_late"])==n-1
    for r in measured:
        ref = next(x for x in base if x["workload"]==r["workload"] and x["temperature"]==r["temperature"])
        assert r["token_ids"]==ref["token_ids"]
        assert [len(x["events"]) for x in r["rounds"]]==ref["accept_lengths"]
        assert r["aggregates"]["emitted_including_prefill"]["n"]==len(ref["token_ids"])
        assert sum(r["aggregates"]["active"]["histogram"].values())==ref["num_rounds"]
        if not r["temperature"]:
            assert costs["routing"][r["workload"]]["visit_count"]==ref["num_rounds"]*48
    for row in measured:
        selected = []
        for rnd in row["rounds"]:
            first_test = next((j for j in rnd["proposal_tests"] if not j["accepted"]), None)
            if first_test:
                selected.append(rnd["events"][first_test["depth"]-1])
        if row["temperature"]:
            row["aggregates"]["chosen_token_at_first_rejected_sibling"] = event_stats(selected)
    full_funnel = read(folder/"funnel_and_stages.json")
    full_funnel["runs"] = measured
    enriched = folder/".funnel-enriched.json"
    write(enriched,full_funnel)
    enriched.replace(folder/"funnel_and_stages.json")
    for t in baseline_data["decomposition"].values():
        for item in t["comparisons"].values():
            assert abs(item["gap_tps"]-item["acceptance_contribution_tps"]-item["latency_contribution_tps"])<1e-9
    groups = defaultdict(list)
    for r in sweep:
        key = (r["group"],r["workload"],r["temperature"],r["max_draft_tokens"],r["tree"],json.dumps(r["overrides"],sort_keys=True))
        groups[key].append(r)
    settings_table = []
    for (group,name,t,cap,tree,env),rows in groups.items():
        values = [r["decode_tps"] for r in rows]
        matched = []
        for r in rows:
            ref = next((x for x in base if x["temperature"]==t and x["workload"]==name and x["seed"]==r["seed"]), None)
            if ref:
                matched.append(identity(r["token_ids"],ref["token_ids"]))
        settings_table.append(dict(group=group,workload=name,temperature=t,cap=cap,tree=tree,overrides=json.loads(env),
            seeds=[r["seed"] for r in rows], tps_by_run=values,mean_tps=mean(values),min_tps=min(values),
            max_tps=max(values), above_100=sum(v>100 for v in values), baseline_token_comparisons=matched,
            pooled=pooled(rows)))
    verdict = {}
    for t in (0,1):
        members = {r["workload"]:r["aggregates"] for r in measured if r["temperature"]==t}
        rank = sorted((r for r in settings_table if r["workload"]=="chat_prose" and r["temperature"]==t),
                      key=lambda r:r["mean_tps"], reverse=True)
        actual = [r for r in base if r["workload"]=="chat_prose" and r["temperature"]==t]
        verdict[t] = dict(default_tps_by_run=[r["decode_tps"] for r in actual],
            best_measured=rank[0], settings_mean_above_100=[r for r in rank if r["mean_tps"]>100],
            settings_all_runs_above_100=[r for r in rank if r["min_tps"]>100],
            settings_any_run_above_100=[r for r in rank if r["max_tps"]>100],
            generalization=[r for r in settings_table if r["group"]=="generalization" and r["temperature"]==t],
            funnel_and_stages=members, default_workload_arithmetic_mean_tps=mean(
                g["arithmetic_mean_tps"] for g in baseline_data["decomposition"][str(t)]["pooled"].values()))
    ladder = costs["ladder"]
    component = {label:{k:v["median_ms"] for k,v in m.items()} for label,m in costs["component_timings"].items()}
    routing_summary = {name:{k:v for k,v in m.items() if k!="rounds"} for name,m in costs["routing"].items()}
    state.update(diff_sha256_after=engine_hash(), turbo=read(folder/"stack.json"), host_end=host(), utc_end=utc().isoformat(),
                 final_main_status=command("git","-C",ROOT,"status","--short"),
                 final_engine_status=command("git","-C",ENGINE,"status","--short"),
                 final_main_diff_sha256=digest(subprocess.check_output(["git","-C",ROOT,"diff","HEAD","--binary"])))
    assert state["source_manifest"]==snapshot(folder)
    assert state["final_main_diff_sha256"]==state["main_diff_sha256"]
    assert state["engine_status"]==state["final_engine_status"]
    assert state["main_status"]==state["final_main_status"]
    assert state["turbo"]==read(RUNS/"m3max_turbo3_final.json")["turbo"]
    state["verified_prior_files"]=len(state["source_manifest"])
    state["script_sha256"]=digest(Path(__file__).read_bytes())
    causes = {}
    for t, v in verdict.items():
        chat = v["funnel_and_stages"]["chat_prose"]
        rr = chat["replay_totals"]
        loss = rr["uncut_raw"]-rr["masked_raw"]
        causes[t] = dict(first_reject_counts={k:n for k,n in chat["funnel"].items() if k not in ("accepted","full_depth_bonus")},
            uncut_extra_raw_tokens_on_observed_rounds=loss,
            uncut_extra_emitted_tokens_on_observed_rounds=rr["uncut_emitted"]-rr["masked_emitted"],
            additional_accept_needed=baseline_data["decomposition"][str(t)]["needed_accept_at_chat_ms"]-
                baseline_data["decomposition"][str(t)]["pooled"]["chat_prose"]["accept"])
    summary = dict(decomposition=baseline_data["decomposition"], temperatures=verdict, causal_counts=causes,
        sweep_settings=settings_table, expert_routing=routing_summary, component_medians_ms=component,
        ladder_medians_ms={mode:{a:vals["median_ms"] for a,vals in data.items()} for mode,data in ladder.items()},
        fixed_width_vs_hard4_ms=ladder["masked"]["4"]["median_ms"]-ladder["hard"]["4"]["median_ms"],
        channel_counts={name:dict(Counter(
            "mixed" if r["text"]["text_characters"].get("visible",0) and r["text"]["text_characters"].get("reasoning",0)
            else ("reasoning_only" if r["text"]["text_characters"].get("reasoning",0) else "visible_only")
            for r in base if r["workload"]==name)) for name in build_throughput_prompts()},
        interpretation=[
          "Chat commits fewer tokens per round than each comparator. Its faster rounds partly offset the deficit. Counterfactual contributions average both substitution orders. The 100 threshold has no unique two-factor attribution.",
          "Entropy measures uncertainty. It is not a disjoint cause of token loss. Sibling rejection in sampled decoding can return a different token from any proposal. The unmasked replay couples RNG streams locally; summing gains does not predict an unmasked generation.",
          "D-Cut skips masked expert work. Attention, projection, controller, residual, and head shapes still use the original tree width. Hard width changes all shapes. The fixed-minus-hard contrast includes kernel shape and routing effects and is not a pure non-MoE constant.",
          "The synced-minus-production difference includes lost overlap, extra synchronizations, forced cache evaluation and timing overhead. It does not identify overlap alone.",
          "Rankings use a single greedy timing or a three-seed arithmetic mean. A seed or prompt crossing 100 is a measured occurrence. It does not guarantee that rate for other outputs."
        ], verification=dict(baseline_runs=len(base), instrumented_generations=len(measured), sweep_runs=len(sweep),
                             all_instrumented_token_ids_match=True, all_48_visit_counts_match=True))
    deltas = {name:vals["mean_distinct_per_active_row"]-routing_summary["chat_prose"]["mean_distinct_per_active_row"]
              for name,vals in routing_summary.items() if name!="chat_prose"}
    strata = {}
    for name, routing_data in costs["routing"].items():
        groups_by_width = defaultdict(list)
        for rnd in routing_data["rounds"]:
            k = rnd["active"]
            groups_by_width[k].extend(b/k for a,b in rnd["visits"])
        strata[name] = {k:dict(mean=mean(v), visits=len(v)) for k,v in groups_by_width.items()}
    adjusted = {}
    for name in strata:
        if name == "chat_prose":
            continue
        chat = strata["chat_prose"]
        common = set(chat) & set(strata[name])
        n = sum(chat[k]["visits"] for k in common)
        adjusted[name] = dict(common_active_widths=sorted(common), chat_visits=n,
            chat_minus_other=sum(chat[k]["visits"]*(chat[k]["mean"]-strata[name][k]["mean"]) for k in common)/n)
    summary["routing_per_active_row_by_active_width"] = strata
    summary["routing_width_matched_comparisons"] = adjusted
    summary["routing_other_minus_chat_distinct_per_active_row"] = deltas
    summary["chat_route_rank_high_to_low"] = sorted(routing_summary, key=lambda k:
        routing_summary[k]["mean_distinct_per_active_row"], reverse=True)
    summary["chat_timing_and_acceptance"] = {}
    for t,v in verdict.items():
        g = v["funnel_and_stages"]["chat_prose"]
        counts = causes[t]["first_reject_counts"]
        total = sum(counts.values())
        summary["chat_timing_and_acceptance"][t] = dict(
            dominant_first_reject_category=max(counts,key=counts.get),
            fraction_of_terminal_slots={k:n/total for k,n in counts.items()},
            observed_reject_slots=total, instrumented_entropy_nats=g["emitted_including_prefill"]["entropy_nats"],
            target_verify_fraction_of_synced_stages=g["stage_means_ms"]["target_verify_tree_ms"]/g["sum_synced_ms"],
            rounds_faster_than_all_comparators=all(
                baseline_data["decomposition"][str(t)]["pooled"]["chat_prose"]["ms"] < other["ms"]
                for k,other in baseline_data["decomposition"][str(t)]["pooled"].items() if k!="chat_prose"),
            highest_sweep_mean_tps=v["best_measured"]["mean_tps"], any_sweep_mean_above_100=bool(v["settings_mean_above_100"]))
    state["executable"] = sys.executable
    state["phase_sequence"] = ["baseline", "sweeps", "instrumented and local counterfactuals", "checks"]
    state["archive_reproduction"] = "The direct Nov 29 archive contains aggregate values and v2-v3 token divergence positions. It does not contain raw token IDs."
    write(folder/"runtime.json", state)
    write(folder/"summary.json", summary)
    for path in folder.glob(".audit-*.json"):
        path.unlink()
    (folder/"runtime-start.json").unlink()
    (folder/"stack.json").unlink()


if __name__ == "__main__":
    main()
