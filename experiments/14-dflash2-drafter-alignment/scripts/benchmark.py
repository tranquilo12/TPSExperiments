"""Measure stock and aligned DFlash 2 with the frozen prompt sets."""

# ruff: noqa: E402 -- Set engine flags before importing MLX.
from contextlib import ExitStack, contextmanager
import gc
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from host import ROOT, ENGINE, save

sys.path[:0] = [
    str(ROOT / "experiments/12-nvfp4-and-chat-probes/scripts"),
    str(ROOT / "bench/inkling-bench"),
]
import bench_nvfp4_paired as e12

# Environment flags must precede MLX and engine imports.
for key in list(os.environ):
    if key.startswith("MLX_DSPARK_"):
        del os.environ[key]
os.environ.update(e12.arm_env(False))
import mlx.core as mx
from mlx_dspark import inkling_turbo
from mlx_dspark.generate import dflash_generate
from mlx_dspark.load import load_target, load_dflash
from mlx_dspark import tree_sampling
from bench_m3max_turbo2 import build_throughput_prompts, format_prompt
from inkling_bench.selector_diagnostic import PROMPTS
from huggingface_hub import snapshot_download

TARGETS = {
    "base": ("thinkingmachines/Inkling-2-Mini", e12.TARGET),
    "uncensored": ("OpenUncensored/Inkling-2-Mini-Uncensored", "4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487"),
}
DRAFT = "incoai/Inkling-2-Mini-DFlash2"
SUITES = {
    "anchor": e12.LEGACY,
    "direct": e12.CHAT,
    "external": ("neighbour", "repair_cafe", "cold_glass", "invite_revision"),
}


def snapshot(repo, rev):
    return snapshot_download(repo, revision=rev, local_files_only=True)


def stack(run, key, label):
    cal = import_module("mlx_dspark.calibrate")
    cal.CACHE_DIR = str(run / "calibration")
    assert Path(inkling_turbo.__file__).resolve().is_relative_to(ENGINE)
    repo, rev = TARGETS[key]
    target, tok = load_target(snapshot(repo, rev), require_tap=True, kv_bits=0, target_bits=0)
    path = run / "aligned_dflash2" if label.startswith("B") else snapshot(DRAFT, e12.DRAFTER)
    draft, _ = load_dflash(str(path), quantize=False)
    draft.bind(target.model)
    assert inkling_turbo.install_turbo_drafter(draft) and draft.fc.bits == 8
    assert target.tree_ready() and target.inkling_turbo["mega_moe_v3"]
    assert target.inkling_turbo["precision"] == "qvgo8"
    cal.apply_small_m(target, draft, target_repo=repo, drafter_repo=DRAFT)
    cal.apply_sdpa_split(target, target_repo=repo)
    cal.apply_multirow_attn(target, draft)
    return target, tok, draft


def inputs(tok):
    single = build_throughput_prompts() | json.loads(e12.PROMPT_SOURCE.read_text())["extra_prompts"]
    suffix = [tok.convert_tokens_to_ids(k) for k in ("<|message_model|>", "<|content_text|>")]
    for suite, names in SUITES.items():
        for name in names:
            if suite == "external":
                msgs = PROMPTS[name]
                prompt = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="high"
                )
                ids = list(tok.encode(prompt))
            else:
                msgs = [dict(role="user", content=single[name])]
                ids = format_prompt(tok, single[name])
            if suite != "anchor":
                ids += suffix
                assert tok.decode(ids, skip_special_tokens=False).endswith(
                    "<|end_message|><|message_model|><|content_text|>"
                )
            yield suite, name, msgs, ids


@contextmanager
def funnel(draft, events):
    # Instrument a separate replay. Observe the terminal token at the actual causal parent.
    select = draft.select_lattice
    walk = tree_sampling.walk_masked
    sample = tree_sampling.verify_sampled_tree_sparse_gpu
    cand = None

    def select_hook(*args, **kwargs):
        nonlocal cand
        result = select(*args, **kwargs)
        cand = result[0]
        return result

    def terminal(result, tokens, parents, mask, p=None):
        path, bonus = result
        slot = len(path) - 1
        if slot == cand.shape[0]:
            events.append(dict(category="full_depth_bonus", depth=slot))
            return
        cs = set(cand[slot].tolist())
        children = [i for i in range(1, len(parents)) if parents[i] == path[-1]]
        placed = {tokens[i] for i in children}
        active = {tokens[i] for i in children if mask is None or mask[i]}
        assert len(cs) == 16 and placed <= cs
        category = (
            "outside_top16"
            if bonus not in cs
            else "in_top16_unplaced"
            if bonus not in placed
            else "placed_masked"
            if bonus not in active
            else "placed_active_residual"
        )
        row = dict(category=category, depth=slot + 1, bonus=int(bonus))
        if p is not None:
            # Measure the verifier distribution before rejection sampling at the terminal parent.
            weights = dict(zip(cs, p[path[-1], mx.array(list(cs))].tolist()))
            row.update(
                unplaced_mass=sum(weights[t] for t in cs - placed), outside_mass=1.0 - sum(weights.values())
            )
        events.append(row)

    def walk_hook(tree, targets, mask):
        res = walk(tree, targets, mask)
        terminal(res, tree.tokens, tree.parent, mask)
        return res

    def sample_hook(p, at, tokens, parents, qs, indices, pc, rng, row_mask=None):
        res = sample(p, at, tokens, parents, qs, indices, pc, rng, row_mask=row_mask)
        terminal(res, tokens, parents, row_mask, p)
        return res

    with ExitStack() as hooks:
        # Patch the class method only with an instance-specific override.
        prior = vars(draft).get("select_lattice")
        object.__setattr__(draft, "select_lattice", select_hook)
        if prior is None:
            hooks.callback(object.__delattr__, draft, "select_lattice")
        else:
            hooks.callback(object.__setattr__, draft, "select_lattice", prior)
        hooks.enter_context(patch.object(tree_sampling, "walk_masked", walk_hook))
        hooks.enter_context(patch.object(tree_sampling, "verify_sampled_tree_sparse_gpu", sample_hook))
        yield


def benchmark(run, target_key, label):
    target, tok, draft = stack(run, target_key, label)
    cases = list(inputs(tok))

    def gen(ids, seed, budget):
        return dflash_generate(
            target,
            tok,
            draft,
            prompt_ids=ids,
            seed=seed,
            temperature=float(seed is not None),
            tree=0,
            max_new_tokens=budget,
            max_draft_tokens=7,
            top_p=1.0,
            top_k=0,
            lookup_drafts=False,
        )

    for i, seed in [(3, None), (3, 137), (4, None), (8, 137)]:
        gen(cases[i][3], seed, 24)
    mx.synchronize()
    mx.clear_cache()
    gc.collect()
    rows = []
    report = dict(
        target=TARGETS[target_key],
        label=label,
        settings=e12.arm_env(False),
        turbo=target.inkling_turbo,
        device=mx.device_info(),
        prompts=[dict(suite=s, workload=n, messages=m, ids=ids) for s, n, m, ids in cases],
        rows=rows,
    )
    path = run / f"{label}-{target_key}.json"
    if path.exists():
        assert label != "stock"
        previous=json.loads(path.read_text())
        assert all(previous[k]==report[k] for k in ("label","settings","prompts"))
        rows.extend(previous["rows"])
        if previous.get("complete"):
            assert len(rows)==60
            return
    index=0
    for rep, seed in enumerate([None, 137, 999, 2025, None]):
        for suite, name, msgs, ids in cases:
            if index < len(rows):
                row=rows[index]
                assert (row["suite"],row["workload"],row["seed"],row["pass_index"])==(suite,name,seed,rep)
                index+=1
                continue
            index+=1
            mx.synchronize()
            begin = time.time()
            result = gen(ids, seed, 256)
            end = time.time()
            assert result.num_rounds and 0 < result.num_tokens <= 256
            if suite != "anchor":
                assert tok.convert_tokens_to_ids("<|content_thinking|>") not in result.token_ids
            row = dict(
                suite=suite,
                workload=name,
                seed=seed,
                temperature=int(seed is not None),
                pass_index=rep,
                wall_start=begin,
                wall_end=end,
                tokens=result.num_tokens,
                rounds=result.num_rounds,
                ids=result.token_ids,
                commits=result.accept_lengths,
                prefill_s=result.prefill_seconds,
                decode_s=result.decode_seconds,
                tok_s=result.decode_tokens_per_sec,
                accept_rd=result.mean_accept_len,
                ms_rd=1000 * result.decode_seconds / result.num_rounds,
                finish=result.finish_reason,
            )
            rows.append(row)
            save(path, report)
        print(target_key, label, "timed pass", rep + 1, flush=True)
    if label != "stock":
        assert len(rows) == 60
        report["complete"] = True
        save(path, report)
        return
    for row in rows:
        match = next(x for x in cases if x[:2] == (row["suite"], row["workload"]))
        if row["pass_index"] == 4:
            first = next(
                r for r in rows if r["pass_index"] == 0 and (r["suite"], r["workload"]) == match[:2]
            )
            assert (row["ids"], row["commits"]) == (first["ids"], first["commits"])
            row["funnel_ref_pass"] = 0
            continue
        events = []
        with funnel(draft, events):
            result = gen(match[3], row["seed"], 256)
        assert (row["ids"], row["commits"]) == (result.token_ids, result.accept_lengths)
        assert len(events) == row["rounds"]
        row["terminal_events"] = events
        save(path, report)
    report["complete"] = True
    save(path, report)
    print(target_key, "verified trace replays", flush=True)


if __name__ == "__main__":
    key, _, label = sys.argv[2].partition("/")
    benchmark(Path(sys.argv[1]), key, label or "stock")
