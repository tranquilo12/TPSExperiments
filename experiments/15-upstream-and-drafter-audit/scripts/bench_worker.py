"""One benchmark pass in one process: load one worktree's engine + one target, run a schedule.

Usage: venv python -B bench_worker.py <run> <out.json> <tree> <target_key> <schedule>

The parent (bench_run.py) sets PYTHONPATH=<tree>/src and the locked MLX_DSPARK_* settings.
Prompt ids come verbatim from the Exp 14 archive (runs/20261207T105929Z-exp14/stock-*.json).
The Exp 11 4-prompt anchor suite is the Exp 14 `anchor` suite (format_prompt, effort none).
"""

# ruff: noqa: E402
import gc
import hashlib
from importlib import import_module
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN, OUT, TREE, KEY, SCHEDULE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
assert all(os.environ[k] == v for k, v in C.ENGINE_ENV.items() if k not in os.environ.get("EXP15F_ENV_OVERRIDE", ""))

import mlx.core as mx
from mlx_dspark import inkling_turbo
from mlx_dspark.generate import dflash_generate
from mlx_dspark.load import load_dflash, load_target

ENGINE_FILE = C.assert_engine(TREE)
LEGACY = ("short_code", "long_code", "math_reasoning", "chat_prose")
T1_SEEDS = (42, 137, 999)


def stack():
    cal = import_module("mlx_dspark.calibrate")
    cal.CACHE_DIR = str(RUN / "calibration")
    assert Path(cal.CACHE_DIR, "calibration.json").is_file()
    repo, rev = C.TARGETS[KEY]
    target, tok = load_target(C.snapshot(repo, rev), require_tap=True, kv_bits=0, target_bits=0)
    draft, _ = load_dflash(C.snapshot(*C.DRAFTER), quantize=False)
    draft.bind(target.model)
    assert inkling_turbo.install_turbo_drafter(draft) and draft.fc.bits == 8
    target.inkling_turbo["drafter_turbo"] = True
    assert target.tree_ready() and target.inkling_turbo["mega_moe_v3"]
    assert target.inkling_turbo["precision"] == "qvgo8"
    cal.apply_small_m(target, draft, target_repo=repo, drafter_repo=C.DRAFTER[0])
    cal.apply_sdpa_split(target, target_repo=repo)
    cal.apply_multirow_attn(target, draft)
    return target, tok, draft


def frspec_state(draft):
    st = draft.__dict__.get("_turbo_frspec")
    if st is None:
        return None
    sids = st["sids_mx"].tolist()
    return dict(
        v_short=int(st["v_short"]),
        sids_sha256=hashlib.sha256(",".join(map(str, sids)).encode()).hexdigest(),
        source=st.get("source", "stock"),
    )


def prompts():
    archive = C.read(C.E14_RUN1 / f"stock-{KEY}.json")
    return {(p["suite"], p["workload"]): p["ids"] for p in archive["prompts"]}


def schedule(cases):
    held = list(cases)                                   # 12 Exp 14 held-out prompts, archive order
    anchor = [("anchor", w) for w in LEGACY]
    if SCHEDULE == "g1-base":
        rows = [(s, w, None) for s, w in held]
        rows += [(s, w, seed) for s, w in anchor for seed in T1_SEEDS]
    elif SCHEDULE == "g1-uncensored":
        rows = [(s, w, None) for s, w in held] + [(s, w, 137) for s, w in held]
    elif SCHEDULE == "f3-base":
        rows = [(s, w, seed) for s, w in anchor for seed in T1_SEEDS]
        rows += [(s, w, None) for s, w in held] + [(s, w, 137) for s, w in held if s != "anchor"]
    elif SCHEDULE == "f3-uncensored":
        rows = [(s, w, None) for s, w in held] + [(s, w, 137) for s, w in held]
    else:
        raise SystemExit(f"unknown schedule {SCHEDULE}")
    return rows


def main():
    t_load = time.time()
    target, tok, draft = stack()
    load_s = time.time() - t_load
    cases = prompts()

    def gen(ids, seed, budget):
        return dflash_generate(
            target, tok, draft, prompt_ids=ids, seed=seed, temperature=float(seed is not None),
            tree=0, max_new_tokens=budget, max_draft_tokens=7, top_p=1.0, top_k=0,
            lookup_drafts=False,
        )

    keys = list(cases)
    for i, seed in [(3, None), (3, 137), (4, None), (8, 137)]:   # Exp 14 warmup
        gen(cases[keys[i]], seed, 24)
    mx.synchronize()
    mx.clear_cache()
    gc.collect()
    rows = []
    report = dict(
        schedule=SCHEDULE, target=C.TARGETS[KEY], key=KEY, tree=C.tree_state(TREE), engine_file=ENGINE_FILE,
        pid=os.getpid(), load_s=load_s, settings={k: os.environ.get(k) for k in sorted(os.environ)
                                                   if k.startswith("MLX_DSPARK_")},
        turbo=target.inkling_turbo, drafter_turbo=bool(draft.__dict__.get("_inkling_turbo")
                                                     or draft.__dict__.get(inkling_turbo._TURBO_TAG)),
        frspec=frspec_state(draft), device=mx.device_info(),
        memory=dict(active_gb=mx.get_active_memory() / 1e9, peak_gb=mx.get_peak_memory() / 1e9),
        start=C.utc(), rows=rows,
    )
    for suite, name, seed in schedule(cases):
        ids = cases[(suite, name)]
        load1 = os.getloadavg()[0]
        mx.synchronize()
        begin = time.time()
        r = gen(ids, seed, 256)
        end = time.time()
        assert r.num_rounds and 0 < r.num_tokens <= 256
        st = draft.__dict__.get("_turbo_frspec")
        rows.append(dict(
            suite=suite, workload=name, seed=seed, temperature=float(seed is not None), load1=load1,
            wall_start=begin, wall_end=end, tokens=r.num_tokens, rounds=r.num_rounds,
            ids=list(r.token_ids), commits=list(r.accept_lengths), prefill_s=r.prefill_seconds,
            decode_s=r.decode_seconds, tok_s=r.decode_tokens_per_sec, accept_rd=r.mean_accept_len,
            ms_rd=1000 * r.decode_seconds / r.num_rounds, finish=r.finish_reason,
            frspec_prompt_active=None if st is None else bool(st["prompt_active"]),
            frspec_extra=None if st is None or st["extra_ids"] is None else int(st["extra_ids"].shape[0]),
        ))
        print(KEY, SCHEDULE, suite, name, seed, f"{r.decode_tokens_per_sec:.2f} tok/s", flush=True)
    report.update(end=C.utc(), memory_end=dict(peak_gb=mx.get_peak_memory() / 1e9), complete=True)
    C.save(OUT, report)


if __name__ == "__main__":
    main()
