"""Counterbalanced local inference with the released DFlash 2 selector at K=16 and K=32."""

import argparse
import contextlib
import fcntl
import gzip
import importlib
import itertools
import json
import random
import shutil
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from ._paths import find_artifact
from .cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
from .experiment import DRAFT_REVISION, TARGET_REVISION, environment, resolved_settings
from .expert_tile import GPU_LOCK
from .fixed_grid import sha
from .selector_diagnostic import BUDGET, PROMPTS, ROOT, SEEDS, SERVER, health_ok
from .selector_visible import BUDGET as LONG_BUDGET
from .selector_visible import CASES as VISIBLE_CASES
from .selector_visible import visible_span

WIDTHS = (16, 32)


def stamp():
    return datetime.now(UTC).isoformat()


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=1) + "\n")
    temp.replace(path)


def read_reference():
    info = json.loads(find_artifact("selector_chat.json").read_text())
    path = find_artifact("selector_chat_traces.jsonl.gz")
    if info["status"] != "complete" or sha(path) != info["trace_sha256"]:
        raise ValueError("Invalid reference trace")
    with gzip.open(path, "rt") as f:
        return {(r["case"], r["temp"], r["seed"]): r for line in f if (r := json.loads(line))}


@contextlib.contextmanager
def local_stack(record):
    import mlx.core as mx
    import mlx_dspark.dflash_model as dm
    from mlx_dspark.load import _resolve

    gen = importlib.import_module("mlx_dspark.generate")
    cal = importlib.import_module("mlx_dspark.calibrate")
    manifest = json.loads(find_artifact("council_manifest.json").read_text())
    pinned = {k: v for k, v in manifest.items() if k.startswith("/")}
    record.update(
        device=mx.device_info()["device_name"],
        versions={p: version(p) for p in ("mlx", "mlx-metal", "mlx-dspark", "mlx-vlm")},
        revisions=[Path(_resolve(p)).name for p in (MODEL_DEFAULT, DFLASH2_DEFAULT)],
        source_sha256=sha(__file__),
        runtime_sources={m.__name__: sha(m.__file__) for m in (dm, gen)},
    )
    if (
        record["device"] != "Apple M3 Max"
        or record["revisions"] != [TARGET_REVISION, DRAFT_REVISION]
        or list(record["versions"].values()) != ["0.32.5", "0.32.5", "0.21.3", "0.8.1"]
    ):
        raise RuntimeError("Runtime differs from reference")
    with open(GPU_LOCK, "a") as lock, tempfile.TemporaryDirectory() as sd:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record["before_files"] = {k: sha(k) for k in pinned}
        if record["before_files"] != pinned:
            raise RuntimeError("Live configuration changed")
        private = Path(sd) / "calibration"
        shutil.copytree(cal.CACHE_DIR, private)
        try:
            with patch.object(cal, "CACHE_DIR", str(private)):
                _, target, tok, draft, _, _ = _load_stack(
                    MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0
                )
                if draft.candidate_selector.top_k != 16 or not target.tree_ready():
                    raise RuntimeError("Wrong original selector")
                yield target, tok, draft
        finally:
            record["after_files"] = {k: sha(k) for k in pinned}
            if record["after_files"] != pinned:
                raise RuntimeError("Live files changed")


def generate_row(target, tok, draft, prompt_ids, width, temp, seed, budget):
    from mlx_dspark.generate import dflash_generate, eos_token_ids

    timestamps = []
    with patch.object(draft.candidate_selector, "top_k", width):
        result = dflash_generate(
            target,
            tok,
            draft,
            prompt_ids=prompt_ids,
            temperature=float(temp),
            seed=seed,
            max_new_tokens=budget,
            on_round=lambda **kw: timestamps.append(time.perf_counter()),
            **resolved_settings("fixed7"),
        )
    commits = result.accept_lengths
    if len(commits) != len(timestamps) or not commits:
        raise RuntimeError("Invalid round count")
    visible = None
    starts = [0, *itertools.accumulate(commits)]
    bounds = visible_span(
        result.token_ids,
        starts,
        tok.convert_tokens_to_ids("<|content_text|>"),
        set(eos_token_ids(tok)),
    )
    if bounds:
        lo, hi = bounds
        visible = dict(
            tokens=starts[hi] - starts[lo],
            seconds=timestamps[hi - 1] - timestamps[lo - 1],
            rounds=hi - lo,
            start=starts[lo],
            end=starts[hi],
        )
    return dict(
        width=width,
        ids=result.token_ids,
        commits=commits,
        finish=result.finish_reason,
        decode_s=result.decode_seconds,
        prefill_s=result.prefill_seconds,
        visible=visible,
    )


def measure(output):
    ref = read_reference()
    if output.exists():
        raise FileExistsError(output)
    record = dict(
        start=stamp(),
        status="running",
        policy={
            "widths": WIDTHS,
            "temperatures": [0, 1],
            "cap": 7,
            "tree": 0,
            "top_p": 1,
            "target_top_k": 0,
            "short_budget": BUDGET,
            "visible_budget": LONG_BUDGET,
            "seeds": SEEDS,
            "repeats": 2,
            "metric": "Median across seeds of tokens / mean decode seconds over two AB/BA repeats. "
            "Report each held-out prompt and temperature separately. "
            "Visible TPS uses full answer rounds.",
            "criterion": "Every held-out prompt must exceed 100 decode TPS at both temperatures.",
        },
        pairs=[],
        health=[],
    )
    short = [(name, temp, seed, BUDGET) for name, temp, seed in ref]
    long = [(n, t, SEEDS[0], LONG_BUDGET) for n, t in itertools.product(VISIBLE_CASES, (0, 1))]
    expected = {}
    try:
        with local_stack(record) as (target, tok, draft):
            import mlx_dspark.dflash_model as dm
            from mlx_dspark.generate import encode_messages

            prompt_ids = {
                n: encode_messages(tok, msgs, reasoning_effort="high")
                for n, msgs in PROMPTS.items()
            }
            record["prompt_ids"] = prompt_ids
            for key, old in ref.items():
                if prompt_ids[key[0]] != old["prompt_ids"]:
                    raise ValueError("Prompt changed")
            for w, t in itertools.product(WIDTHS, (0, 1)):
                shapes = []
                native = dm.topk_ids

                def checked(logits, k, original=native, observed=shapes):
                    val = original(logits, k)
                    observed.append(val.shape)
                    return val

                with patch.object(dm, "topk_ids", checked):
                    generate_row(target, tok, draft, prompt_ids["roofline_control"], w, t, 101, 24)
                if not shapes or any(s != (7, w) for s in shapes):
                    raise RuntimeError("Wrong candidate matrix in running decoder")
            for idx, group in enumerate((short, long)):
                for rep in range(2):
                    jobs = group.copy()
                    random.Random(20353 + rep + idx * 2).shuffle(jobs)
                    for name, temp, seed, budget in jobs:
                        job = (name, temp, seed, budget)
                        order = WIDTHS if (group.index(job) + rep) % 2 == 0 else WIDTHS[::-1]
                        for attempt in range(2):
                            before = environment(SERVER)
                            rows = [
                                generate_row(
                                    target, tok, draft, prompt_ids[name], w, temp, seed, budget
                                )
                                for w in order
                            ]
                            after = environment(SERVER)
                            valid = health_ok(before, after)
                            record["health"].append(
                                dict(
                                    job=job,
                                    rep=rep,
                                    attempt=attempt,
                                    valid=valid,
                                    before=before,
                                    after=after,
                                )
                            )
                            record["pairs"].append(
                                dict(
                                    case=name,
                                    temp=temp,
                                    seed=seed,
                                    budget=budget,
                                    rep=rep,
                                    attempt=attempt,
                                    valid=valid,
                                    rows=rows,
                                )
                            )
                            write_json(output, record)
                            if valid:
                                break
                        if not valid:
                            raise RuntimeError(f"Contaminated repeats: {job}")
                        for r in rows:
                            key = (*job, r["width"])
                            path = (r["ids"], r["commits"], r["finish"])
                            if key in expected and expected[key] != path:
                                raise ValueError("Seeded replicate changed")
                            expected[key] = path
                            if budget == BUDGET and r["width"] == 16:
                                old = ref[name, temp, seed]
                                if r["ids"] != old["ids"] or r["commits"] != old["commits"]:
                                    raise ValueError("Narrow arm differs from archived control")
                            if (
                                budget == LONG_BUDGET
                                and r["ids"][:BUDGET]
                                != expected[name, temp, seed, BUDGET, r["width"]][0]
                            ):
                                raise ValueError("Long path differs from its short run")
                    print("Finished paired pass", idx, rep, flush=True)
        record["status"] = "complete"
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        record["end"] = stamp()
        write_json(output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    measure(parser.parse_args().output)
