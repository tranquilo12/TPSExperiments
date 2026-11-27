"""Measure selector headroom on visible answer tokens after the high-reasoning section."""

import argparse
import fcntl
import gzip
import importlib
import json
import shutil
import statistics
import tempfile
import time
from contextlib import nullcontext
from itertools import accumulate, product
from pathlib import Path

from .experiment import environment, resolved_settings
from .selector_diagnostic import PROMPTS, ROOT, SEEDS, SERVER, Trace, health_ok, ideal_rounds

CASES = ("neighbour", "cold_glass")
BUDGET = 1280


def visible_span(ids, starts, text_marker, eos):
    if text_marker not in ids:
        return None
    begin = ids.index(text_marker) + 1
    stop = next((i for i in range(begin, len(ids)) if ids[i] in eos), len(ids))
    # Use only full real rounds bounded by callback timestamps within the visible answer.
    # An anchor is already present when a round starts. Its next output contributes to TPS.
    candidates = [i for i, s in enumerate(starts) if i >= 1 and begin - 1 <= s < stop]
    if len(candidates) < 2:
        return None
    return candidates[0], candidates[-1]


def main(args):
    from mlx_dspark.generate import dflash_generate, encode_messages, eos_token_ids
    from mlx_dspark.load import _resolve

    from .cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
    from .expert_tile import GPU_LOCK
    from .fixed_grid import sha
    from .selector_diagnostic import DRAFT_REVISION, TARGET_REVISION

    if args.output.exists() or args.traces.exists():
        raise FileExistsError("Use fresh output paths")
    if [Path(_resolve(p)).name for p in (MODEL_DEFAULT, DFLASH2_DEFAULT)] != [
        TARGET_REVISION,
        DRAFT_REVISION,
    ]:
        raise ValueError("Unexpected model revisions")
    meta = dict(
        status="running",
        cases=CASES,
        budget=BUDGET,
        seed=SEEDS[0],
        temps=[0, 1],
        source_sha256=sha(__file__),
        diagnostic_source_sha256=sha(Path(__file__).with_name("selector_diagnostic.py")),
        cells=[],
        health=[],
    )
    from ._paths import find_artifact

    manifest = json.loads(find_artifact("council_manifest.json").read_text())
    pinned = {k: v for k, v in manifest.items() if k.startswith("/")}
    cal = importlib.import_module("mlx_dspark.calibrate")
    original = cal.CACHE_DIR

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1) + "\n")
        tmp.replace(args.output)

    with open(GPU_LOCK, "a") as lock, tempfile.TemporaryDirectory() as sd:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if {k: sha(k) for k in pinned} != pinned:
            raise ValueError("Live files differ")
        tmp = Path(sd) / "cal"
        shutil.copytree(original, tmp)
        cal.CACHE_DIR = str(tmp)
        save()
        try:
            _, target, tok, draft, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
            marker = tok.convert_tokens_to_ids("<|content_text|>")
            eos = set(eos_token_ids(tok))
            with gzip.open(args.traces, "xt") as dump:
                for case, temp in product(CASES, (0, 1)):
                    ids = encode_messages(tok, PROMPTS[case], reasoning_effort="high")

                    def request(budget, capture=None):
                        stamps = []
                        with capture.capture() if capture else nullcontext():
                            res = dflash_generate(
                                target,
                                tok,
                                draft,
                                prompt_ids=ids,
                                max_new_tokens=budget,
                                temperature=float(temp),
                                seed=SEEDS[0],
                                on_round=lambda **kw: stamps.append(time.perf_counter()),
                                **resolved_settings("fixed7"),
                            )
                        return res, stamps

                    request(24)
                    timed = []
                    for repeat in range(2):
                        for attempt in range(2):
                            a = environment(SERVER)
                            res, stamps = request(BUDGET)
                            b = environment(SERVER)
                            ok = health_ok(a, b)
                            meta["health"].append(
                                dict(
                                    case=case,
                                    temp=temp,
                                    repeat=repeat,
                                    attempt=attempt,
                                    valid=ok,
                                    before=a,
                                    after=b,
                                )
                            )
                            save()
                            if ok:
                                break
                        if not ok:
                            raise RuntimeError("Two contaminated timing samples")
                        timed.append((res, stamps))
                    trace = Trace(target, draft)
                    res, _ = request(BUDGET, trace)
                    for other, stamps in timed:
                        if (
                            other.token_ids != res.token_ids
                            or other.accept_lengths != res.accept_lengths
                            or other.finish_reason != res.finish_reason
                            or len(stamps) != len(res.accept_lengths)
                        ):
                            raise ValueError("Timing and replay differ")
                    starts = [0, *accumulate(res.accept_lengths)]
                    bounds = visible_span(res.token_ids, starts, marker, eos)
                    stat = dict(
                        case=case,
                        temp=temp,
                        seed=SEEDS[0],
                        generated=len(res.token_ids),
                        finish=res.finish_reason,
                        text_marker_index=res.token_ids.index(marker)
                        if marker in res.token_ids
                        else None,
                    )
                    raw = dict(prompt_ids=ids, output_ids=res.token_ids, starts=starts, **stat)
                    if bounds:
                        left, right = bounds
                        start, end = starts[left], starts[right]
                        allrows = trace.score(res.token_ids, res.accept_lengths, temp)
                        slots = allrows[start:end]
                        opt, path = ideal_rounds([sum(x[0] for x in s) for s in slots])
                        elapsed = [stamps[right - 1] - stamps[left - 1] for _, stamps in timed]
                        ms = 1000 * statistics.mean(elapsed) / (right - left)
                        stat.update(
                            tokens=end - start,
                            rounds=right - left,
                            round_ms=ms,
                            actual_tps=(end - start) / statistics.mean(elapsed),
                            support_rounds=len(path),
                            optimistic_rounds=opt,
                            support_tps=1000 * (end - start) / ms / len(path),
                            optimistic_tps=1000 * (end - start) / ms / opt,
                            max_round_ms_at_100=10 * (end - start) / opt,
                        )
                        raw.update(bounds=bounds, slots=slots, elapsed=elapsed)
                    dump.write(json.dumps(raw, separators=(",", ":")) + "\n")
                    dump.flush()
                    meta["cells"].append(stat)
                    save()
                    print(stat, flush=True)
                    del trace
            meta["trace_sha256"] = sha(args.traces)
            if {k: sha(k) for k in pinned} != pinned:
                raise ValueError("Live files changed")
            meta["status"] = "complete"
        except BaseException as e:
            meta.update(status="failed", error=repr(e))
            raise
        finally:
            cal.CACHE_DIR = original
            save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path)
    main(parser.parse_args())
