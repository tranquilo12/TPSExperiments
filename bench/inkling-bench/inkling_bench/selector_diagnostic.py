"""Measure DFlash 2 selector headroom on recorded target paths, with the installed verifier."""

import argparse
import contextlib
import gzip
import importlib
import itertools
import json
import random
import shutil
import statistics
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from .experiment import DRAFT_REVISION, TARGET_REVISION, environment, generate
from .tasks import THROUGHPUT_PROMPTS

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 192
SEEDS = (87103, 87119, 87133, 87149)
SERVER = "http://127.0.0.1:18129"


def user(message):
    return {"role": "user", "content": message}


PROMPTS = {
    "roofline_control": [user(THROUGHPUT_PROMPTS["chat_prose"])],
    "neighbour": [
        user(
            "My neighbour often leaves their bicycle in our shared hallway. I like them, and I do "
            "not want our first conversation about it to sound like a complaint. How should I "
            "bring it up? Give me something I could actually say."
        )
    ],
    "repair_cafe": [
        user(
            "Six friends are setting up a free repair cafe on Saturday. We have a small room, "
            "two tables, and no idea how many people will turn up. How would you organise the "
            "first hour? Explain what you would do if everyone arrives at once."
        )
    ],
    "cold_glass": [
        user(
            "My niece asked why water appears on the outside of a cold drinking glass. How could "
            "I explain it using things we already have in the kitchen? She thinks the water "
            "comes through the glass."
        )
    ],
    "invite_revision": [
        user("Help me invite a friend to dinner after we lost touch for a year."),
        {"role": "assistant", "content": "How formal do you want it to sound?"},
        user(
            "Very casual. We used to cook together. Give me three texts that sound different, "
            "then explain which one you would send if you were unsure how they felt."
        ),
    ],
}


def ideal_rounds(max_prefix):
    """Shortest path permits earlier stops. The support oracle accepts the longest prefix."""
    last = len(max_prefix)
    least = [0] * (last + 1)
    for i in range(last - 1, -1, -1):
        end = min(last, i + 1 + max_prefix[i])
        least[i] = 1 + min(least[i + 1 : end + 1])
    path = []
    pos = 0
    while pos < last:
        path.append(pos)
        pos = min(last, pos + 1 + max_prefix[pos])
    return least[0], path


def fork_cache(live):
    """Copy the valid K/V window into separate scratch storage. Preserve absolute positions."""
    fork = []
    for old in live:
        new = type(old)(old.max_size)
        new.skip(old.offset - old.rows)
        if old.rows:
            new.put(
                old.keys[..., old._start : old._end, :],
                old.values[..., old._start : old._end, :],
                old.rows,
            )
        if (new.offset, new.rows) != (old.offset, old.rows):
            raise ValueError("Invalid draft cache fork")
        fork.append(new)
    return fork


class Trace:
    """Capture actual verifier rows. Re-anchor the frozen head inside each committed block."""

    def __init__(self, target, draft):
        self.target = target
        self.draft = draft
        self.lattice = draft._lattice
        self.candidates = []
        self.scores = []
        self.real_starts = []
        self.logits = []
        self.anchors = []
        self.clone_checks = 0

    @contextlib.contextmanager
    def capture(self):
        import mlx.core as mx

        def lattice(block, target_hidden, cache, cap, anchor_id):
            # Validate a fork at the second real anchor, when it has a nonempty history.
            verify_fork = len(self.real_starts) == 1
            if verify_fork:
                check = self.lattice(block, target_hidden, fork_cache(cache), cap, anchor_id)
            value = self.lattice(block, target_hidden, cache, cap, anchor_id)
            if verify_fork:
                if not all(
                    mx.array_equal(x, y).item() for x, y in zip(check[:2], value[:2], strict=True)
                ):
                    raise ValueError("Cache fork changed current candidate IDs or selector scores")
                self.clone_checks += 1
            self.cache = cache
            self.real_starts.append(len(self.candidates))
            self.candidates.append(value[0])
            self.scores.append(value[1])
            return value

        def wrapped_verify(original, tree):
            def verify(ids, cache, tap):
                frame = original(ids, cache, tap)
                self.input_ids = ids.tokens.reshape(-1) if tree else ids.reshape(-1)
                self.frame = frame
                return frame

            return verify

        def committed(path):
            ids = self.input_ids[mx.array(path)].tolist()
            logits, hidden = self.frame
            path_index = mx.array(path)
            self.logits.append(logits[0, path_index])
            self.anchors.extend(ids)
            features = hidden[:, path_index, :]
            last_ctx = self.draft._ctx_rows
            try:
                for offset, anchor in enumerate(ids[1:], 1):
                    block = mx.array([[anchor] + [self.draft.config.mask_token_id] * 7])
                    tmp = fork_cache(self.cache)
                    cand, scores, _ = self.lattice(block, features[:, :offset], tmp, 7, anchor)
                    mx.eval(cand, scores)
                    self.candidates.append(cand)
                    self.scores.append(scores)
            finally:
                object.__setattr__(self.draft, "_ctx_rows", last_ctx)

        do_rollback, do_commit = self.target.rollback, self.target.commit_tree

        def rollback(cache, n_rejected, accepted):
            committed(list(range(len(accepted) + 1)))
            return do_rollback(cache, n_rejected, accepted)

        def commit_tree(cache, path):
            committed(path)
            return do_commit(cache, path)

        with contextlib.ExitStack() as stack:
            for obj, name, f in (
                (self.draft, "_lattice", lattice),
                (self.target, "verify", wrapped_verify(self.target.verify, False)),
                (self.target, "verify_tree", wrapped_verify(self.target.verify_tree, True)),
                (self.target, "rollback", rollback),
                (self.target, "commit_tree", commit_tree),
            ):
                stack.enter_context(patch.object(obj, name, f))
            yield

    def score(self, ids, lengths, temp):
        """p is the target law. q is the actual selector row at the matching predecessor."""
        import mlx.core as mx
        import numpy as np

        n = len(ids) - 1
        if (
            self.anchors[:n] != ids[:-1]
            or len(self.anchors) != len(self.candidates)
            or self.real_starts != [0, *itertools.accumulate(lengths[:-1])]
            or self.clone_checks != 1
        ):
            raise ValueError("Verifier rows do not align with generated tokens or fork check")
        logits = mx.concatenate(self.logits, axis=0)[:n]
        if temp == 0 and mx.argmax(logits, axis=-1).tolist() != ids[1:]:
            raise ValueError("Greedy output differs from the selected verifier rows")
        reference = mx.array(ids[1:])
        # Match the exact T=1 target softmax used by the installed acceptance function.
        # For greedy paths this distribution is only an auxiliary measurement.
        rows = []
        for start in range(0, n, 16):
            end = min(start + 16, n)
            c = mx.stack(self.candidates[start:end])
            scores = mx.stack(self.scores[start:end])
            index = mx.minimum(mx.arange(start, end)[:, None] + mx.arange(7)[None, :], n - 1)
            # Bound temporary memory: softmax once per distinct verifier row in this batch.
            p = mx.softmax(logits[start : min(n, end + 6)] / 1.0, axis=-1)
            chosen = mx.take_along_axis(p[index - start], c, axis=-1).astype(mx.float32)
            matches = c == reference[index][..., None]
            found = mx.any(matches, axis=-1)
            rank = mx.argmax(matches, axis=-1)
            pred = mx.concatenate([mx.zeros((end - start, 1), mx.int32), rank[:, :-1]], axis=1)
            conditional = scores[mx.arange(end - start)[:, None], mx.arange(7)[None, :], pred]
            q = mx.softmax(conditional, axis=-1)
            q_rank = 1 + mx.sum(
                conditional > mx.take_along_axis(conditional, rank[..., None], axis=-1), axis=-1
            )
            arr = mx.stack(
                [
                    found.astype(mx.float32),
                    chosen.sum(axis=-1),
                    mx.minimum(chosen, q).sum(axis=-1),
                    q_rank.astype(mx.float32),
                ],
                axis=-1,
            )
            data = np.array(arr)
            if (
                not np.isfinite(data).all()
                or (data[:, :, 1:3] < 0).any()
                or (data[:, :, 1:3] > 1.005).any()
            ):
                raise ValueError("Invalid probability")
            for pos, slots in enumerate(data, start):
                entries = []
                for hit, mass, overlap, r in slots[: min(n - pos, 7)]:
                    entries.append([int(hit), float(mass), float(overlap), int(r) if hit else None])
                    if not hit:
                        break
                rows.append(entries)
        return rows


def health_ok(a, b):
    return (
        all(x["memory"]["pressure"] == "normal" for x in (a, b))
        and a["metrics"]["requests"] == b["metrics"]["requests"]
        and a["health"]["memory_guard"]["sheds"] == b["health"]["memory_guard"]["sheds"]
        and b["memory"]["swap_used_bytes"] <= a["memory"]["swap_used_bytes"]
    )


def summary(record):
    times = record["timings"]
    n = len(record["ids"])
    row_ms = statistics.mean(t["decode_s"] for t in times) * 1000 / len(record["commits"])
    rows = record["slots"]
    lengths = [sum(slot[0] for slot in row) for row in rows]
    best, longest = ideal_rounds(lengths)
    if not 0 < best <= len(longest) or best > len(record["commits"]):
        raise ValueError("Candidate support contradicts actual accepted path")
    for start, count in zip(record["starts"], record["commits"], strict=True):
        if min(count - 1, len(rows) - start) > lengths[start]:
            raise ValueError("Missing accepted draft from registered candidate sets")
    real = [rows[i][0] for i in record["starts"]]
    return dict(
        tokens=n,
        rounds=len(real),
        round_ms=row_ms,
        tps=1000 * n / (len(real) * row_ms),
        support_rounds=len(longest),
        optimistic_rounds=best,
        support_tps=1000 * n / (len(longest) * row_ms),
        optimistic_tps=1000 * n / (best * row_ms),
        required_tokens_per_round=0.1 * row_ms,
        first_mass=statistics.mean(s[1] for s in real),
        first_overlap=statistics.mean(s[2] for s in real),
        first_hit=statistics.mean(s[0] for s in real),
    )


def run(args):
    import fcntl

    import mlx.core as mx
    from mlx_dspark.load import _resolve

    from .cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
    from .expert_tile import GPU_LOCK
    from .fixed_grid import sha

    if args.output.exists() or args.traces.exists():
        raise FileExistsError("Use new output and trace filenames")
    cal = importlib.import_module("mlx_dspark.calibrate")
    original = cal.CACHE_DIR
    cases = [
        (name, temp, seed)
        for name in PROMPTS
        for temp in (0, 1)
        for seed in (SEEDS if temp else SEEDS[:1])
    ]
    rows = {c: [] for c in cases}
    source = Path(__file__).resolve()
    from ._paths import find_artifact

    manifest = json.loads(find_artifact("council_manifest.json").read_text())
    pinned = {k: v for k, v in manifest.items() if k.startswith("/")}
    report = dict(
        status="running",
        start=datetime.now(UTC).isoformat(),
        prompts=PROMPTS,
        seeds=SEEDS,
        policy=dict(
            budget=BUDGET,
            cap=7,
            tree=0,
            temperature=[0, 1],
            top_p=1,
            top_k=0,
            reasoning_effort="high",
            timing_repeats=2,
            decision="Check 100 decode TPS separately at each temperature for every held-out prompt. "
            "A support replay above 100 only permits a selector experiment.",
        ),
        device=mx.device_info()["device_name"],
        source_sha256=sha(source),
        versions={p: version(p) for p in ("mlx", "mlx-metal", "mlx-dspark", "mlx-vlm")},
        revisions={repo: Path(_resolve(repo)).name for repo in (MODEL_DEFAULT, DFLASH2_DEFAULT)},
        health=[],
        cells=[],
        live_hashes_before={k: sha(k) for k in pinned},
    )
    if (
        list(report["revisions"].values()) != [TARGET_REVISION, DRAFT_REVISION]
        or report["device"] != "Apple M3 Max"
        or pinned != report["live_hashes_before"]
        or report["versions"]
        != {"mlx": "0.32.5", "mlx-metal": "0.32.5", "mlx-dspark": "0.21.3", "mlx-vlm": "0.8.1"}
    ):
        raise RuntimeError("Reference runtime, files, or checkpoints changed")

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=1) + "\n")
        tmp.replace(args.output)

    def request(name, temp, seed, budget=BUDGET):
        return generate(
            target,
            tok,
            draft,
            dict(arm="fixed7", messages=PROMPTS[name], budget=budget, seed=seed, temp=temp),
        )

    with open(GPU_LOCK, "a") as lock, tempfile.TemporaryDirectory() as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX)
        isolated = Path(scratch) / "calibration"
        shutil.copytree(original, isolated)
        cal.CACHE_DIR = str(isolated)
        save()
        try:
            _, target, tok, draft, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
            if draft.config.selector_top_k != 16 or not target.tree_ready():
                raise ValueError("Wrong selector profile")

            def guarded(label, fn):
                for attempt in range(2):
                    before = environment(SERVER)
                    value = fn()
                    after = environment(SERVER)
                    good = health_ok(before, after)
                    report["health"].append(
                        dict(label=label, attempt=attempt, valid=good, before=before, after=after)
                    )
                    save()
                    if good:
                        return value
                raise RuntimeError(f"Timing conditions failed twice for {label}")

            for n, t in itertools.product(PROMPTS, (0, 1)):
                request(n, t, 2309, 24)
            for rep in range(2):
                order = cases.copy()
                random.Random(92617 + rep).shuffle(order)
                for case in order:
                    result, ids, _ = guarded(
                        f"timing/{rep}/{case}", lambda case=case: request(*case)
                    )
                    rows[case].append(
                        dict(
                            decode_s=result.decode_seconds,
                            prefill_s=result.prefill_seconds,
                            ids=result.token_ids,
                            commits=result.accept_lengths,
                            finish=result.finish_reason,
                        )
                    )
                    if (
                        rows[case][0]["ids"] != result.token_ids
                        or rows[case][0]["commits"] != result.accept_lengths
                    ):
                        raise ValueError("Timed replicates changed tokens or committed lengths")
                print("Completed clean timing pass", rep + 1, flush=True)
            with gzip.open(args.traces, "xt", encoding="utf-8") as tracefile:
                for name, temp, seed in cases:
                    timings = rows[name, temp, seed]
                    tr = Trace(target, draft)
                    with tr.capture():
                        res, ids, _ = request(name, temp, seed)
                    base = timings[0]
                    if (
                        res.token_ids != base["ids"]
                        or res.accept_lengths != base["commits"]
                        or res.finish_reason != base["finish"]
                    ):
                        raise ValueError("Trace disagrees with uninstrumented generation")
                    slots = tr.score(res.token_ids, res.accept_lengths, temp)
                    row = dict(
                        case=name,
                        temp=temp,
                        seed=seed,
                        prompt_ids=ids,
                        ids=res.token_ids,
                        commits=res.accept_lengths,
                        finish=res.finish_reason,
                        starts=tr.real_starts,
                        fork_checks=tr.clone_checks,
                        slots=slots,
                        timings=[{k: v for k, v in r.items() if k.endswith("_s")} for r in timings],
                    )
                    stats = summary(row)
                    tracefile.write(json.dumps(row, separators=(",", ":")) + "\n")
                    tracefile.flush()
                    report["cells"].append(dict(case=name, temp=temp, seed=seed, **stats))
                    save()
                    print(
                        name,
                        temp,
                        seed,
                        *(round(stats[k], 1) for k in ("tps", "support_tps", "optimistic_tps")),
                        flush=True,
                    )
                    del tr
            report["trace_sha256"] = sha(args.traces)
            report["status"] = "complete"
        except BaseException as e:
            report.update(status="failed", error=repr(e))
            raise
        finally:
            cal.CACHE_DIR = original
            report["end"] = datetime.now(UTC).isoformat()
            report["live_hashes_after"] = {k: sha(k) for k in pinned}
            if report["live_hashes_after"] != pinned:
                report.update(status="failed", error="Live files changed during diagnostic")
            save()
    if report["status"] != "complete":
        raise RuntimeError(report["error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path)
    run(parser.parse_args())
