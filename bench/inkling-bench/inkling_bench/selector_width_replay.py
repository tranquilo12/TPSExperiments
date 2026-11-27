"""Score K=16 and K=32 on identical hidden states and original committed target tokens."""

import argparse
import copy
import gzip
import json
import time
from pathlib import Path
from unittest.mock import patch

from .fixed_grid import sha
from .selector_diagnostic import Trace, fork_cache, ideal_rounds
from .selector_width import (
    BASE,
    WIDTHS,
    generate_row,
    local_stack,
    read_reference,
    stamp,
    write_json,
)


def score_table(draft, hidden, logits, anchor, width):
    import mlx.core as mx
    from mlx_dspark.dflash_model import topk_ids

    ids = topk_ids(logits, width)
    unary = draft._transform_unary(mx.take_along_axis(logits, ids, axis=-1))
    scores = draft.candidate_selector.lattice(ids, unary, hidden, anchor)
    if draft._softcap_after:
        v = draft.config.final_logit_softcapping
        scores = mx.tanh(scores / v) * v
    return ids, scores


def check_equal(left, right):
    import mlx.core as mx

    if not all(mx.array_equal(a, b).item() for a, b in zip(left, right, strict=True)):
        raise ValueError("Mismatch against installed selector")


class PairedTrace(Trace):
    def __init__(self, target, draft):
        super().__init__(target, draft)
        self.wide = {}
        self.examples = []
        original = self.lattice
        import mlx.core as mx
        import mlx_dspark.dflash_model as dm

        native_top = dm.topk_ids

        def both(block, ctx, cache, cap, anchor):
            # The narrow and wider scorer consume the same actual head logits.
            held = []

            def store(logits, k):
                held.append(logits)
                return native_top(logits, k)

            validate = len(self.wide) in (0, 47)
            if validate:
                with patch.object(draft.candidate_selector, "top_k", 32):
                    direct = original(block, ctx, fork_cache(cache), cap, anchor)
            with patch.object(dm, "topk_ids", store):
                ids, scores, hidden = original(block, ctx, cache, cap, anchor)
            if len(held) != 1 or ids.shape != (7, 16):
                raise RuntimeError("Invalid narrow lattice")
            wide = score_table(draft, hidden, held[0], anchor, 32)
            if wide[0].shape != (7, 32) or wide[1].shape != (7, 32, 32):
                raise RuntimeError("Invalid wide lattice")
            mx.eval(ids, scores, *wide)
            # Keep an owning reference to prevent Python from recycling the identity key.
            self.wide[id(ids)] = (ids, *wide)
            if validate:
                check_equal(direct[:2], wide)
                check_equal((ids, scores), score_table(draft, hidden, held[0], anchor, 16))
                self.examples.append((hidden, held[0], anchor))
            return ids, scores, hidden

        self.lattice = both

    def wider(self):
        other = copy.copy(self)
        values = [self.wide[id(c)] for c in self.candidates]
        other.candidates = [v[1] for v in values]
        other.scores = [v[2] for v in values]
        return other


def micro(draft, states, temp, conv_k):
    import mlx.core as mx
    from mlx_dspark.dflash_model import walk_sampled
    from mlx_dspark.tree import device_tree

    u = mx.array([0.13, 0.23, 0.35, 0.47, 0.51, 0.69, 0.87])
    mx.eval(u)
    out = []
    for i, (hidden, logits, anchor) in enumerate(states):
        mx.eval(hidden, logits)
        for rep in range(-2, 6):
            for k in WIDTHS if (rep + i) % 2 == 0 else WIDTHS[::-1]:
                mx.synchronize()
                t = time.perf_counter_ns()
                ids, scores = score_table(draft, hidden, logits, anchor, k)
                if temp == 0:
                    tree = device_tree(ids, scores, 7, anchor, conv_k)
                    mx.eval(
                        tree.tokens, tree.parent, tree.depth, tree.anc, tree.bits, tree.conv_idx
                    )
                else:
                    mx.eval(*walk_sampled(scores, ids, u, 1.0))
                mx.synchronize()
                elapsed = (time.perf_counter_ns() - t) / 1e6
                if rep >= 0:
                    out.append(dict(state=i, repeat=rep, k=k, ms=elapsed))
    return out


def describe(slots):
    prefix = [sum(field[0] for field in row) for row in slots]
    shortest, longest = ideal_rounds(prefix)
    return dict(optimistic_rounds=shortest, support_rounds=len(longest))


def run(output, traces, timing):
    import mlx.core as mx

    if output.exists() or traces.exists():
        raise FileExistsError("Use new output paths")
    ref = read_reference()
    meta = dict(status="running", start=stamp(), cells=[], micro=[])
    try:
        with local_stack(meta) as (target, tok, draft), gzip.open(traces, "xt") as stream:
            time_data = json.loads(timing.read_text())
            if time_data["status"] != "complete":
                raise ValueError("Timing run incomplete")
            meta.update(
                replay_sha256=sha(__file__),
                timing_sha256=sha(timing),
                reference_sha256=sha(BASE / "selector_chat_traces.jsonl.gz"),
            )
            for (name, temp, seed), old in ref.items():
                trace = PairedTrace(target, draft)
                with trace.capture():
                    result = generate_row(
                        target, tok, draft, old["prompt_ids"], 16, temp, seed, 192
                    )
                if result["ids"] != old["ids"] or result["commits"] != old["commits"]:
                    raise ValueError("Actual reference path differed")
                wide = trace.wider()
                widths = [
                    trace.score(old["ids"], old["commits"], temp),
                    wide.score(old["ids"], old["commits"], temp),
                ]
                if widths[0] != old["slots"]:
                    raise ValueError("Archived K16 coverage differed")
                c16 = mx.stack(trace.candidates[: len(old["slots"])])
                c32 = mx.stack(wide.candidates[: len(old["slots"])])
                lost = int((~mx.any(c16[..., None] == c32[..., None, :], axis=-1)).sum().item())
                if len(trace.examples) != 2:
                    raise ValueError("Expected two parity check states")
                measurements = micro(draft, trace.examples, temp, target._tree_conv_k())
                meta["micro"].append(dict(case=name, temp=temp, seed=seed, rows=measurements))
                row = dict(
                    case=name,
                    temp=temp,
                    seed=seed,
                    starts=old["starts"],
                    tokens=len(old["ids"]),
                    k16=describe(widths[0]),
                    k32=describe(widths[1]),
                    nonnested_ids=lost,
                )
                meta["cells"].append(row)
                stream.write(
                    json.dumps({**row, "slots32": widths[1]}, separators=(",", ":")) + "\n"
                )
                stream.flush()
                write_json(output, meta)
                print("Matched", name, temp, seed, flush=True)
                del trace, wide
        meta.update(status="complete", traces_sha256=sha(traces))
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        meta["end"] = stamp()
        write_json(output, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("timing", type=Path)
    args = parser.parse_args()
    run(args.output, args.traces, args.timing)
