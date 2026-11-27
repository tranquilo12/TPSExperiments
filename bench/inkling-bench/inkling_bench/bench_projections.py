"""Benchmark process-local gate and up projection variants on fixed Inkling inputs."""

import argparse
import importlib
import json
import random
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mlx.core as mx

from . import fixed_grid as fg
from . import fused_projection as fp
from .selector_width import (
    BASE,
    SERVER,
    environment,
    generate_row,
    health_ok,
    local_stack,
    sha,
    stamp,
    write_json,
)


def timed(call):
    mx.synchronize()
    start = time.perf_counter_ns()
    value = call()
    mx.eval(value)
    mx.synchronize()
    return (time.perf_counter_ns() - start) * 1e-6, value


def order_for(repeat, cell, names=fp.ARMS):
    order = list(names)
    shift = (repeat + cell) % len(order)
    order = order[shift:] + order[:shift]
    return order[::-1] if (repeat // len(order)) % 2 else order


def profile(arms, call):
    # Capture inputs to the real routed projections during a separate untimed forward.
    original = fp.K.run_qmv
    up_layers = {id(layer.switch_mlp.up_proj): layer for layer in arms.layers}
    calls = []

    def capture(x, linear, eids, src, dst):
        if id(linear) in up_layers:
            calls.append((up_layers[id(linear)], x, eids, src, dst))
        return original(x, linear, eids, src, dst)

    with patch.object(fp.K, "run_qmv", capture):
        call()
    assert len(calls) == 48

    def replay(arm):
        outputs = []
        for layer, x, e, src, dst in calls:
            sw = layer.switch_mlp
            if arm == "installed":
                a = sw.activation(
                    original(x, sw.up_proj, e, src, dst), original(x, sw.gate_proj, e, src, dst)
                )
            else:
                a = fp.activated(arms.plans[id(layer)], x, e, src, arm)
            outputs.append(a)
        return outputs

    expected = replay("installed")
    mx.eval(expected)
    for arm in fp.ARMS:
        fg.check_frames(expected, replay(arm))
    samples = []
    for i in range(12):
        samples.append({a: timed(lambda arm=a: replay(arm))[0] for a in order_for(i, 0)})
    return {"calls": len(calls), "activated_bits_equal": True, "ms": samples}


def run(path, repeats, seed, inner):
    schedules = (*fp.ARMS, "control_twin")
    if path.exists():
        raise FileExistsError(path)
    refpath = BASE / "fixed_grid_m3max_confirm.json"
    inputs = json.loads(refpath.read_text())["verify_inputs"]
    held = json.loads((BASE / "selector_width_timing.json").read_text())
    cold = next(
        p for p in held["pairs"] if p["case"] == "cold_glass" and p["temp"] == 1 and p["valid"]
    )
    ids = next(r["ids"] for r in cold["rows"] if r["width"] == 16)
    inputs["cold_glass"] = {
        "prefix_ids": held["prompt_ids"]["cold_glass"] + ids[:48],
        "next_ids": ids[48:56],
    }
    cells = [(c, w) for c in inputs for w in (1, 6, 8)]
    record = dict(
        start=stamp(),
        status="running",
        inputs=inputs,
        arm_names=fp.ARMS,
        pairs=repeats,
        inner=inner,
        verification_arms=schedules,
        seed=seed,
        verification=[],
        decode=[],
        health=[],
        rule="At least 3% less median verification time at width 8 on all three inputs, "
        "at most 2% more time at widths 1 and 6, and exact parity.",
        sources={str(p): sha(p) for p in (Path(__file__), Path(fp.__file__), fp.SHADER, refpath)},
    )

    def save():
        write_json(path, record)

    save()
    try:
        with local_stack(record) as (model, tok, draft), ExitStack() as stack:
            gen = importlib.import_module("mlx_dspark.generate")
            for ctx in [
                gen.small_m_matmul(gen.SMALL_M_IDS),
                gen._sdpa_split_scope(gen.SDPA_SPLIT_CFG),
                gen._multirow_scope(gen.MULTIROW_CFG),
            ]:
                stack.enter_context(ctx)
            taps = list(draft.config.target_layer_ids)
            arms = fp.Arms(model)
            snaps = {c: fg.snapshot(model, inp["prefix_ids"], taps) for c, inp in inputs.items()}

            def verify(c, w, a):
                cache = fg.restore(model, snaps[c])
                ids = mx.array([inputs[c]["next_ids"][:w]])
                mx.eval(ids)
                with arms.use(a) as counts:
                    ms, frame = timed(lambda: model.verify(ids, cache, taps))
                model.reset_spec()
                if counts != {w: 48}:
                    raise ValueError(f"Unexpected kernel path: {counts}")
                return ms, frame

            before = environment(SERVER)
            record["projection_profile"] = profile(
                arms, lambda: verify("chat_prose", 8, "installed")
            )
            after = environment(SERVER)
            record["health"].append(
                dict(stage="profile", before=before, after=after, valid=health_ok(before, after))
            )
            save()
            print("Captured and compared 48 real layers", flush=True)
            refs = {}
            for c, w in cells:
                for a in fp.ARMS:
                    _, f = verify(c, w, a)
                    if a == "installed":
                        refs[c, w] = f
                    else:
                        fg.check_frames(refs[c, w], f)
            for r in range(repeats):
                shuffled = cells.copy()
                random.Random(seed + r).shuffle(shuffled)
                for attempt in range(3):
                    before = environment(SERVER)
                    entries = []
                    for c, w in shuffled:
                        order = order_for(r + seed % len(schedules), cells.index((c, w)), schedules)
                        raw = {}
                        for a in order:
                            actual = "installed" if a == "control_twin" else a
                            raw[a] = []
                            for _ in range(inner):
                                ms, f = verify(c, w, actual)
                                fg.check_frames(refs[c, w], f)
                                raw[a].append(ms)
                        times = {a: median(ms) for a, ms in raw.items()}
                        entries.append(dict(case=c, width=w, ms=times, samples=raw, order=order))
                    after = environment(SERVER)
                    ok = health_ok(before, after)
                    record["health"].append(
                        dict(
                            stage="verify",
                            rep=r,
                            attempt=attempt,
                            valid=ok,
                            before=before,
                            after=after,
                        )
                    )
                    if ok:
                        record["verification"].extend(entries)
                        break
                if not ok:
                    raise RuntimeError("Invalid timing blocks")
                save()
                print("Verification block", r + 1, flush=True)
            med = {}
            for c, w in cells:
                hit = [v["ms"] for v in record["verification"] if (v["case"], v["width"]) == (c, w)]
                med[f"{c}/w{w}"] = {a: median(v[a] for v in hit) for a in schedules}
            record["median_ms"] = med
            record["passes_speed"] = {
                a: all(
                    row[a] <= row["installed"] * (0.97 if key.endswith("/w8") else 1.02)
                    for key, row in med.items()
                )
                for a in fp.ARMS[1:]
            }
            save()
            with patch.object(fg, "ARMS", fp.ARMS):
                c = "chat_prose"
                pending = inputs[c]["next_ids"]
                record["state_checks"] = [
                    fg.check_state(model, arms, taps, snaps[c], pending, mode)
                    for mode in (1, 4, 7, 8, "branch")
                ]
                base = inputs[c]["prefix_ids"]
                for length in (2047, 2048, 2049):
                    snap = fg.snapshot(model, (base * ((length // len(base)) + 1))[:length], taps)
                    record["state_checks"].append(
                        dict(prefix=length, **fg.check_state(model, arms, taps, snap, pending, 4))
                    )
            save()
            for c in ("roofline_control", "cold_glass"):
                for temp in (0, 1):
                    for attempt in range(3):
                        before = environment(SERVER)
                        out = {}
                        for a in order_for(temp, c == "cold_glass"):
                            with arms.use(a) as count:
                                out[a] = generate_row(
                                    model, tok, draft, held["prompt_ids"][c], 16, temp, seed, 192
                                )
                                if count[8] == 0:
                                    raise ValueError("Width 8 not exercised")
                        ref = out["installed"]
                        if any(
                            row[key] != ref[key]
                            for row in out.values()
                            for key in ("ids", "commits", "finish")
                        ):
                            raise ValueError(f"Decode diverged on {c} at {temp}")
                        after = environment(SERVER)
                        ok = health_ok(before, after)
                        record["health"].append(
                            dict(
                                stage="decode",
                                case=c,
                                temp=temp,
                                attempt=attempt,
                                valid=ok,
                                before=before,
                                after=after,
                            )
                        )
                        if ok:
                            break
                    if not ok:
                        raise RuntimeError("Invalid decode conditions")
                    record["decode"].append(dict(case=c, temp=temp, arms=out))
                    save()
                    print("Decode matched", c, temp, flush=True)
        record["status"] = "complete"
    except BaseException as err:
        record["status"] = "failed"
        record["error"] = repr(err)
        raise
    finally:
        record["end"] = stamp()
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", type=int, default=12)
    p.add_argument("--seed", type=int, default=94613)
    p.add_argument("--inner", type=int, default=3)
    args = p.parse_args()
    run(args.out, args.pairs, args.seed, args.inner)
