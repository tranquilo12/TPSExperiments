"""Paired, process-local test of the fixed-grid native contract against mlx-dspark."""

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import itertools
import json
import os
import platform
import random
import shutil
import statistics
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import inkling_metal as im
import mlx.core as mx
from mlx_dspark import inkling_kernels as K
from mlx_dspark.generate import encode_messages
from mlx_dspark.load import _resolve
from mlx_dspark.prefix_cache import _eval_tree, _restore, _snapshot
from mlx_dspark.tree import synthetic_tree

from .cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
from .experiment import environment, generate
from .expert_tile import CASES, GPU_LOCK, PREFIX_NEW, digest, finite, same_bits
from .tasks import THROUGHPUT_PROMPTS

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("installed", "reference_grid", "compact_fixed")
WIDTHS = (1, 6, 8)
PAIRS = 12
DECODE_SEEDS = (64007, 64013, 64019)
SERVER = "http://127.0.0.1:18129"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frames(a, b):
    if not all(same_bits(x, y) and finite(x) and finite(y) for x, y in zip(a, b, strict=True)):
        raise ValueError("Different or non-finite verifier output")


def snapshot(model, ids, taps):
    cache = model.make_cache()
    for i in range(0, len(ids), 512):
        outputs = model.prefill(mx.array([ids[i : i + 512]]), cache, taps, want_logits=True)
        mx.eval(*outputs)
    return _snapshot(cache, None)


def restore(model, snap):
    cache, _ = _restore(model.make_cache, None, snap)
    _eval_tree([entry.state for entry in cache])
    mx.synchronize()
    return cache


class LayerArms:
    def __init__(self, model):
        self.context = im.open_context(mx.Device(mx.gpu))
        self.stream = mx.default_stream(mx.gpu)
        self.plans = {}
        self.original = K.fused_moe
        self.layers = [layer.mlp for layer in model.model.language_model.model.layers]
        self.indices = {id(layer): i for i, layer in enumerate(self.layers)}
        for index, layer in enumerate(self.layers):
            spec, weights = im.from_moe(layer, index, im.TARGET_REVISION)
            for rows in range(1, 9):
                for arm, schedule in (
                    ("reference_grid", im.Schedule.reference_grid()),
                    ("compact_fixed", im.Schedule.compact_fixed(min(32, 8 * rows))),
                ):
                    self.plans[arm, index, rows] = self.context.prepare(
                        spec, weights, rows=rows, schedule=schedule
                    )

    @contextlib.contextmanager
    def use(self, arm):
        calls = Counter()

        def dispatch(layer, x):
            b, m, h = x.shape
            if b != 1 or not 1 <= m <= 8:
                return self.original(layer, x)
            calls[m] += 1
            if arm == "installed":
                return self.original(layer, x)
            plan = self.plans[arm, self.indices[id(layer)], m]
            logits = (K._gate_f32(layer) @ x.astype(mx.float32).reshape(m, h, 1)).reshape(m, 128)
            return plan.forward(x.reshape(m, h), logits, stream=self.stream).reshape(b, m, h)

        if K.fused_moe is not self.original:
            raise RuntimeError("Another kernel replacement is active")
        K.fused_moe = dispatch
        try:
            yield calls
        finally:
            K.fused_moe = self.original

    def compare_layers(self):
        """Ties, repeated routes and worst-case U>P. Both packing formats and all widths."""
        results = []
        mx.random.seed(419)
        for index in (0, 20):
            layer = self.layers[index]
            sw = layer.switch_mlp
            for m in range(1, 9):
                x = mx.random.normal((m, 2304)).astype(mx.bfloat16)
                for pattern in ("ties", "distinct"):
                    # Make each row select the same eight or a disjoint block of eight.
                    logits = mx.zeros((m, 128), mx.float32)
                    if pattern == "distinct":
                        logits = mx.where(
                            mx.arange(128)[None, :] // 8 == mx.arange(m)[:, None], 8.0, -8.0
                        )
                    e, src, order, w = K.fused_route(
                        logits, layer.e_score_correction_bias, 8, layer.route_scale
                    )
                    identity = mx.arange(8 * m)
                    up = K.run_qmv(x, sw.up_proj, e, src, identity)
                    gate = K.run_qmv(x, sw.gate_proj, e, src, identity)
                    down = K.run_qmv(sw.activation(up, gate), sw.down_proj, e, identity, order)
                    expected = [e, src, order, w, up, gate, down, K.combine_routes(down, w, 8)]
                    for arm in ARMS[1:]:
                        trace = self.plans[arm, index, m]._graph(x, logits, self.stream, True)
                        mx.eval(trace, expected)
                        if arm == "compact_fixed":
                            ids = e.tolist()
                            entries = [
                                (key, len(list(group))) for key, group in itertools.groupby(ids)
                            ]
                            start = 0
                            descs = []
                            for key, n in entries:
                                descs.append([key, start, n])
                                start += n
                            count = int(trace[5].item())
                            if count != len(descs) or trace[4][:count].tolist() != descs:
                                raise ValueError("Bad compact descriptors")
                            trace = trace[:4] + trace[6:]
                        check_frames(expected, trace)
                        results.append(
                            dict(
                                layer=index,
                                width=m,
                                pattern=pattern,
                                arm=arm,
                                active_experts=len(set(e.tolist())),
                            )
                        )
        return results


def check_state(model, arms, taps, snap, pending, mode):
    out = []
    for arm in ARMS:
        cache = restore(model, snap)
        with arms.use(arm) as calls:
            if mode == "branch":
                tree = synthetic_tree(7, 4, leaves=3, anchor=pending[0])
                parent = tree.parent
                path = [len(parent) - 1]
                while parent[path[-1]] >= 0:
                    path.append(parent[path[-1]])
                path.reverse()
                assert path != list(range(len(path)))
                first = model.verify_tree(tree, cache, taps)
                mx.eval(*first)
                model.commit_tree(cache, path)
            else:
                first = model.verify(mx.array([pending]), cache, taps)
                mx.eval(*first)
                keep = int(mode)
                model.rollback(cache, len(pending) - keep, pending[:keep])
            saved = _snapshot(cache, None)

            def next_frame(c):
                v = model.verify(mx.array([[pending[-1]]]), c, taps)
                mx.eval(*v)
                model.reset_spec()
                return v

            direct = next_frame(cache)
            restored = next_frame(restore(model, saved))
            check_frames(direct, restored)
            if sum(calls.values()) < 48:
                raise ValueError("Fixed-grid path was not exercised")
            out.append((*first, *direct))
    for other in out[1:]:
        check_frames(out[0], other)
    return dict(mode=mode, next_logits_sha256=digest(out[0][2]), equal=True)


def health_key(reading):
    return (reading["metrics"]["requests"], reading["health"]["memory_guard"]["sheds"])


def valid_health(before, after):
    return (
        health_key(before) == health_key(after)
        and all(r["memory"]["pressure"] == "normal" for r in (before, after))
        and after["memory"]["swap_used_bytes"] <= before["memory"]["swap_used_bytes"]
    )


def experiment(record, save):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if any(k.startswith("MLX_") for k in os.environ):
        raise RuntimeError("Unpinned MLX environment")
    for repo, rev in (
        (MODEL_DEFAULT, im.TARGET_REVISION),
        (DFLASH2_DEFAULT, "4f9088ea66c21f2b99ed657d1941c306b03e84d2"),
    ):
        record.setdefault("model_revisions", {})[repo] = Path(_resolve(repo)).name
        if record["model_revisions"][repo] != rev:
            raise RuntimeError(f"Unexpected revision for {repo}")
    if mx.device_info()["device_name"] != "Apple M3 Max":
        raise RuntimeError("Unmatched device")
    record["runtime"] = {p: version(p) for p in ("mlx", "mlx-metal", "mlx-dspark", "mlx-vlm")}
    record["runtime"].update(
        device=mx.device_info()["device_name"],
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
    )
    gen = importlib.import_module("mlx_dspark.generate")
    _, model, tok, drafter, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
    if not model.inkling_fused["moe"]:
        raise RuntimeError("Fused expert path disabled")
    taps = list(drafter.config.target_layer_ids)
    from ._paths import find_artifact

    oracle = json.loads(find_artifact("council_stock_192.json").read_text())
    prompts = {
        c: encode_messages(
            tok, [dict(role="user", content=THROUGHPUT_PROMPTS[c])], reasoning_effort="high"
        )
        for c in CASES
    }
    continuations = {c: oracle["rows"][c]["tokens"] for c in CASES}
    arms = LayerArms(model)
    record["capabilities"] = vars(arms.context.capabilities())
    record["kernel_build"] = arms.plans["compact_fixed", 0, 8].info.kernel_build
    record["layer_packing_bits"] = {
        i: arms.plans["compact_fixed", i, 8].info.layer.bits for i in range(len(arms.layers))
    }
    record["verify_inputs"] = {
        c: {
            "prefix_ids": prompts[c] + continuations[c][:PREFIX_NEW],
            "next_ids": continuations[c][PREFIX_NEW : PREFIX_NEW + 8],
        }
        for c in CASES
    }
    record["layer_checks"] = arms.compare_layers()
    print("layer checks", len(record["layer_checks"]), flush=True)
    save()
    with (
        gen.small_m_matmul(gen.SMALL_M_IDS),
        gen._sdpa_split_scope(gen.SDPA_SPLIT_CFG),
        gen._multirow_scope(gen.MULTIROW_CFG),
    ):
        snaps = {
            c: snapshot(model, prompts[c] + continuations[c][:PREFIX_NEW], taps) for c in CASES
        }
        record["state_checks"] = []
        p = continuations[CASES[0]][PREFIX_NEW : PREFIX_NEW + 8]
        for keep in (1, 4, 7, 8, "branch"):
            record["state_checks"].append(check_state(model, arms, taps, snaps[CASES[0]], p, keep))
        base = prompts[CASES[0]] + continuations[CASES[0]]
        for length in (2047, 2048, 2049):
            snap = snapshot(model, (base * ((length // len(base)) + 1))[:length], taps)
            record["state_checks"].append(
                dict(prefix=length, **check_state(model, arms, taps, snap, p, 4))
            )
        print("committed-state checks", len(record["state_checks"]), flush=True)
        save()
        cells = list(itertools.product(CASES, WIDTHS))

        def verify(c, width, arm):
            cache = restore(model, snaps[c])
            pending = mx.array([continuations[c][PREFIX_NEW : PREFIX_NEW + width]])
            mx.eval(pending)
            mx.synchronize()
            with arms.use(arm) as calls:
                start = time.perf_counter_ns()
                frame = model.verify(pending, cache, taps)
                mx.eval(*frame)
                mx.synchronize()
                ms = (time.perf_counter_ns() - start) * 1e-6
                model.reset_spec()
            if calls != {width: 48}:
                raise RuntimeError(f"unexpected layer calls: {calls}")
            return ms, frame

        refs = {}
        for c, w in cells:
            for _ in range(2):
                for a in ARMS:
                    _, f = verify(c, w, a)
                    if a == "installed":
                        refs[c, w] = f
                    else:
                        check_frames(refs[c, w], f)
        samples = record["verification"] = []
        orders = list(itertools.permutations(ARMS))
        for r in range(PAIRS):
            order = cells.copy()
            random.Random(45931 + r).shuffle(order)
            for attempt in (0, 1):
                before = environment(SERVER)
                batch = []
                for c, w in order:
                    times = {}
                    arm_order = orders[(r + cells.index((c, w))) % len(orders)]
                    for a in arm_order:
                        ms, f = verify(c, w, a)
                        check_frames(refs[c, w], f)
                        times[a] = ms
                    batch.append(
                        dict(
                            repeat=r,
                            attempt=attempt,
                            case=c,
                            width=w,
                            ms=times,
                            order=arm_order,
                            logits_sha256=digest(f[0]),
                            features_sha256=digest(f[1]),
                        )
                    )
                after = environment(SERVER)
                ok = valid_health(before, after)
                record["health"].append(
                    dict(
                        stage="verification",
                        repeat=r,
                        attempt=attempt,
                        before=before,
                        after=after,
                        valid=ok,
                    )
                )
                samples.extend(dict(v, valid=ok) for v in batch)
                save()
                if ok:
                    break
            if not ok:
                raise RuntimeError("Two contaminated verification blocks")
            print(f"verified timing block {r + 1}/{PAIRS}", flush=True)
        med = record["median_ms"] = {}
        for c, w in cells:
            hit = [v["ms"] for v in samples if v["case"] == c and v["width"] == w and v["valid"]]
            med[f"{c}/w{w}"] = {a: statistics.median(x[a] for x in hit) for a in ARMS}
        record["verify_speed_gate"] = all(
            med[f"{c}/w8"]["compact_fixed"] <= 0.97 * med[f"{c}/w8"]["installed"] for c in CASES
        )
        record["narrow_guard"] = all(
            med[f"{c}/w{w}"]["compact_fixed"] <= 1.02 * med[f"{c}/w{w}"]["installed"]
            for c in CASES
            for w in (1, 6)
        )
        save()
        # The council protocol defines the separate release tests.
        dec = record["decode"] = []
        for c in CASES:
            for temp in (0, 1):
                for a in ("installed", "compact_fixed"):
                    with arms.use(a):
                        generate(
                            model,
                            tok,
                            drafter,
                            dict(arm="fixed7", workload=c, temp=temp, seed=9781, budget=24),
                        )
                for r, seed in enumerate(DECODE_SEEDS):
                    for attempt in (0, 1):
                        before = environment(SERVER)
                        pair = {}
                        arm_order = (
                            ("installed", "compact_fixed")
                            if (r + CASES.index(c) + temp) % 2 == 0
                            else ("compact_fixed", "installed")
                        )
                        for a in arm_order:
                            with arms.use(a) as count:
                                result, _, _ = generate(
                                    model,
                                    tok,
                                    drafter,
                                    dict(
                                        arm="fixed7", workload=c, temp=temp, seed=seed, budget=192
                                    ),
                                )
                            pair[a] = dict(
                                ids=result.token_ids,
                                finish=result.finish_reason,
                                rounds=result.accept_lengths,
                                decode_seconds=result.decode_seconds,
                                prefill_seconds=result.prefill_seconds,
                                tps=result.num_tokens / result.decode_seconds,
                                calls=dict(count),
                            )
                            if not count:
                                raise ValueError("No kernel dispatch in decode check")
                        for key in ("ids", "finish", "rounds"):
                            if pair["installed"][key] != pair["compact_fixed"][key]:
                                raise ValueError(
                                    f"Decode parity failed: {c}, {temp}, {seed}, {key}"
                                )
                        after = environment(SERVER)
                        ok = valid_health(before, after)
                        dec.append(
                            dict(
                                case=c,
                                temp=temp,
                                seed=seed,
                                attempt=attempt,
                                order=arm_order,
                                valid=ok,
                                before=before,
                                after=after,
                                arms=pair,
                            )
                        )
                        save()
                        if ok:
                            break
                    if not ok:
                        raise RuntimeError("Two contaminated decode pairs")
                print("decoded", c, temp, flush=True)
    arms.context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; choose a new evidence file")
    record = dict(
        start=datetime.now(UTC).isoformat(),
        protocol=dict(
            cases=CASES,
            widths=WIDTHS,
            pairs=PAIRS,
            decode_seeds=DECODE_SEEDS,
            slots="min(32, 8*width)",
            min_gain=0.03,
            max_narrow_regression=0.02,
            decode_budget=192,
        ),
        health=[],
        status="running",
    )

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        tmp.replace(args.out)

    cal = importlib.import_module("mlx_dspark.calibrate")
    original = cal.CACHE_DIR
    from ._paths import find_artifact

    manifest = json.loads(find_artifact("council_manifest.json").read_text())
    pinned = {k: v for k, v in manifest.items() if k.startswith("/")}

    def observe():
        return {k: sha(k) for k in pinned}

    with (
        open(GPU_LOCK, "a") as lock,
        tempfile.TemporaryDirectory(prefix="inkling-fixed-grid-") as scratch,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        record["before_files"] = observe()
        if record["before_files"] != pinned:
            raise RuntimeError("Production files differ from run manifest")
        private = Path(scratch) / "calibration"
        shutil.copytree(original, private)
        cal.CACHE_DIR = str(private)
        import _inkling_metal_mlx

        sources = [
            *sorted((ROOT / "native/fixed_grid").glob("*")),
            Path(im.__file__),
            Path(__file__),
        ]
        record["source_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in sources if p.is_file()}
        record["extension_sha256"] = sha(_inkling_metal_mlx.__file__)
        try:
            save()
            experiment(record, save)
            record["after_files"] = observe()
            if record["after_files"] != record["before_files"]:
                raise RuntimeError("Production hashes changed")
            record.update(status="complete", end=datetime.now(UTC).isoformat())
        except BaseException as exc:
            record.update(status="failed", error=repr(exc))
            raise
        finally:
            cal.CACHE_DIR = original
            save()
    print(record["median_ms"])


if __name__ == "__main__":
    main()
