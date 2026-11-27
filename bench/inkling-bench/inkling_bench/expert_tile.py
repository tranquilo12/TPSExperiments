"""Isolated experiment: 5- to 8-route weight tiles in the mlx-dspark 0.21.3 expert kernel.

The installed ``inkling_kernels._SOURCE_RUN`` computes a run of equal experts in tiles of at
most 4 routes. A run of 5 to 8 routes thus reads the expert weights twice. The candidate adds
tiles of exactly 5, 6, 7 and 8 routes. ``run_tile`` and the Metal header do not change. The
candidate is a separate Metal kernel. It replaces ``_run_kernel`` only inside
:func:`scoped_run_kernel`. This module does not write to the installed package.

Run from the ``inkling-bench`` folder. The run holds the shared GPU lock from start to end::

    PYTHONPATH=. ~/.local/share/inkling-mlx/venv/bin/python -m inkling_bench.expert_tile \\
        --out baselines/council_expert_tile.json

MLX is imported inside functions. The unit tests thus import this module without GPU work.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import difflib
import fcntl
import hashlib
import importlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import traceback
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

PACKAGE_VERSION = "0.21.3"
KERNELS_FILE_SHA256 = "ee977c2bb9fd2bf4aa94295b51dfefa2a16ff8a3cc95d9f66b7a1d923842128b"
SOURCE_RUN_SHA256 = "271f2a54df677e1c3a572d5cec17fe5282640fb17b8b3da4cf9dbbd5791d43cc"
HEADER_SHA256 = "7e03ef4fa7c42e4918b150286ef8c10bd0b20fbc91c2c6069a323e18a834a74d"
TARGET_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
DEVICE = "Apple M3 Max"
CANDIDATE_NAME = "council_expert_tile_run_qmv_v8"
GPU_LOCK = str(Path(tempfile.gettempdir()) / "inkling-bench-gpu.lock")

CASES = ("chat_prose", "short_code")
TIMED_WIDTHS = (1, 6, 8)
PARITY_WIDTHS = (1, 5, 6, 7, 8, 12, 16)
RUN_LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 24)
ARMS = ("baseline", "candidate")
PREFIX_NEW = 48
PAIRS = 12
WARMUP = 3
SEED = 8102
MIN_PAIRS = 6
MIN_REDUCTION = 0.03
CALLS_PER_VERIFY = 144

DECISION_RULE = {
    "gate": ("median_time_reduction = (median_baseline_ms - median_candidate_ms) / "
             "median_baseline_ms >= 0.03 at width 8 on BOTH chat_prose and short_code, with at "
             "least 6 pairs each and no parity, dispatch or installation failure. Else reject."),
    "width1_guard": ("Exact bit parity at width 1 is part of the parity gate. Width-1 time is "
                     "reported and flagged if the candidate median is more than 2% slower. The "
                     "time flag does not change the verdict."),
    "sampling": "Pair count is fixed before the run. No early stop and no discarded sample.",
}


# ---- pure protocol (no MLX) -------------------------------------------------------------------
def _tile_call(size: int) -> str:
    return (f"      run_tile<T, BITS, GS, FAST, HAS_GS, OUT_N, {size}>(x, w, s, out, rs, rd, "
            f"inv_scale_enc, K, expert, out_row, lane);\n      begin += {size};\n")


def candidate_source(base: str) -> str:
    """``base`` with exact-size tiles for 5..8 routes. Fails if an anchor is not unique."""
    def swap(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            raise ValueError(f"Expected exactly one source anchor: {old!r}")
        return text.replace(old, new)

    old = "    if (nv >= 4) {\n" + _tile_call(4) + "    } else if (nv == 3) {\n"
    new = ("    if (nv >= 8) {\n" + _tile_call(8)
           + "".join(f"    }} else if (nv == {v}) {{\n" + _tile_call(v) for v in (7, 6, 5, 4))
           + "    } else if (nv == 3) {\n")
    out = swap(base, "thread int rs[4];", "thread int rs[8];")
    out = swap(out, "thread int rd[4];", "thread int rd[8];")
    out = swap(out, "for (int v = 0; v < 4; v++) {", "for (int v = 0; v < 8; v++) {")
    return swap(out, old, new)


@contextlib.contextmanager
def scoped_run_kernel(module, kernel_object):
    """Send ``module.run_qmv`` launches to ``kernel_object``, count them, and always restore."""
    original = module._run_kernel
    calls = [0]

    def counted(*args, **kwargs):
        calls[0] += 1
        return kernel_object(*args, **kwargs)

    module._run_kernel = lambda: counted
    try:
        yield calls
    finally:
        module._run_kernel = original


def run_lengths(eids: list[int]) -> list[int]:
    """Lengths of the runs of adjacent equal experts, in order."""
    lengths: list[int] = []
    for i, expert in enumerate(eids):
        if i and eids[i - 1] == expert:
            lengths[-1] += 1
        else:
            lengths.append(1)
    return lengths


def route_plan(lengths, experts: int, seed: int) -> list[int]:
    """Sorted expert ids with one run per length. Two or more runs include both end experts."""
    rng = random.Random(seed)
    order = list(lengths)
    rng.shuffle(order)
    if len(order) > experts:
        raise ValueError("A plan needs one distinct expert per run")
    if len(order) == 1:
        chosen = [rng.randrange(experts)]
    else:
        chosen = [0, *sorted(rng.sample(range(1, experts - 1), len(order) - 2)), experts - 1]
    return [expert for expert, length in zip(chosen, order, strict=True)
            for _ in range(length)]


def pair_order(repeat: int, cell_index: int) -> tuple[str, str]:
    """Alternate AB and BA for each cell across repeats."""
    return ARMS if (repeat + cell_index) % 2 == 0 else ARMS[::-1]


def summarize(samples: list[dict]) -> dict:
    cells: dict[tuple, dict] = {}
    for row in samples:
        pairs = cells.setdefault((row["case"], row["width"]), {})
        pairs.setdefault(row["repeat"], {})[row["arm"]] = row["ms"]
    out = {}
    for (case, width), pairs in sorted(cells.items()):
        full = [pairs[k] for k in sorted(pairs) if set(pairs[k]) == set(ARMS)]
        if not full:
            continue
        base = [p["baseline"] for p in full]
        cand = [p["candidate"] for p in full]
        b, c = statistics.median(base), statistics.median(cand)
        paired = [(p["baseline"] - p["candidate"]) / p["baseline"] for p in full]
        out[f"{case}/w{width}"] = {
            "pairs": len(full), "median_baseline_ms": b, "median_candidate_ms": c,
            "median_time_reduction": (b - c) / b, "median_speed_gain": b / c - 1,
            "median_paired_time_reduction": statistics.median(paired),
            "candidate_faster_pairs": sum(v > 0 for v in paired),
            "baseline_range_ms": [min(base), max(base)],
            "candidate_range_ms": [min(cand), max(cand)],
        }
    return out


def decide(summary: dict, failures: list) -> dict:
    reasons = [f"{len(failures)} parity, dispatch or installation failure(s)"] if failures else []
    for case in CASES:
        cell = summary.get(f"{case}/w8")
        if cell is None or cell["pairs"] < MIN_PAIRS:
            reasons.append(f"{case}: fewer than {MIN_PAIRS} complete width-8 pairs")
        elif cell["median_time_reduction"] < MIN_REDUCTION:
            reasons.append(f"{case}: width-8 median time reduction "
                           f"{100 * cell['median_time_reduction']:.2f}% is below 3%")
    return {"verdict": "reject" if reasons else "pass", "reasons": reasons}


# ---- host evidence ----------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(UTC).isoformat()


def _command(*args: str) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"error: {exc}"


def light_health() -> dict:
    return {"time": _now(),
            "pressure_level": _command("sysctl", "-n", "kern.memorystatus_vm_pressure_level"),
            "swap": _command("sysctl", "-n", "vm.swapusage")}


def health(server: str) -> dict:
    """Read-only host and live-server snapshot."""
    snap = light_health()
    snap["free_percent"] = _command("sysctl", "-n", "kern.memorystatus_level")
    snap["thermal"] = _command("pmset", "-g", "therm")
    snap["loadavg"] = os.getloadavg()
    usage = _command("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator")
    snap["gpu_utilization_percent"] = [int(v) for v in
                                       re.findall(r'"Device Utilization %"=(\d+)', usage)]
    wanted = {"health": ("status", "mode", "target_bits", "small_m", "sdpa_split",
                         "multirow_attn", "memory_guard"),
              "metrics": ("requests", "prompt_tokens", "completion_tokens", "memory", "system")}
    snap["live_server"] = {}
    for endpoint, keys in wanted.items():
        try:
            with urlopen(f"{server.rstrip('/')}/{endpoint}", timeout=5) as response:
                body = json.load(response)
            snap["live_server"][endpoint] = {k: body.get(k) for k in keys}
        except (OSError, ValueError) as exc:
            snap["live_server"][endpoint] = {"error": str(exc)}
    return snap


def install_hashes() -> dict:
    """SHA-256 of each installed mlx-dspark Python file, checked against the wheel RECORD."""
    from importlib import metadata

    dist = metadata.distribution("mlx-dspark")
    files, mismatched = {}, []
    for entry in dist.files or []:
        if entry.hash and entry.suffix == ".py" and entry.parts[0] == "mlx_dspark":
            data = Path(entry.locate()).read_bytes()
            digest = hashlib.new(entry.hash.mode, data).digest()
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry.hash.value:
                mismatched.append(str(entry))
            files[str(entry)] = hashlib.sha256(data).hexdigest()
    return {"versions": {n: metadata.version(n) for n in ("mlx-dspark", "mlx", "mlx-vlm")},
            "files_checked": len(files), "record_mismatches": mismatched, "sha256": files}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---- MLX helpers ------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def candidate_kernel():
    import mlx.core as mx
    from mlx_dspark import inkling_kernels as K

    return mx.fast.metal_kernel(
        name=CANDIDATE_NAME,
        input_names=["x", "w", "s", "g", "eids", "src", "dst"],
        output_names=["out"],
        header=K._HEADER,
        source=candidate_source(K._SOURCE_RUN),
        compile_options={"math_mode": "safe"},
    )


def same_bits(a, b) -> bool:
    """Equal shape, dtype and bit pattern. Signed zeros differ; equal NaN patterns match."""
    import mlx.core as mx

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    unsigned = {2: mx.uint16, 4: mx.uint32}[a.itemsize]
    return bool(mx.all(a.view(unsigned) == b.view(unsigned)).item())


def finite(a) -> bool:
    import mlx.core as mx

    return bool(mx.all(mx.isfinite(a)).item())


def digest(a) -> str:
    import mlx.core as mx
    import numpy as np

    raw = a.view(mx.uint8)
    mx.eval(raw)
    return _sha(np.array(raw).tobytes())


def replay(K, kernels: dict, linear, x, eids, src, dst) -> dict:
    """One real-layer launch through both kernels and through the stock per-route gather."""
    import mlx.core as mx

    out, calls = {}, {}
    for arm, kernel_object in kernels.items():
        with scoped_run_kernel(K, kernel_object) as count:
            out[arm] = K.run_qmv(x, linear, eids, src, dst)
            mx.eval(out[arm])
        calls[arm] = count[0]
    stock = linear(x[src][:, None, :], eids)[:, 0, :]
    mx.eval(stock)
    routed = {arm: value[dst] for arm, value in out.items()}
    return {
        "candidate_equals_baseline": same_bits(out["candidate"], out["baseline"]),
        "candidate_equals_stock": same_bits(routed["candidate"], stock),
        "baseline_equals_stock": same_bits(routed["baseline"], stock),
        "finite": all(finite(v) for v in (out["baseline"], out["candidate"], stock)),
        "one_launch_per_arm": calls == {arm: 1 for arm in ARMS},
    }


def _new_tally() -> dict:
    return {"replays": 0, "routes": 0, "run_length_counts": Counter(), "failed_checks": []}


def _add(tally: dict, label: str, result: dict, eids: list[int]) -> None:
    tally["replays"] += 1
    tally["routes"] += len(eids)
    tally["run_length_counts"].update(run_lengths(eids))
    bad = [name for name, ok in result.items() if not ok]
    if bad:
        tally["failed_checks"].append({"label": label, "checks": bad})


class Verifier:
    """Fresh prefill, then one synchronized target verify, as in the council width screen."""

    def __init__(self, K, model, taps, prompts):
        self.K, self.model, self.taps, self.prompts = K, model, taps, prompts

    def sample(self, case: str, width: int, kernel_object, capture: list | None = None):
        import mlx.core as mx

        prompt, continuation = self.prompts[case]
        prefix = prompt + continuation[:PREFIX_NEW]
        pending = mx.array([continuation[PREFIX_NEW:PREFIX_NEW + width]])
        assert pending.shape == (1, width)
        cache = self.model.make_cache()
        for i in range(0, len(prefix), 512):
            logits, features = self.model.prefill(
                mx.array([prefix[i:i + 512]]), cache, self.taps, want_logits=True)
            mx.eval(logits, features)
        original = self.K.run_qmv
        if capture is not None:
            def record(x, linear, eids, src, dst):
                capture.append((x, linear, eids, src, dst))
                return original(x, linear, eids, src, dst)
            self.K.run_qmv = record
        try:
            with scoped_run_kernel(self.K, kernel_object) as calls:
                mx.eval(pending)
                mx.synchronize()
                start = time.perf_counter()
                logits, features = self.model.verify(pending, cache, self.taps)
                mx.eval(logits, features)
                mx.synchronize()
                ms = 1000 * (time.perf_counter() - start)
        finally:
            self.K.run_qmv = original
        if capture is not None:
            mx.eval(*[a for c in capture for a in (c[0], c[2], c[3], c[4])])
        self.model.reset_spec()      # abort the open transaction outside the timed region
        return ms, calls[0], logits, features


# ---- the experiment ---------------------------------------------------------------------------
def experiment(args, record: dict, save) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    overrides = sorted(k for k in os.environ if k.startswith("MLX_"))
    if overrides:
        raise RuntimeError(f"Unset MLX overrides to keep the runtime settings pinned: {overrides}")
    failures: list[dict] = record["failures"]

    def fail(kind: str, **detail) -> None:
        failures.append({"kind": kind, **detail})

    record["installation"] = {"before": install_hashes()}
    installed = record["installation"]["before"]
    if installed["versions"]["mlx-dspark"] != PACKAGE_VERSION or installed["record_mismatches"]:
        raise RuntimeError("Installed mlx-dspark is not the unmodified 0.21.3 release")
    if installed["sha256"]["mlx_dspark/inkling_kernels.py"] != KERNELS_FILE_SHA256:
        raise RuntimeError("inkling_kernels.py differs from the pinned file")

    calibrate = importlib.import_module("mlx_dspark.calibrate")
    production = Path(calibrate.CACHE_DIR) / "calibration.json"
    work = Path(tempfile.mkdtemp(prefix="expert-tile-", dir=args.work_dir))
    private = work / "calibration"
    shutil.copytree(calibrate.CACHE_DIR, private)
    calibrate.CACHE_DIR = str(private)
    record["calibration"] = {
        "private_dir": str(private),
        "production_sha256_before": _sha(production.read_bytes()),
        "private_sha256_before_load": _sha((private / "calibration.json").read_bytes()),
    }

    import mlx.core as mx
    from mlx_dspark import inkling_kernels as K
    from mlx_dspark.generate import encode_messages
    from mlx_dspark.load import _resolve

    from .cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
    from .tasks import THROUGHPUT_PROMPTS

    gen = importlib.import_module("mlx_dspark.generate")
    sources = (_sha(K._SOURCE_RUN.encode()), _sha(K._HEADER.encode()))
    if sources != (SOURCE_RUN_SHA256, HEADER_SHA256):
        raise RuntimeError("Kernel source differs from the pinned 0.21.3 source")
    device = mx.device_info().get("device_name")
    revision = Path(_resolve(MODEL_DEFAULT)).resolve().name
    if device != DEVICE or revision != TARGET_REVISION:
        raise RuntimeError(f"Wrong device or target release: {device}, {revision}")
    wide = candidate_source(K._SOURCE_RUN)
    record["candidate"] = {
        "metal_name": CANDIDATE_NAME, "source_sha256": _sha(wide.encode()),
        "base_source_sha256": SOURCE_RUN_SHA256, "header_sha256": HEADER_SHA256,
        "source_diff": list(difflib.unified_diff(K._SOURCE_RUN.splitlines(), wide.splitlines(),
                                                 "installed", "candidate", lineterm="")),
    }
    installed_factory = K._run_kernel
    kernels = {"baseline": installed_factory(), "candidate": candidate_kernel()}

    _, model, tokenizer, drafter, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
    record["calibration"]["private_sha256_after_load"] = _sha(
        (private / "calibration.json").read_bytes())
    record["runtime"] = {
        "device": device, "target": MODEL_DEFAULT, "target_revision": revision,
        "target_bits": 0, "drafter": DFLASH2_DEFAULT, "inkling_fused": model.inkling_fused,
        "small_m_modules": len(gen.SMALL_M_IDS or ()),
        "sdpa_split": repr(gen.SDPA_SPLIT_CFG), "multirow": repr(gen.MULTIROW_CFG),
    }
    if not model.inkling_fused.get("moe"):
        raise RuntimeError("The fused expert path is off; the experiment cannot reach the kernel")

    from ._paths import find_artifact

    oracle_path = find_artifact("council_stock_192.json")
    oracle = json.loads(oracle_path.read_text())
    if oracle["revision"] != TARGET_REVISION:
        raise RuntimeError("Stock continuation belongs to another target release")
    prompts = {}
    record["prefixes"] = {"continuation_file_sha256": _sha(oracle_path.read_bytes())}
    for case in CASES:
        prompt = encode_messages(tokenizer, [{"role": "user", "content": THROUGHPUT_PROMPTS[case]}],
                                 reasoning_effort="high")
        continuation = oracle["rows"][case]["tokens"]
        prompts[case] = (prompt, continuation)
        prefix = prompt + continuation[:PREFIX_NEW]
        record["prefixes"][case] = {"prefix_tokens": len(prefix),
                                    "prefix_sha256": _sha(json.dumps(prefix).encode())}
    taps = list(drafter.config.target_layer_ids)
    verifier = Verifier(K, model, taps, prompts)

    projections = []
    for index, layer in enumerate(model.model.language_model.model.layers):
        for name in ("gate_proj", "up_proj", "down_proj"):
            projections.append((index, name, getattr(layer.mlp.switch_mlp, name)))
    formats: dict[str, list] = {}
    for index, name, linear in projections:
        spec = K.layer_spec(linear)
        if spec is None:
            raise RuntimeError(f"Unsupported expert projection: layer {index} {name}")
        bits, group, mode = spec
        k = int(linear.scales.shape[-1]) * group
        key = (f"{mode} bits={bits} group={group} K={k} N={linear.weight.shape[-2]} "
               f"experts={linear.weight.shape[0]} fast={K.fast_variant(bits, k)} "
               f"global_scale={K.global_factor(linear) is not None}")
        formats.setdefault(key, []).append((index, name, linear))
    record["formats"] = {
        key: {"projections": len(v), "first": f"layer {v[0][0]} {v[0][1]}"}
        for key, v in formats.items()}
    modes = {K.layer_spec(lin)[2] for _, _, lin in projections}
    record["format_modes_covered"] = sorted(modes)
    if modes != {"nvfp4", "mxfp8"}:
        fail("format_coverage", modes=sorted(modes))
    save()

    with gen.small_m_matmul(gen.SMALL_M_IDS), gen._sdpa_split_scope(gen.SDPA_SPLIT_CFG), \
            gen._multirow_scope(gen.MULTIROW_CFG):
        # 1. whole-verify parity, route histograms and replay of every captured real launch
        captured_tally = _new_tally()
        real_inputs: dict[int, object] = {}
        record["whole_verify_parity"] = []
        for case in CASES:
            for width in PARITY_WIDTHS:
                _, base_calls, base_logits, base_features = verifier.sample(
                    case, width, kernels["baseline"])
                store: list = []
                _, cand_calls, logits, features = verifier.sample(
                    case, width, kernels["candidate"], capture=store)
                row = {
                    "case": case, "width": width, "baseline_kernel_calls": base_calls,
                    "candidate_kernel_calls": cand_calls, "captured_run_qmv_calls": len(store),
                    "logits_dtype": str(logits.dtype), "features_dtype": str(features.dtype),
                    "logits_bit_equal": same_bits(logits, base_logits),
                    "features_bit_equal": same_bits(features, base_features),
                    "finite": all(finite(a) for a in
                                  (logits, features, base_logits, base_features)),
                    "run_length_histogram": dict(sorted(Counter(
                        n for call in store[::3] for n in run_lengths(call[2].tolist())).items())),
                }
                record["whole_verify_parity"].append(row)
                if not (row["logits_bit_equal"] and row["features_bit_equal"] and row["finite"]
                        and base_calls == cand_calls == len(store) == CALLS_PER_VERIFY):
                    fail("whole_verify_parity", case=case, width=width)
                for n, (x, linear, eids, src, dst) in enumerate(store):
                    _add(captured_tally, f"{case} w{width} call {n}",
                         replay(K, kernels, linear, x, eids, src, dst), eids.tolist())
                    if case == CASES[0] and width == max(PARITY_WIDTHS):
                        real_inputs[id(linear)] = x
                del store
                mx.clear_cache()
                print(f"parity {case} w{width}: logits {row['logits_bit_equal']} "
                      f"features {row['features_bit_equal']}", flush=True)
        record["replay_captured"] = captured_tally
        save()

        # 2. constructed runs of 1..8 and >8 on real weights and real activations
        synthetic, single = _new_tally(), _new_tally()
        rng = random.Random(SEED)

        def constructed(tally, label, linear, eids_list, convention):
            real = real_inputs[id(linear)]
            routes, rows = len(eids_list), int(real.shape[0])
            eids = mx.array(eids_list, dtype=mx.int32)
            identity = mx.arange(routes, dtype=mx.int32)
            picks = mx.array([rng.randrange(rows) for _ in range(routes)], dtype=mx.int32)
            if convention == "up_gate":          # x per row, routes read their row
                x, src, dst = real, picks, identity
            else:                                # down: x per route, outputs permuted
                order = list(range(routes))
                rng.shuffle(order)
                x, src, dst = real[picks], identity, mx.array(order, dtype=mx.int32)
            mx.eval(x, eids, src, dst)
            _add(tally, f"{label} {convention}",
                 replay(K, kernels, linear, x, eids, src, dst), eids_list)

        for n, (index, name, linear) in enumerate(projections):
            plan = route_plan(RUN_LENGTHS, int(linear.weight.shape[0]), SEED + n)
            for convention in ("up_gate", "down"):
                constructed(synthetic, f"layer {index} {name}", linear, plan, convention)
        for key, members in formats.items():
            _, name, linear = members[0]
            experts = int(linear.weight.shape[0])
            plans = [route_plan((length,), experts, SEED + length) for length in RUN_LENGTHS]
            last = experts - 1
            plans.append([0, 0, last, 0, 0, 0, 0, 0])      # a non-adjacent repeat of one expert
            for plan in plans:
                for convention in ("up_gate", "down"):
                    constructed(single, f"{key} runs {run_lengths(plan)}", linear, plan, convention)
        record["replay_constructed_all_projections"] = synthetic
        record["replay_single_run_per_format"] = single
        for label, tally in (("captured", captured_tally), ("constructed", synthetic),
                             ("single", single)):
            if tally["failed_checks"]:
                fail("replay_parity", set=label, count=len(tally["failed_checks"]))
        probe = real_inputs[id(projections[0][2])]
        flipped = (probe.view(mx.uint16) ^ mx.array(1, dtype=mx.uint16)).view(probe.dtype)
        record["checker_detects_bit_flip"] = not same_bits(probe, flipped)
        if not record["checker_detects_bit_flip"]:
            fail("checker")
        real_inputs.clear()
        mx.clear_cache()
        save()
        print(f"replay done: captured {captured_tally['replays']}, constructed "
              f"{synthetic['replays']}, single {single['replays']}, failures {len(failures)}",
              flush=True)

        # 3. interleaved timing
        cells = [(case, width) for case in CASES for width in TIMED_WIDTHS]
        reference = {}
        record["warmup"] = []
        for case, width in cells:
            for round_ in range(WARMUP):
                for arm in ARMS[::-1]:
                    ms, calls, logits, features = verifier.sample(case, width, kernels[arm])
                    record["warmup"].append({"case": case, "width": width, "arm": arm,
                                             "round": round_ + 1, "ms": ms, "kernel_calls": calls})
                    if arm == "baseline":
                        reference[case, width] = (logits, features)
        record["health"]["before_timing"] = health(args.server)
        for repeat in range(args.pairs):
            record["health"]["per_repeat"].append({"repeat": repeat + 1, **health(args.server)})
            shuffled = list(cells)
            random.Random(SEED + repeat).shuffle(shuffled)
            for case, width in shuffled:
                pair = {}
                ref_logits, ref_features = reference[case, width]
                for position, arm in enumerate(pair_order(repeat, cells.index((case, width)))):
                    ms, calls, logits, features = verifier.sample(case, width, kernels[arm])
                    row = {
                        "repeat": repeat + 1, "case": case, "width": width, "arm": arm,
                        "position": position + 1, "ms": ms, "kernel_calls": calls,
                        "logits_equal_reference": same_bits(logits, ref_logits),
                        "features_equal_reference": same_bits(features, ref_features),
                        "finite": finite(logits) and finite(features),
                        "logits_sha256": digest(logits), "features_sha256": digest(features),
                    }
                    record["samples"].append(row)
                    pair[arm] = (logits, features)
                    if not (row["logits_equal_reference"] and row["features_equal_reference"]
                            and row["finite"] and calls == CALLS_PER_VERIFY):
                        fail("timed_sample", case=case, width=width, repeat=repeat + 1, arm=arm)
                both = zip(pair["baseline"], pair["candidate"], strict=True)
                if not all(same_bits(a, b) for a, b in both):
                    fail("timed_pair", case=case, width=width, repeat=repeat + 1)
            record["summary"] = summarize(record["samples"])
            save()
            print(f"timing repeat {repeat + 1}/{args.pairs}", flush=True)
        record["health"]["after_timing"] = health(args.server)
        record["mlx_memory_bytes"] = {"active": mx.get_active_memory(),
                                      "peak": mx.get_peak_memory()}

    record["kernel_factory_restored"] = K._run_kernel is installed_factory
    record["installation"]["after"] = install_hashes()
    record["installation"]["unchanged"] = record["installation"]["after"] == installed
    record["calibration"]["production_sha256_after"] = _sha(production.read_bytes())
    record["calibration"]["private_sha256_after_run"] = _sha(
        (private / "calibration.json").read_bytes())
    if not (record["kernel_factory_restored"] and record["installation"]["unchanged"]):
        fail("installation_or_restore")
    record["calibration"]["private_unchanged"] = (
        record["calibration"]["private_sha256_after_run"]
        == record["calibration"]["private_sha256_before_load"])
    if not record["calibration"]["private_unchanged"]:
        fail("runtime_settings_remeasured")
    shutil.rmtree(work)

    record["summary"] = summarize(record["samples"])
    one = {case: record["summary"][f"{case}/w1"]["median_time_reduction"] for case in CASES}
    record["width1_guard"] = {
        "median_time_reduction": one,
        "slower_than_2pct": [case for case, value in one.items() if value < -0.02],
    }
    record["decision"] = decide(record["summary"], failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="baselines/council_expert_tile.json")
    parser.add_argument("--server", default="http://127.0.0.1:18129")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--work-dir", default=None, help="parent of the temporary calibration")
    parser.add_argument("--lock", default=GPU_LOCK, help="shared advisory lock for this GPU")
    args = parser.parse_args(argv)
    if args.pairs < MIN_PAIRS or args.pairs % 2:
        parser.error("--pairs must be an even number of at least 6")
    out = Path(args.out)
    if out.exists() and json.loads(out.read_text()).get("status") == "complete":
        parser.error(f"{out} holds a complete run; keep it and name another file")
    record = {
        "experiment": "exact-size 5..8 route tiles in mlx_dspark.inkling_kernels._SOURCE_RUN",
        "status": "running", "created": _now(), "decision_rule": DECISION_RULE,
        "protocol": {
            "cases": CASES, "prefix": "encoded high-reasoning prompt + 48 stock tokens",
            "timed_widths": TIMED_WIDTHS, "parity_widths": PARITY_WIDTHS, "pairs": args.pairs,
            "warmup_per_arm_per_cell": WARMUP, "run_lengths": RUN_LENGTHS, "seed": SEED,
            "timed_region": "model.verify + eval + synchronize; fresh prefilled cache per sample; "
                            "reset_spec after the timed region; both arms use the same "
                            "counting wrapper",
        },
        "health": {"per_repeat": []}, "failures": [], "samples": [],
        "code_sha256": {name: _sha((Path(__file__).parent / name).read_bytes())
                        for name in ("expert_tile.py", "cli.py", "tasks.py")},
    }

    def save() -> None:
        out.write_text(json.dumps(record, indent=1) + "\n")

    code = 1
    print("waiting for the shared GPU lock", flush=True)
    asked = time.time()
    with open(args.lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            record["lock"] = {"path": args.lock, "wait_seconds": time.time() - asked,
                              "acquired": _now()}
            print(f"lock acquired after {record['lock']['wait_seconds']:.0f} s", flush=True)
            record["health"]["lock_acquired"] = health(args.server)
            save()
            experiment(args, record, save)
            record["status"] = "complete"
            code = 0
        except BaseException:
            record["status"] = "failed"
            record["error"] = traceback.format_exc()
            record["decision"] = {"verdict": "reject", "reasons": ["the run did not complete"]}
            raise
        finally:
            record["lock"]["released"] = _now()
            save()
            fcntl.flock(handle, fcntl.LOCK_UN)
    print(json.dumps({"decision": record["decision"], "summary": record["summary"],
                      "width1_guard": record["width1_guard"],
                      "failures": len(record["failures"])}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
