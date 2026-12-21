"""G1 entry gate, stock Qwen4 baseline, component accounting, and tap ranking."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np

from tps_suite.adapters.qwen4_mlx import Qwen4MLXWorker
from tps_suite.core import (
    checkpoint_audit,
    gpu_guard,
    oracle,
    quality,
    results,
    roofline,
    telemetry,
)

ROOT = results.REPO_ROOT
MANIFESTS = ROOT / "bench/tps-suite/manifests"
QPY = Path.home() / ".local/share/qwen4-mlx/venv/bin/python"
WIDTHS = (1, 2, 4, 6, 7, 8, 9, 16)
TAPS = ("A", "E", "B", "C", "D")


def guarded_run(operation, args):
    """Use the existing parent guard or acquire one for this standalone CLI."""
    deps = gpu_guard.GuardDeps()
    lock = deps.lock_path
    if lock.exists():
        with lock.open("rb") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                # The suite guard holds its lock across child creation. Check ancestry
                # so an independent guard cannot authorize this experiment.
                parents = {p.pid: p.ppid for p in gpu_guard.list_processes(deps)}
                owners = subprocess.run(
                    ["lsof", "-t", str(lock)],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                holders = set(map(int, owners.stdout.split()))
                pid = os.getppid()
                while pid > 1:
                    if pid in holders:
                        operation(args)
                        return
                    pid = parents.get(pid, 1)
                raise RuntimeError("A different process owns the GPU guard")
    raise SystemExit(
        gpu_guard.main(
            ["--block-max-duration", "2700", "--", sys.executable, *sys.argv]
        )
    )


def manifest(name, key):
    path = MANIFESTS / name
    obj = results.read_json(path)
    for row in obj[key]:
        encoded = json.dumps(row["token_ids"], separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != row["sha256"]:
            raise ValueError(f"Token hash mismatch in {path}")
    return obj


def inputs():
    return (
        manifest("primary_workloads.json", "workloads"),
        manifest("kl_corpus_qwen4.json", "sequences"),
    )


def progress_log(output, experiment):
    """Keep completed observations if the guard stops the run at its time limit."""
    run_id = uuid4().hex
    path = output.with_suffix(".progress.jsonl")

    def record(event, **fields):
        results.append_jsonl_atomic(
            path,
            dict(
                run_id=run_id,
                experiment=experiment,
                utc=results.utc_now_iso(),
                event=event,
                **fields,
            ),
        )

    record("start")
    return record


def workload_key(row):
    return f"{row['name']}-{row['target_context']}"


def primary(workloads):
    return [
        r
        for r in workloads
        if r["name"] in ("short_code", "long_code", "math_reasoning", "chat_prose")
    ]


def rpc(worker, method, **kwargs):
    public = getattr(worker, method, None)
    return public(**kwargs) if public is not None else worker._call(method, **kwargs)


def chunk(worker, tokens, path, offset, **kwargs):
    r = worker.teacher_force_chunk(tokens=tokens, output_path=str(path), **kwargs)
    if (r["positions"], r["cache_offset"]) != (len(tokens), offset + len(tokens)):
        raise ValueError("Teacher-force worker skipped positions")
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.dtype != np.float32 or a.shape != (len(tokens), 248320):
        raise ValueError("Worker returned invalid full-vocabulary logits")
    return a


def next_ids(sequence, longer=None):
    ids = sequence["token_ids"]
    if "lookahead_token_id" in sequence:
        return ids[1:] + [sequence["lookahead_token_id"]]
    if longer and longer[: len(ids)] == ids and len(longer) > len(ids):
        return longer[1 : len(ids) + 1]
    raise ValueError("Frozen corpus lacks the final next-token label")


def stock_ppl(worker, model, corpus):
    seq = next(row for row in corpus if row["length"] == 512)
    labels = next_ids(seq, max(corpus, key=lambda x: x["length"])["token_ids"])
    acc = quality.StreamedKLAccumulator()
    with TemporaryDirectory() as td:
        tmp = Path(td)
        for pos in range(0, 512, 256):
            chunk(
                worker,
                seq["token_ids"][pos : pos + 256],
                tmp / f"cand{pos}.npy",
                pos,
                m=1,
                reset=pos == 0,
            )

        def score(ref):
            rpc(ref, "load", model=model)
            for pos in range(0, 512, 256):
                ref_logits = chunk(
                    ref, seq["token_ids"][pos : pos + 256], tmp / "ref.npy", pos, m=1
                )
                acc.update(
                    ref_logits,
                    np.load(tmp / f"cand{pos}.npy", mmap_mode="r"),
                    labels[pos : pos + 256],
                )

        oracle.run_stock_after_candidate(worker, score)
    score = acc.result()
    score["passed"] = (
        score["positions"] == 512
        and 1 <= score["ref_ppl"] < 248320
        and abs(score["rel_ppl_delta_pct"]) <= 0.5
        and score["kl_mean"] <= 0.005
        and score["flips_margin_gt_050"] == 0
    )
    return score


def p1_decision(measurements):
    # Apply the threshold separately to code and math. Give each workload one vote.
    aggregates = {}
    for tap in (*TAPS, "wrong"):
        code = [v[tap] for k, v in measurements.items() if "code-" in k]
        math = [v[tap] for k, v in measurements.items() if "math_reasoning-" in k]
        e_code, e_math = mean(r["e"] for r in code), mean(r["e"] for r in math)
        aggregates[tap] = dict(
            e=mean([e_code, e_math]),
            code=e_code,
            math=e_math,
            latency_ms=mean(r["latency_ms"] for r in code + math),
        )
    ranked = sorted(
        TAPS, key=lambda t: (-aggregates[t]["e"], aggregates[t]["latency_ms"])
    )
    winner, second = ranked[:2]
    first, next_best = aggregates[winner], aggregates[second]
    margin = first["e"] / next_best["e"] - 1
    tie = {winner, second} == {"A", "E"} and margin < 0.15
    wrong_ok = first["e"] > aggregates["wrong"]["e"]
    eligible = min(first["code"], first["math"]) >= 2.5
    if all(v["e"] < 2.5 for k, v in aggregates.items() if k != "wrong"):
        verdict = "NO-GO"
    elif wrong_ok and eligible and (margin >= 0.15 or tie):
        verdict = "GO"
    else:
        verdict = "INCONCLUSIVE"
    return dict(
        verdict=verdict,
        winner=winner,
        margin=margin,
        wrong_control_passed=wrong_ok,
        g2_taps=[winner, second] if tie else [winner],
        scores=aggregates,
    )


def gpu_entry_tests():
    with TemporaryDirectory() as directory:
        report = Path(directory) / "tests.xml"
        command = [
            str(QPY),
            "-m",
            "pytest",
            "-q",
            str(ROOT / "bench/tps-suite/tests/qwen4_gpu"),
            "--junitxml",
            str(report),
        ]
        subprocess.run(command, check=True)
        cases = ElementTree.parse(report).findall(".//testcase")
        if not cases or any(
            any(
                c.find(status) is not None for status in ("skipped", "failure", "error")
            )
            for c in cases
        ):
            raise RuntimeError("G1 requires all Metal entry tests to pass")
        names = [case.attrib["name"] for case in cases]
        required = {
            "test_load_and_draft_real_checkpoints": 2,
            "test_prefix_and_two_subsequent_rounds": 24,
            "test_corrupt_commit_fails_parity": 3,
            "test_corrupt_proposal_q_breaks_support": 1,
        }
        for name, minimum in required.items():
            if sum(n.split("[", 1)[0] == name for n in names) < minimum:
                raise RuntimeError(f"G1 lacks required cases for {name}")
        return dict(passed=True, command=command[:-2], tests=names)


def run(args):
    workloads, corpus = inputs()
    record = progress_log(args.out, 16)
    model = workloads["model"]
    if corpus["model"] != model:
        raise ValueError("Frozen target paths disagree")
    audit = checkpoint_audit.run_audit(model)
    record("checkpoint_audit", result=audit)
    if not audit["ok"]:
        raise ValueError("G1 checkpoint audit failed")
    tier1 = gpu_entry_tests()
    record("gpu_tests", result=tier1)
    with Qwen4MLXWorker() as w:
        rpc(w, "load", model=model)
        ppl = stock_ppl(w, model, corpus["sequences"])
    record("stock_ppl", result=ppl)
    if not ppl["passed"]:
        raise RuntimeError(f"Stock PPL sanity check failed: {ppl}")
    ladder, probes, rankings = [], {}, {}
    continuation = corpus["sequences"][0]["token_ids"]
    with Qwen4MLXWorker() as w, telemetry.TelemetrySampler() as hw:
        rpc(w, "load", model=model)
        for row in workloads["workloads"]:
            if row["name"] != "prefill":
                continue
            prefix = row["token_ids"]
            w.prefill(
                tokens=prefix
            )  # Warm the prefix length before the measured ladder.
            serial = w.generate(
                tokens=prefix, max_tokens=args.decode_tokens, m=1, temperature=0
            )
            pre = w.prefill(tokens=prefix)
            for m in WIDTHS:
                rpc(w, "restore_prefix", tokens=prefix)
                force = w.teacher_force_chunk(tokens=continuation[: m * 8], m=m)
                ladder.append(
                    dict(
                        context=len(prefix),
                        m=m,
                        prefill=pre,
                        stock_decode_tps=serial["decode_tps"],
                        verify_ms=force["elapsed_ms"] / 8,
                        forced_tps=m * 8000 / force["elapsed_ms"],
                    )
                )
                record("ladder", result=ladder[-1])
        for row in primary(workloads["workloads"]):
            prefix = row["token_ids"]
            stock = w.generate(tokens=prefix, m=1, temperature=0, max_tokens=128)
            replay_ids = stock["token_ids"]
            if len(replay_ids) < max(WIDTHS):
                raise ValueError(
                    f"Stock completion is too short to profile {workload_key(row)} at M=16"
                )
            probes[workload_key(row)] = by_m = {}
            for m in WIDTHS:
                block = replay_ids[:m]
                profile = rpc(
                    w,
                    "profile_components",
                    tokens=block,
                    prefix=prefix,
                    repeats=args.repeats,
                )
                union = rpc(w, "collect_expert_union", tokens=block, prefix=prefix)
                rpc(w, "restore_prefix", tokens=prefix)
                n_blocks = min(8, len(replay_ids) // m)
                timings = w.teacher_force_chunk(tokens=replay_ids[: n_blocks * m], m=m)
                t_verify = timings["elapsed_ms"] / n_blocks
                floor = roofline.time_ms(
                    roofline.routed_moe_bytes(round(union["mean_union"])),
                    args.bandwidth,
                )
                measured = profile["component_ms"]["routed_moe"]
                by_m[str(m)] = dict(
                    profile=profile,
                    union=union,
                    verify_ms=t_verify,
                    t_stock_m1_ms=1000 / stock["decode_tps"],
                    union_moe_floor_ms=floor,
                    moe_excess_fraction=(measured - floor) / profile["step_ms"],
                )
                record("p0", workload=workload_key(row), m=m, result=by_m[str(m)])
        rpc(w, "load", model=model, drafter="bf16")
        for row in primary(workloads["workloads"]):
            if row["name"] != "chat_prose":
                rankings[workload_key(row)] = rpc(
                    w,
                    "rank_taps",
                    tokens=row["token_ids"],
                    m=8,
                    max_tokens=args.tap_tokens,
                )
                record(
                    "p1", workload=workload_key(row), result=rankings[workload_key(row)]
                )
    hardware = hw.summary()
    record("telemetry", result=hardware)
    if not hardware["valid"]:
        raise RuntimeError(f"Invalid G1 telemetry: {hardware['invalid_reasons']}")
    decision = p1_decision(rankings)
    reconciled = all(
        p["profile"]["reconciled"] for b in probes.values() for p in b.values()
    )
    route = {"GO": "exp17", "NO-GO": "exp19-reduced", "INCONCLUSIVE": "review-p1"}[
        decision["verdict"]
    ]
    if not reconciled:
        route = "review-p0"
    result = dict(
        experiment=16,
        checkpoint_audit=audit,
        tier1=tier1,
        stock_ppl=ppl,
        ladder=ladder,
        p0=probes,
        p0_reconciled=reconciled,
        p1=decision,
        tap_measurements=rankings,
        route=route,
        bandwidth_gb_s=args.bandwidth,
        telemetry=hardware,
        provenance=results.collect_provenance(
            experiment="exp16",
            prompt_manifest_sha256=results.sha256_file(
                MANIFESTS / "primary_workloads.json"
            ),
            extra={
                "corpus_sha256": results.sha256_file(MANIFESTS / "kl_corpus_qwen4.json")
            },
        ),
    )
    results.write_json_atomic(args.out, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--tap-tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--bandwidth", type=float, default=roofline.BANDWIDTH_GB_S)
    args = p.parse_args()
    guarded_run(run, args)


if __name__ == "__main__":
    main()
