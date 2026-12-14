"""Check the host, replay archived trials, or run one explicitly selected GPU stage."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

from tps_suite.core import checkpoint_audit, comparison, gpu_guard, progress, results, telemetry

ROOT = results.REPO_ROOT
HERE = Path(__file__).resolve().parents[1]
PREVIOUS = HERE.parent / "17-qwen4-dflash2-chain"
SUITE = ROOT / "bench/tps-suite"
QPY = Path.home() / ".local/share/qwen4-mlx/venv/bin/python"
GPU_TESTS = SUITE / "tests/qwen4_gpu"
sys.path.insert(0, str(PREVIOUS / "scripts"))
import run_exp17 as chain  # noqa: E402

ARCHIVE = PREVIOUS / "runs/exp17_summary.json"
G1 = HERE.parent / "16-qwen4-baseline-and-tap/runs/exp16_summary.json"


def preflight():
    doc, _ = chain.inputs()
    if Path(doc["model"]) != checkpoint_audit.DEFAULT_MODEL_DIR:
        raise ValueError("Unexpected target checkpoint")
    prompts = comparison.prompts(doc["workloads"])
    if not os.access(QPY, os.X_OK) or not os.access(telemetry.TELEMETRY_BINARY, os.X_OK):
        raise RuntimeError("Missing worker Python or telemetry helper")
    if not checkpoint_audit.run_audit()["ok"]:
        raise RuntimeError("Checkpoint audit failed")
    errors = gpu_guard.repo_violations(gpu_guard.GuardDeps(), gpu_guard.EXPECTED_MLX_DSPARK_HEAD)
    if errors:
        raise RuntimeError(str(errors))
    return doc["model"], prompts


def replay(out):
    """Recompute each comparison from the four raw slots, including old drift rules."""
    source = results.read_json(ARCHIVE)
    sha = results.sha256_file(ARCHIVE)
    prov = source["provenance"]
    if prov["inputs"]["prompt_manifest_sha256"] != results.sha256_file(
        chain.MANIFESTS / "primary_workloads.json"
    ):
        raise ValueError("Changed prompt manifest")
    for name, path in (
        ("exp16", G1),
        ("part1", ARCHIVE.with_suffix(".part1.json")),
        ("part2", ARCHIVE.with_suffix(".part2.json")),
    ):
        if prov["extra"][name + "_sha256"] != results.sha256_file(path):
            raise ValueError(f"Changed source: {name}")
    measured = comparison.direct_variant(
        source["blocks"], source["m_star"], source["winner_tap"], legacy=True
    )
    selected = tuple(source["winner_variant"])
    if not source["telemetry"]["valid"]:
        raise ValueError("Invalid source telemetry")
    report = dict(
        source_sha256=sha,
        selected_variant=selected,
        measured_variant=measured,
        direct_match=selected == measured,
        mode="replay",
        promotable=False,
        comparisons={},
    )
    for key in ("blocks", "ab_drafter_rows", "ab_frspec_rows"):
        rows = source[key]
        comparison.validate(rows, legacy=True)
        for i in range(1, len(rows) + 1):
            data = progress.publish(
                out / key, rows[:i], source=f"Experiment 17 · {key} · {sha[:12]}", legacy=True
            )
        report["comparisons"][key] = dict(
            arm_a=data["arm_a"], arm_b=data["arm_b"], statistics=data["statistics"]
        )
    results.write_json_atomic(out / "replay.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "comparisons"}))


def entry_tests(out, stage):
    """Collect the real test names. A skipped test cannot satisfy the entry gate."""
    xml = out / "parity.xml"
    command = [str(QPY), "-m", "pytest", "-q", str(GPU_TESTS), "--junitxml", str(xml)]
    if stage == "confirm":
        command += ["--ignore", str(GPU_TESTS / "test_turbo_kernels.py")]
    else:
        command += ["-k", "not test_turbo_microbenchmark_report"]
    with (out / "parity.log").open("w") as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    cases = ElementTree.parse(xml).findall(".//testcase") if xml.exists() else []
    bad = [
        c.attrib["name"]
        for c in cases
        if any(c.find(s) is not None for s in ("skipped", "failure", "error"))
    ]
    names = [c.attrib["name"] for c in cases]
    required = {"test_generate_spec_and_prefix_reuse_bit_exact", "test_frspec_shortlist_parity"}
    if stage != "confirm":
        required.update(
            {
                "test_6bit_dequant_and_moe_union_parity",
                "test_hc_and_qmm8_parity",
                "test_gdn_qsa_and_drafter_parity",
                "test_turbo_40layer_parity_rollback_and_neg_controls",
            }
        )
    missing = sorted(required - set(names))
    passed = rc == 0 and not bad and not missing
    results.write_json_atomic(
        out / "parity.json",
        dict(
            passed=passed,
            command=command,
            returncode=rc,
            tests=names,
            failed_or_skipped=bad,
            missing=missing,
        ),
    )
    if not passed:
        raise RuntimeError(f"Entry gate failed. See {out / 'parity.log'}")


def arms(stage):
    control = chain.arm_spec("bf16-m6", stock=False, drafter="bf16", m=6)
    if stage == "confirm":
        return chain.arm_spec("stock-m1", stock=True), chain.arm_spec(
            "bf16-frspec-m6", stock=False, drafter="bf16", frspec=True, m=6
        )
    if stage == "turbo":
        return control, chain.arm_spec(
            "turbo-bf16-m6", stock=False, drafter="bf16", m=6, turbo=True
        )
    raise ValueError("No measurement arms for this stage")


def collect(out, stage, worker, prompts, record, contract):
    """A/A probes measure control noise. Only paired trials enter the plot."""
    from types import SimpleNamespace

    a, b = arms(stage)
    warmed = set()
    args = SimpleNamespace(max_tokens=None)
    rows = []
    controls = []
    for wk, prompt in prompts.items():

        def measure(right, setting):
            row = chain.measure(worker, a, right, prompt, *setting, args, warmed, progress=record)
            comparison.validate([row], expected=(a, right), complete=False)
            if (
                row["workload"] != wk
                or tuple(row["sampling"]) != setting
                or row["token_limit"] != contract["token_limits"][wk]
            ):
                raise ValueError(f"Trial differs from the scheduled workload or settings: {wk}")
            return row

        # One A/A probe per prompt with the first primary seed.
        control = measure(dict(a, label="repeat-" + a["label"]), comparison.MODES[1])
        results.write_json_atomic(out / f"control-{wk}.json", control)
        x, y = comparison.speeds(control)
        controls.append(abs(y / x - 1))
        record(
            "control",
            workload=wk,
            reference=x,
            repeat=y,
            sha256=results.sha256_file(out / f"control-{wk}.json"),
        )
        for setting in comparison.MODES:
            row = measure(b, setting)
            rows.append(row)
            filename = f"block-{len(rows):03}.json"
            path = results.write_json_atomic(out / filename, row)
            record(
                "block", key=comparison.key(row), path=filename, sha256=results.sha256_file(path)
            )
            data = progress.publish(
                out / "paired", rows, source=f"{out.name} · block-001 to {len(rows):03}"
            )
            print(
                f"{len(rows)}/{len(comparison.SCHEDULE)} · {out / 'paired.latest.html'}", flush=True
            )
    comparison.validate(rows, expected=(a, b))
    comparison.check_contract({"contract": contract}, comparison.contract())
    stats = data["statistics"]
    noise = max(controls)
    results.write_json_atomic(
        out / "comparison.json",
        dict(
            arm_a=a,
            arm_b=b,
            statistics=stats,
            max_control_noise=noise,
            speed_screen=False,
            guard_ok=False,
            meets_timing_threshold=stats["promotes_plus3pct"]
            and stats["primary"]["geo_mean_ratio"] > 1 + noise,
            quality="pending-tiers-2-3-4",
            promotable=False,
        ),
    )


def guarded_stage(args):
    """Run in the child of the existing GPU guard only."""
    out = args.out
    contract = results.read_json(out / "contract.json")
    comparison.check_contract({"contract": contract}, comparison.contract())
    model, prompts = preflight()
    record = chain.progress_log(out / "run.json", 18)
    entry_tests(out, args.stage)
    record("parity_passed")
    if args.stage == "parity":
        return
    with chain.Qwen4MLXWorker() as worker:
        worker.load(model=model, tap="A")
        collect(out, args.stage, worker, prompts, record, contract)
    record("measured", promotable=False)


def launch(stage, out):
    """Save the parent guard verdict after its final host and service checks."""
    contract = comparison.contract()
    results.write_json_atomic(out / "contract.json", contract)
    results.write_json_atomic(
        out / "provenance.json",
        results.collect_provenance(
            experiment="exp18",
            prompt_manifest_sha256=results.sha256_file(chain.MANIFESTS / "primary_workloads.json"),
            extra={"stage": stage, "contract_sha256": results.sha256_file(out / "contract.json")},
        ),
    )
    cmd = [sys.executable, str(Path(__file__).resolve()), stage, "--child-output", str(out)]
    cfg = gpu_guard.GuardConfig(block_max_duration_s=600 if stage == "parity" else 2700)
    report = gpu_guard.run_guarded(cmd, cfg, gpu_guard.GuardDeps())
    results.write_json_atomic(out / "guard.json", report)
    valid = report["ok"] and report["exit_code"] == 0
    path = out / "comparison.json"
    if path.exists():
        comparison_result = results.read_json(path)
        comparison_result.update(
            guard_ok=valid, speed_screen=valid and comparison_result["meets_timing_threshold"]
        )
        results.write_json_atomic(path, comparison_result)
    if not valid:
        raise RuntimeError(f"Guard or child failed. Discard timings. See {out / 'guard.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("check", "replay", "parity", "confirm", "turbo"),
        nargs="?",
        default="check",
    )
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child_output is not None:
        if args.stage not in ("confirm", "turbo", "parity"):
            parser.error("Only guarded stages use a child process")
        args.out = args.child_output
        chain.guarded_run(guarded_stage, args)
        return
    if args.stage == "check":
        preflight()
        report = gpu_guard.check_only(gpu_guard.GuardConfig(), gpu_guard.GuardDeps())
        print(json.dumps(report, indent=2, sort_keys=True))
        return report["exit_code"]
    if args.stage != "replay":
        preflight()
    stamp = results.utc_now_iso().replace("-", "").replace(":", "")
    out = HERE / "runs" / f"{stamp}-{args.stage}"
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    if args.stage == "replay":
        replay(out)
    else:
        launch(args.stage, out)


if __name__ == "__main__":
    raise SystemExit(main())
