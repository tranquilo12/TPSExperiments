"""Run the archived four-tier protocol with the NVFP4 target."""

import argparse
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from shutil import rmtree
from unittest.mock import patch

sys.dont_write_bytecode = True
import bench_nvfp4_paired as bench  # noqa: E402 (disable bytecode before local imports)

STAGES = (
    "stock_logits",
    "kernels",
    "candidate_generation",
    "stock_generation",
    "score_generation",
    "capability",
)
CANDIDATE = "tier3-nvfp4-tokens.json.gz"


class StockImportGuard:
    """Reject candidate imports even if the caller catches the import error."""

    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "mlx_dspark":
            self.attempts.append(fullname)
            raise ImportError(f"Stock worker cannot import {fullname}")
        return None


def tier12(run, scratch):
    import quality_kernels as kernels

    target, tok, draft = bench.load_stack()
    one = kernels.tier1(target, tok, draft)
    one["arm"] = "v3_nvfp4"
    one["reference"] = (
        "Pre-Turbo fused kernels on the same loaded NVFP4 expert weights and QVGO8 projections."
    )
    checks = [
        metric
        for table in (one["chain_and_tree"], one["active_rows"])
        for row in table.values()
        for metric in row.values()
    ]
    assert len(checks) == 12
    one["differing_bytes"] = sum(c["differing_bytes"] for c in checks)
    one["passed"] = one["passed"] and all(c["bit_eq"] and c["differing_bytes"] == 0 for c in checks)
    bench.save(run / "tier1.json", one)
    print("Tier 1", one["passed"], "differing bytes", one["differing_bytes"], flush=True)
    two = kernels.tier2(target, tok, scratch)
    baseline = bench.read(bench.ARCHIVE / "tier2.json")
    assert two["reference"] == baseline["reference"]
    comparisons = {}
    metrics = ("passed", "positions", "kl_mean", "rel_ppl_delta_pct", "large_margin_mismatches")
    for width, row in two["by_width"].items():
        ref = baseline["by_width"][width]
        assert row["positions"] == ref["positions"] == 622
        comparisons[width] = {
            arm: {k: item[k] for k in metrics} for arm, item in (("v3_mxfp8", ref), ("v3_nvfp4", row))
        }
    two.update(
        arm="v3_nvfp4",
        comparison=comparisons,
        baseline_source=str((bench.ARCHIVE / "tier2.json").relative_to(bench.ROOT)),
    )
    bench.save(run / "tier2.json", two)


def generation(run, stage):
    import quality_generation as protocol

    assert protocol.TARGET_REVISION == bench.TARGET
    # Preserve the historical evidence schema. The "v3" score column denotes this run's candidate.
    protocol.CANDIDATE = CANDIDATE
    if stage == "candidate_generation":
        with patch("quality_stack.load_v3", bench.load_stack):
            protocol.candidate(run)
    elif stage == "stock_generation":
        protocol.reference(run)
    else:
        protocol.summarize(run)
        path = run / "tier3.json"
        report = bench.read(path)
        report.update(arm="v3_nvfp4", score_columns={"v3": "v3_nvfp4", "stock": "stock mlx-vlm"})
        bench.save(path, report)


def capability(run):
    import quality_capability as protocol

    baselines = protocol.references()
    baselines["experiment_11_turbo_v3"] = bench.read(bench.ARCHIVE / "tier4.json")["capability"]
    assert baselines["experiment_11_turbo_v3"]["score"] == "22/22"
    with (
        patch("quality_stack.load_v3", bench.load_stack),
        patch.object(protocol, "references", return_value=baselines),
    ):
        protocol.main(run)
    full = bench.read(run / "tier4.json")
    rows = []
    with gzip.open(run / full["raw_generations"], "rt") as stream:
        for trial, (category, task, grade, args) in zip(
            map(json.loads, stream), protocol.cases(), strict=True
        ):
            assert trial["id"] == task.id
            answer = trial["answer"]
            passed, detail = grade(answer, *args) if answer else (False, "Empty visible answer")
            rows.append(dict(id=task.id, category=category, passed=bool(passed), detail=detail))
    assert len(rows) == 22
    visible = sum(r["passed"] for r in rows)
    bench.save(
        run / "tier4-visible.json",
        dict(
            arm="v3_nvfp4",
            score=f"{visible}/22",
            passed=visible == 22,
            tasks=rows,
            source=full["raw_generations"],
            field="answer",
        ),
    )
    full.update(
        arm="v3_nvfp4",
        visible_answer_passes=visible,
        visible_grading="tier4-visible.json",
        passed=full["capability"]["score"] == "22/22" and full["no_regressions"],
    )
    bench.save(run / "tier4.json", full)
    print("Visible answers", f"{visible}/22", flush=True)


def do_stage(run, stage):
    assert os.environ["MLX_DSPARK_INKLING_MXFP8_TO_NVFP4"] == "1"
    scratch = run / ".stock-logits"
    if stage in ("stock_logits", "stock_generation"):
        guard = StockImportGuard()
        assert not any(s.split(".")[0] == "mlx_dspark" for s in sys.modules)
        sys.meta_path.insert(0, guard)
        if stage == "stock_logits":
            import quality_kernels

            assert quality_kernels.TARGET_REVISION == bench.TARGET
            quality_kernels.stock_reference(scratch)
        else:
            generation(run, stage)
        assert not guard.attempts and not any(s.split(".")[0] == "mlx_dspark" for s in sys.modules)
        print(stage, "mlx_dspark imports: 0", flush=True)
    elif stage == "kernels":
        tier12(run, scratch)
    elif stage == "capability":
        capability(run)
    else:
        generation(run, stage)


def summarize(run, runtime):
    pair = bench.read(run / "paired_bench.json")
    one, two, three, four, visible = [
        bench.read(run / (name + ".json")) for name in ("tier1", "tier2", "tier3", "tier4", "tier4-visible")
    ]
    gates = dict(
        tier1=one["passed"],
        tier2=two["passed"],
        tier3a=three["tier3a"]["passed"],
        tier3b=three["tier3b"]["passed"],
        tier4_full=four["passed"],
        tier4_visible=visible["passed"],
    )
    assert [p["label"] for p in pair["passes"]] == list(bench.ORDER)
    assert [w["stage"] for w in runtime["workers"]] == [*bench.ORDER, *STAGES]
    assert all(w["returncode"] == 0 for w in runtime["workers"])
    assert all(a["end"] <= b["start"] for a, b in zip(runtime["workers"], runtime["workers"][1:]))
    direct = [r for p in pair["passes"] for r in p["rows"] if r["suite"] == "direct"]
    assert len(direct) == 26 and all(r["thinking_markers"] == 0 for r in direct)
    assert len(pair["greedy"]) == 17
    script_hashes = {}
    for path in (Path(bench.__file__), Path(__file__)):
        ast.parse(path.read_text(), filename=str(path))
        script_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    end_state = runtime["repo_end"]
    assert end_state["main_head"] == runtime["repo_start"]["main_head"]
    expected = {
        "?? bench/qa-harness/",
        "?? docs/voice-calibration.html",
        "?? experiments/12-nvfp4-and-chat-probes/",
    }
    assert set(end_state["main_status"].splitlines()) == expected
    total = sum(len(p["rows"]) for p in pair["passes"])
    summary = dict(
        arm="v3_nvfp4",
        benchmark_trials=total,
        direct_trials=len(direct),
        direct_thinking_markers=0,
        comparisons=pair["comparisons"],
        paired_trial_deltas=pair["paired_trial_deltas"],
        phases=pair["phases"],
        greedy=pair["greedy"],
        memory=pair["memory"],
        gates=gates,
        all_gates_passed=all(gates.values()),
        tier1_differing_bytes=one["differing_bytes"],
        tier2_by_width=two["comparison"],
        tier3a=three["tier3a"]["verdict"],
        tier3b={k: three["tier3b"][k] for k in ("delta_nll", "z_stat", "stock_mean_nll", "v3_mean_nll")},
        tier4_full=four["capability"]["score"],
        tier4_comparisons=four["comparisons"],
        tier4_visible=visible["score"],
        tier4_visible_failures=[r["id"] for r in visible["tasks"] if not r["passed"]],
        host_load_range=[
            min(s["load"][0] for s in runtime["host_checks"]),
            max(s["load"][0] for s in runtime["host_checks"]),
        ],
        ast_parse="PASS",
        script_sha256=script_hashes,
        repo_end=end_state,
    )
    bench.save(run / "summary.json", summary)
    print("AST PASS", *script_hashes, flush=True)
    print("Gates", gates, "overall", all(gates.values()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--worker", choices=STAGES)
    args = parser.parse_args()
    bench.check_interpreter()
    run = args.run.resolve(strict=True)
    if args.worker:
        do_stage(run, args.worker)
        return
    runtime = bench.read(run / "runtime.json")
    assert run.parent == bench.EXP / "runs" and (run / "paired_bench.json").is_file()
    assert [w["stage"] for w in runtime["workers"]] == list(bench.ORDER)
    assert not any(run.glob("tier*.json*"))
    bench.repository_state()
    try:
        # The temporary full-vocabulary logits are local to this run.
        scratch = run / ".stock-logits"
        scratch.mkdir()
        try:
            for stage in STAGES[:2]:
                bench.run_worker(run, Path(__file__).resolve(), stage, True, runtime)
        finally:
            rmtree(scratch)
        for stage in STAGES[2:]:
            bench.run_worker(run, Path(__file__).resolve(), stage, True, runtime)
        runtime["stock_import_guard"] = {"stock_logits": "passed", "stock_generation": "passed"}
    finally:
        runtime.update(end=bench.host(), repo_end=bench.repository_state())
        bench.save(run / "runtime.json", runtime)
    summarize(run, runtime)


if __name__ == "__main__":
    main()
