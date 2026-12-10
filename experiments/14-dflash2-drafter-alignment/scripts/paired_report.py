"""Verify the complete paired experiment and write the promotion decision."""

from collections import Counter
import json
from pathlib import Path
from statistics import median, fmean
import sys
from host import PLIST, digest, engine, health, save
from summarize import hardware as timed_hardware, pool
from integrity import inspect


def read(path):
    return json.loads(path.read_text())


def telemetry(run):
    result = {}
    for f in sorted(run.glob("*-hardware.jsonl")):
        phase = f.name.removesuffix("-hardware.jsonl")
        h = read(run / f"{phase}-host.json")
        rows = [json.loads(line) for line in f.read_text().splitlines() if line]
        assert (
            rows
            and h["restored"]["ready_backends"] == 1
            and h["config_end"] == h["config_start"] == digest(PLIST)
        )

        def stats(k):
            vals = [v[k] for v in rows]
            return dict(
                mean=fmean(vals), median=median(vals), min=min(vals), max=max(vals)
            )

        result[phase] = dict(
            samples=len(rows),
            seconds=h["end"] - h["start"],
            gpu_watts=stats("gpu_watts"),
            gpu_mhz=stats("gpu_freq_mhz"),
            thermal=dict(Counter(r["thermal_state"] for r in rows)),
            pressure=dict(Counter(r["memory_pressure"] for r in rows)),
            power_sources=sorted(set(p["pmset"].splitlines()[0] for p in h["power"])),
            battery_first=h["power"][0]["pmset"],
            battery_last=h["power"][-1]["pmset"],
        )
    return result


def finish(run):
    hardware = telemetry(run)
    result = {}
    prompt_level = []
    raw = {}
    timed_rows = []
    for target in ("base", "uncensored"):
        arms = {
            label: read(run / f"{label}-{target}.json")
            for label in ("A1", "B1", "B2", "A2")
        }
        assert all(d["complete"] and len(d["rows"]) == 60 for d in arms.values())
        assert all(
            d["settings"] == arms["A1"]["settings"]
            and d["prompts"] == arms["A1"]["prompts"]
            for d in arms.values()
        )
        times = {
            k: (
                min(r["wall_start"] for r in d["rows"]),
                max(r["wall_end"] for r in d["rows"]),
            )
            for k, d in arms.items()
        }
        assert all(times[a][1] <= times[b][0] for a, b in zip(arms, list(arms)[1:]))

        def pairing(d):
            return [
                (r["suite"], r["workload"], r["seed"], r["pass_index"])
                for r in d["rows"]
            ]

        assert all(pairing(d) == pairing(arms["A1"]) for d in arms.values())
        rows = [dict(r, arm=label) for label, d in arms.items() for r in d["rows"]]
        timed_rows.extend(rows)
        raw[target] = dict(
            arms={k: f"{k}-{target}.json" for k in arms}, intervals=times
        )
        cells = {}

        def compare(rs):
            a = pool([r for r in rs if r["arm"].startswith("A")])
            b = pool([r for r in rs if r["arm"].startswith("B")])
            assert a["requests"] == b["requests"]
            return dict(
                stock=a,
                aligned=b,
                throughput_change_pct=100 * (b["tok_s"] / a["tok_s"] - 1),
                arms={k: pool([r for r in rs if r["arm"] == k]) for k in arms},
            )

        for suite in ("anchor", "direct", "external", "code_math"):
            for temp in (0, 1):
                rs = [
                    r
                    for r in rows
                    if r["temperature"] == temp
                    and (
                        r["suite"] == suite
                        or (
                            suite == "code_math"
                            and r["suite"] == "anchor"
                            and r["workload"] != "chat_prose"
                        )
                    )
                ]
                cells[f"{suite}_T{temp}"] = compare(rs)
                if suite != "code_math":
                    for name in sorted({r["workload"] for r in rs}):
                        prompt_level.append(
                            dict(
                                target=target,
                                suite=suite,
                                temperature=temp,
                                name=name,
                                **compare([r for r in rs if r["workload"] == name]),
                            )
                        )
        result[target] = cells
    timing_phases = [name for name in hardware if name == "paired" or name.startswith("paired-resume")]
    hardware["timed_requests"] = timed_hardware(run, timing_phases, timed_rows)
    gates = {}
    for target, cells in result.items():
        gates[target] = {
            k: dict(
                change_pct=cells[k]["throughput_change_pct"],
                threshold_pct=threshold,
                passed=cells[k]["throughput_change_pct"] >= threshold,
            )
            for k, threshold in [
                (s + f"_T{t}", v)
                for s, v in (("direct", 10.0), ("anchor", -1.5))
                for t in (0, 1)
            ]
        }
    lossless = {k: read(run / f"greedy-{k}.json") for k in result}
    passed = all(g["passed"] for t in gates.values() for g in t.values()) and all(
        x["passed"] for x in lossless.values()
    )
    paired = dict(
        requests=480,
        ordered_arms=["A1", "B1", "B2", "A2"],
        token_budget=256,
        temperature_0_passes=2,
        temperature_1_seeds=[137, 999, 2025],
        pooling="Total generated tokens divided by total decode seconds. Each arm contains the same prompts, seeds and pass counts.",
        metric_cells=result,
        per_prompt=prompt_level,
        provenance=raw,
        gate=gates,
        greedy_integrity=lossless,
    )
    save(run / "paired_eval.json", paired)
    inspect(run, True)
    before = read(run / "run_input.json")
    archive = (run / "baseline_dual_target.json").resolve().parent
    files = {
        str(p.relative_to(archive)): [p.stat().st_size, p.stat().st_mtime_ns]
        for p in archive.rglob("*")
        if p.is_file()
    }
    assert before["archive_files"] == files and before["sha256"] == digest(
        archive / "baseline_dual_target.json"
    )
    parity = read(run / "parity_check.json")
    batch = read(run / "batch_parity.json")
    valid = read(run / "val_eval.json")
    cache = {k: read(run / f"teacher-{k}.json") for k in result}
    rows = [z for c in cache.values() for z in c["rows"]]
    rev = engine()
    live = health(18128)
    assert (
        live["ready_backends"] == 1
        and health(18129)["target"]
        == read(run / "teacher-host.json")["original"]["target"]
    )
    corpus = read(run / "corpus_manifest.json")
    save(
        run / "summary.json",
        dict(
            option_6a="PASS" if passed else "FAIL",
            promote=passed,
            gate_definition="Direct visible chat must gain at least 10 percent for both targets at both temperatures. The frozen four-workload anchor must retain at least 98.5 percent in all four cells. The three code and math workloads are also reported separately.",
            run=str(run),
            baseline_reference=before["stage1"],
            baseline_gap=before["gap"],
            locked_split=before["split"],
            archive_verified=True,
            runtime=rev,
            restored=live["ready_backends"],
            target_sha256=read(run / "target_files_verified.json"),
            parity=dict(
                anchors=len(parity["anchors"]),
                slots=sum(z["slots"] for z in parity["anchors"]),
                gradient_tensors=len(parity["max_gradient_norm_by_tensor"]),
                loss_before=parity["steps"][0]["loss"],
                loss_after=parity["final_loss"],
                merge=parity["merge"],
                batch=batch,
            ),
            corpus=dict(
                counts={k: v["counts"] for k, v in cache.items()},
                generated_tokens={
                    s: sum(r["generated"] for r in rows if r["row"]["split"] == s)
                    for s in ("train", "val")
                },
                length_range=[
                    min(r["generated"] for r in rows),
                    max(r["generated"] for r in rows),
                ],
                natural_with_thinking=sum(
                    r["thinking_seen"] and r["row"]["channel"] == "natural"
                    for r in rows
                ),
                natural_total=sum(r["row"]["channel"] == "natural" for r in rows),
                test_audit=corpus["heldout_audit"],
            ),
            validation=dict(
                best_step=valid["best_step"],
                evaluations=[
                    {k: v for k, v in e.items() if k != "rollouts"}
                    for e in valid["evaluations"]
                ],
            ),
            merge=read(run / "merge_best.json"),
            paired_metrics=result,
            gate=gates,
            greedy_integrity=lossless,
            telemetry=hardware,
            artifacts={
                k: str(run / k)
                for k in (
                    "parity_check.json",
                    "corpus_manifest.json",
                    "teacher_cache",
                    "train_log.jsonl",
                    "val_eval.json",
                    "aligned_dflash2",
                    "paired_eval.json",
                    "summary.json",
                )
            },
        ),
    )


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
