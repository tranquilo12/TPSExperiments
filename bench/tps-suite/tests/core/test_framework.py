"""Host regressions for the Qwen measurement and reporting protocol."""

from __future__ import annotations

import copy
import sys

import pytest

from tps_suite.core import results, runner

ROOT = results.REPO_ROOT
E17 = ROOT / "experiments/17-qwen4-dflash2-chain"
sys.path.insert(0, str(E17 / "scripts"))
import run_exp17 as exp  # noqa: E402


def sample(key, mode, seed, *, fr=False):
    a = exp.arm_spec("stock-m1", stock=True)
    b = exp.arm_spec(
        "bf16-frspec-m6" if fr else "bf16-m6", stock=False, drafter="bf16", m=6, frspec=fr
    )

    def slot(name):
        rate = 50.0 if name.startswith("A") else 75.0
        return dict(
            tps=rate,
            decode_tps=rate,
            e2e_tps=25.0,
            decode_s=3 / rate,
            prefix_reused=True,
            trial_telemetry=dict(valid=True, sample_coverage=1.0, gpu_freq_mhz_mean=1200),
            ttft_ms=1000 * (4 / 25 - 3 / rate),
            emitted_tokens=4,
            token_ids=[3, 4, 5, 248046],
            rounds=[dict(m=1, emitted_tokens=1, accept_len=0, draft_ms=0.0, verify_ms=2.0)] * 3,
        )

    return dict(
        workload=key,
        mode=mode,
        seed=seed,
        arm_a=a,
        arm_b=b,
        stage_pair=[a["label"], b["label"]],
        precision="bf16",
        frspec=fr,
        m=6,
        tap="A",
        drift_pct=0.0,
        b_drift_pct=0.0,
        attempts=1,
        token_limit=1024 if key == "math_reasoning-512" else 256,
        sampling=list(next(m for m in exp.full_modes() if m[0] == mode and m[-1] == seed)),
        telemetry=dict(valid=True, sample_coverage=0.99, invalid_reasons=[]),
        runs={slotname: slot(slotname) for slotname, _ in runner.ABBA},
    )


def matrix():
    return [
        sample(key, mode, seed)
        for key in (*exp.PRIMARY_WORKLOADS, exp.CHAT_WORKLOAD)
        for mode, _, _, _, seed in exp.full_modes()
    ]


@pytest.mark.parametrize(
    "fault",
    ["duplicates", "partial", "mixed", "slot", "telemetry", "coverage", "drift", "relabel", "nan"],
)
def test_invalid_pairs_cannot_promote(fault):
    rows = matrix()
    row = rows[1]
    if fault == "duplicates":
        rows[2] = row
    if fault == "partial":
        rows.pop()
    if fault == "mixed":
        rows[1] = sample(row["workload"], "primary", 42, fr=True)
    if fault == "slot":
        del row["runs"]["A1"]
    if fault == "telemetry":
        row["telemetry"]["valid"] = False
    if fault == "coverage":
        row["telemetry"]["sample_coverage"] = 0.6
    if fault == "drift":
        row["runs"]["A2"]["decode_tps"] = 60.0
    if fault == "relabel":
        row["frspec"] = True
    if fault == "nan":
        row["runs"]["B2"]["decode_tps"] = float("nan")
    with pytest.raises(ValueError):
        exp.summarize_paired_rows(rows)


def test_no_missing_telemetry():
    assert not exp.summarize_block_telemetry([matrix()[1], {}])["valid"]


def test_missing_stage_cannot_use_a_different_winner():
    with pytest.raises(ValueError):
        exp.route([], {}, {}, 0, ("bf16", True))


def test_valid_direct_comparison():
    result = exp.summarize_paired_rows(matrix())
    assert result["primary"]["n"] == 20
    assert result["per_workload"][exp.CHAT_WORKLOAD]["n"] == 5
    assert result["promotes_plus3pct"] is True
    assert result["primary"]["geo_mean_ratio"] == pytest.approx(1.5)


def test_candidate_drift_repeats_whole_pair_outside_the_sampler():
    flags = []

    class Sampler:
        def __enter__(self):
            flags.append(True)
            return self

        def __exit__(self, *args):
            flags.pop()

        def summary(self):
            return {"valid": True}

    rates = iter([50, 53, 50, 50])
    events = []

    def save(data):
        assert not flags
        events.append(data)

    result = runner.run_block(
        lambda t: {"tps": 40},
        lambda t: {"tps": next(rates)},
        shape="chat",
        seed=42,
        temperature=1,
        sampler_factory=Sampler,
        on_record=save,
    )
    assert len(events) == 10
    assert result["attempts"][0]["b_drift_pct"] == pytest.approx(6)
    assert not result["attempts"][0]["valid"]
    assert result["valid"]


def test_checkpoint_contract_and_input_filter():
    from tps_suite.core import comparison

    contract = comparison.contract()
    comparison.check_contract({"contract": contract}, comparison.contract())
    for field in ("files", "token_limits", "sampling", "checkpoints"):
        altered = copy.deepcopy(contract)
        del altered[field]
        with pytest.raises(ValueError):
            comparison.check_contract({"contract": altered}, contract)
    with pytest.raises(ValueError):
        comparison.check_contract({"contract": contract}, comparison.contract(128))
    doc, _ = exp.inputs()
    assert set(comparison.prompts(doc["workloads"])) == set(comparison.WORKLOADS)
    with pytest.raises(ValueError):
        comparison.prompts(doc["workloads"][1:])


def test_different_selected_arm_is_never_certified():
    with pytest.raises(ValueError, match="differs"):
        exp.verify_part2(
            dict(telemetry={"valid": True}, winner_variant=["bf16", True], certified_rows=matrix()),
            6,
            "A",
        )


def test_sliced_telemetry():
    class Sampler:
        interval_s = 0.5

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.records = [
                dict(
                    t_mono=i / 2,
                    dt_s=0.5,
                    gpu_freq_mhz=800 if i % 2 == 0 else 1200,
                    thermal_state="nominal",
                    memory_pressure="normal",
                )
                for i in range(1, 9)
            ]

        def summary(self):
            return dict(valid=True, gpu_freq_mhz_mean=1000)

    offsets = iter(range(4))

    def arm(t):
        start = next(offsets)
        return dict(tps=42, start_uptime_s=start, end_uptime_s=start + 0.5)

    events = []
    r = runner.run_block(
        arm,
        arm,
        shape="s",
        temperature=0,
        seed=42,
        sampler_factory=Sampler,
        on_record=events.append,
    )
    assert r["valid"]
    assert all(e["result"]["trial_telemetry"]["gpu_freq_mhz_mean"] == 1200 for e in events[:4])


def test_plot_schedule_and_boundaries(tmp_path):
    from tps_suite.core import progress

    rows = matrix()
    for n in (1, 4, 5, 6, 35):
        data = progress.publish(tmp_path / "paired", rows[:n], source="<test>")
        assert (tmp_path / f"paired.{n:03}.html").exists() == (n % 5 == 0)
        assert data["blocks"] == n
        assert (data["statistics"] is not None) == (n == 35)
        assert "token_ids" not in (tmp_path / "paired.latest.json").read_text()
        assert "&lt;test&gt;" in (tmp_path / "paired.latest.html").read_text()
    assert progress.visible_counts([7, 3, 248069, 4, 248046], reasoning=True) == (1, 2)
    assert progress.visible_counts([7, 3], reasoning=True) == (0, 2)
    assert progress.visible_counts([7, 248068, 8, 248069, 4, 248046], reasoning=False) == (2, 1)
    assert data["workloads"]["math_reasoning-512"]["B"]["visible_completions"] == 0
    assert data["workloads"]["chat_prose-512"]["B"]["visible_completions"] == 10


@pytest.mark.parametrize(
    "fault", ["missing_clock", "token_limit", "sample", "b_drift", "invalid_time", "early_end"]
)
def test_inconsistent_trial_metadata(fault):
    row = matrix()[1]
    if fault == "missing_clock":
        del row["runs"]["B2"]["trial_telemetry"]
    if fault == "token_limit":
        row["token_limit"] = 2
    if fault == "sample":
        row["sampling"] = ["primary", 1, 0.9, 5, 42]
    if fault == "b_drift":
        row["b_drift_pct"] = 4
    if fault == "invalid_time":
        row["runs"]["A1"]["e2e_tps"] = 999
    if fault == "early_end":
        row["runs"]["B1"]["token_ids"][-1] = 100
    from tps_suite.core import comparison

    with pytest.raises(ValueError):
        comparison.validate([row], complete=False)


sys.path.insert(0, str(ROOT / "experiments/18-qwen4-kernel-fusion/scripts"))
import run_exp18 as next_run  # noqa: E402


@pytest.mark.parametrize("stage", ["turbo", "confirm"])
def test_full_measurement_rehearsal(stage, tmp_path, monkeypatch):
    """Exercise real scheduling, per-slot collection, persistence and plots with a fake RPC."""
    from tps_suite.core import comparison

    class Sampler:
        interval_s = 0.5

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.records = [
                dict(
                    t_mono=0.5,
                    dt_s=0.5,
                    gpu_freq_mhz=1200,
                    thermal_state="nominal",
                    memory_pressure="normal",
                )
            ]

        def summary(self):
            return dict(valid=True, sample_coverage=1.0, invalid_reasons=[])

    class Worker:
        count = 0

        def generate(self, **opts):
            assert opts["reuse_prefix"]
            self.count += 1
            speed = 75 if opts["turbo"] or opts["frspec"] else 50
            t = sample("short_code-512", "primary", 42)["runs"]["B1" if speed == 75 else "A1"]
            return dict(t, start_uptime_s=0.0, end_uptime_s=0.5)

    monkeypatch.setattr(exp.telemetry, "TelemetrySampler", Sampler)
    monkeypatch.setattr(exp.time, "sleep", lambda *_: None)
    monkeypatch.setattr(exp.gpu_guard, "repo_violations", lambda *args: [])
    doc, _ = exp.inputs()
    worker = Worker()
    next_run.collect(
        tmp_path,
        stage,
        worker,
        comparison.prompts(doc["workloads"]),
        exp.progress_log(tmp_path / "run.json", 18),
        comparison.contract(),
    )
    result = results.read_json(tmp_path / "comparison.json")
    assert (
        result["meets_timing_threshold"] and not result["speed_screen"] and not result["promotable"]
    )
    assert result["arm_b"]["turbo"] == (stage == "turbo")
    assert len(list(tmp_path.glob("block-*.json"))) == 35
    assert len(list(tmp_path.glob("control-*.json"))) == 5
    assert len(list(tmp_path.glob("paired.???.html"))) == 7
    assert result["statistics"]["primary"]["n"] == 20
    assert worker.count > 160


def test_no_gpu_by_default(monkeypatch):
    monkeypatch.setattr(next_run, "preflight", lambda: None)
    monkeypatch.setattr(exp.gpu_guard, "check_only", lambda *args: {"exit_code": 0})
    monkeypatch.setattr(exp.gpu_guard, "run_guarded", lambda *args: pytest.fail("GPU launch"))
    assert next_run.main([]) == 0


def test_failed_parity_stops_before_benchmark(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from tps_suite.core import comparison

    results.write_json_atomic(tmp_path / "contract.json", comparison.contract())
    monkeypatch.setattr(next_run, "preflight", lambda: ("test", {}))
    monkeypatch.setattr(
        next_run.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1)
    )
    monkeypatch.setattr(exp, "Qwen4MLXWorker", lambda: pytest.fail("worker launch"))
    with pytest.raises(RuntimeError, match="gate failed"):
        next_run.guarded_stage(SimpleNamespace(out=tmp_path, stage="turbo"))
    assert not results.read_json(tmp_path / "parity.json")["passed"]
    assert not (tmp_path / "comparison.json").exists()


@pytest.mark.parametrize("fault", ["different-arm", "different-seed", "different-limit"])
def test_reject_incorrect_control_before_persistence(tmp_path, monkeypatch, fault):
    from tps_suite.core import comparison

    def wrong_control(worker, a, b, prompt, mode, temp, p, k, seed, *args, **kwargs):
        trial = sample(exp.workload_key(prompt), mode, 137 if fault == "different-seed" else seed)
        if fault != "different-arm":
            trial.update(
                arm_b=b, stage_pair=[a["label"], b["label"]], precision=b["drafter"], m=b["m"]
            )
        if fault == "different-limit":
            trial["token_limit"] = 128
        return trial

    def fail_if_saved(*args, **kwargs):
        pytest.fail("Incorrect A/A control reached the progress log")

    monkeypatch.setattr(exp, "measure", wrong_control)
    doc, _ = exp.inputs()
    with pytest.raises(ValueError):
        next_run.collect(
            tmp_path,
            "confirm",
            None,
            comparison.prompts(doc["workloads"]),
            fail_if_saved,
            comparison.contract(),
        )
    assert not list(tmp_path.iterdir())


def test_interrupted_block_keeps_the_last_plot(tmp_path, monkeypatch):
    from tps_suite.core import comparison

    doc, _ = exp.inputs()
    prompts = comparison.prompts(doc["workloads"])

    def interrupt(worker, a, b, row, mode, t, p, k, seed, *args, **kwargs):
        if mode == "primary":
            raise RuntimeError("stop")
        item = sample(exp.workload_key(row), mode, seed, fr=True)
        item.update(
            arm_a=a,
            arm_b=b,
            stage_pair=[a["label"], b["label"]],
            precision=b["drafter"],
            m=b["m"],
            frspec=b["frspec"],
        )
        return item

    controls = 0

    def handle_control(worker, a, b, *args, **kwargs):
        nonlocal controls
        if not controls:
            controls += 1
            control = sample("short_code-512", "primary", 42)
            control.update(
                arm_b=b, stage_pair=[a["label"], b["label"]], precision=b["drafter"], m=b["m"]
            )
            return control
        return interrupt(worker, a, b, *args, **kwargs)

    monkeypatch.setattr(exp, "measure", handle_control)
    with pytest.raises(RuntimeError, match="stop"):
        next_run.collect(
            tmp_path,
            "confirm",
            None,
            prompts,
            exp.progress_log(tmp_path / "run.json", 18),
            comparison.contract(),
        )
    assert results.read_json(tmp_path / "paired.latest.json")["blocks"] == 1
    assert not (tmp_path / "comparison.json").exists()


def test_original_source_stays_immutable_on_rescore(tmp_path):
    from types import SimpleNamespace

    data = matrix()
    g1 = results.write_json_atomic(tmp_path / "g1.json", {})
    s = dict(
        provenance={"extra": {"exp16_sha256": results.sha256_file(g1)}},
        telemetry={"valid": True},
        winner_variant=["bf16", True],
        blocks=data,
        ab_frspec_rows=data,
        m_star=6,
        winner_tap="A",
    )
    path = results.write_json_atomic(tmp_path / "source.json", s)
    before = path.read_bytes()
    exp._run_rescore(SimpleNamespace(out=path, exp16=g1))
    report = results.read_json(tmp_path / "source.rescore.json")
    assert not report["direct_match"] and not report["promotable"]
    assert report["route"] == "repeat-direct-comparison"
    assert path.read_bytes() == before


def test_replay_uses_the_original_slot_values(tmp_path):
    if not next_run.ARCHIVE.exists():
        pytest.skip("Archived benchmark is local")
    next_run.replay(tmp_path)
    audit = results.read_json(tmp_path / "replay.json")
    assert audit["direct_match"] is False and audit["promotable"] is False
    assert audit["measured_variant"] == ["bf16", False]
    assert audit["selected_variant"] == ["bf16", True]
    for key, entry in audit["comparisons"].items():
        assert entry["statistics"]["primary"]["n"] == 20
        assert len(list(tmp_path.glob(key + ".???.html"))) == 7
    report = results.read_json(tmp_path / "blocks.latest.json")
    assert report["statistics"]["primary"]["b_pooled_decode_tps"] == pytest.approx(73.82557174)
    assert report["workloads"]["math_reasoning-512"]["B"]["visible_tokens"] == 0
    assert report["max_drift_b"] > 2


@pytest.mark.parametrize("kind", ["skipped", "failure", "error", "missing", "passed"])
def test_parity_receipt_requires_all_cases(monkeypatch, tmp_path, kind):
    from types import SimpleNamespace
    from xml.etree import ElementTree

    def run(cmd, **kwargs):
        assert "not test_turbo_microbenchmark_report" in cmd
        tests = ElementTree.Element("testsuite")
        names = [
            "test_generate_spec_and_prefix_reuse_bit_exact",
            "test_frspec_shortlist_parity",
            "test_6bit_dequant_and_moe_union_parity",
            "test_hc_and_qmm8_parity",
            "test_gdn_qsa_and_drafter_parity",
            "test_turbo_40layer_parity_rollback_and_neg_controls",
        ]
        if kind == "missing":
            names.pop()
        for name in names:
            case = ElementTree.SubElement(tests, "testcase", name=name)
        if kind in ("skipped", "failure", "error"):
            ElementTree.SubElement(case, kind)
        ElementTree.ElementTree(tests).write(tmp_path / "parity.xml")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(next_run.subprocess, "run", run)
    if kind == "passed":
        next_run.entry_tests(tmp_path, "turbo")
    else:
        with pytest.raises(RuntimeError, match="gate failed"):
            next_run.entry_tests(tmp_path, "turbo")
    assert results.read_json(tmp_path / "parity.json")["passed"] == (kind == "passed")


def test_failed_final_guard_prevents_usable_measurement(tmp_path, monkeypatch):
    def reject(cmd, cfg, deps):
        assert cmd[2] == "confirm"
        results.write_json_atomic(
            tmp_path / "comparison.json", {"speed_screen": True, "promotable": False}
        )
        return dict(ok=False, exit_code=4, server_restored=False, violations=["restore failed"])

    monkeypatch.setattr(exp.gpu_guard, "run_guarded", reject)
    with pytest.raises(RuntimeError, match="Discard timings"):
        next_run.launch("confirm", tmp_path)
    assert not results.read_json(tmp_path / "guard.json")["ok"]
    assert not results.read_json(tmp_path / "comparison.json")["speed_screen"]
