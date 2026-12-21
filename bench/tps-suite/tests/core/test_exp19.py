"""Host-venv unit tests for Experiment 19 prefill hygiene, McNemar/bootstrap stats, and stripping."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from tps_suite.core.results import REPO_ROOT

SPEC_LOOP_PATH = REPO_ROOT / "bench/tps-suite/tps_suite/qwen4/spec_loop.py"
EXP19_SCRIPT = REPO_ROOT / "experiments/19-qwen4-context-and-qa/scripts/run_exp19.py"


def _load_exp19():
    spec = importlib.util.spec_from_file_location("run_exp19_mod", EXP19_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_configure_prefill_cache():
    tree = ast.parse(SPEC_LOOP_PATH.read_text(encoding="utf-8"), filename=str(SPEC_LOOP_PATH))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "configure_prefill_cache"
    )
    ns: dict[str, object] = {}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(SPEC_LOOP_PATH), "exec"), ns)
    return ns["configure_prefill_cache"]


def test_configure_prefill_cache_steps() -> None:
    configure = _load_configure_prefill_cache()
    qsa = SimpleNamespace(caches=[SimpleNamespace(step=256), SimpleNamespace(step=256)])
    gdn = SimpleNamespace(cache=[None, None])
    cache = [gdn, qsa]
    configure(cache, 1024)
    assert [c.step for c in qsa.caches] == [256, 256]
    configure(cache, 2048)
    assert [c.step for c in qsa.caches] == [4096, 4096]
    big = SimpleNamespace(caches=[SimpleNamespace(step=8192), SimpleNamespace(step=1024)])
    configure([big], 16384)
    assert [c.step for c in big.caches] == [8192, 4096]


def test_tail_2047_slice_boundaries() -> None:
    tap_keep = 2047
    for total in (445, 2048, 3000, 4096, 16384, 32768):
        tail_start = max(0, total - tap_keep)
        kept = []
        for i in range(0, total, 2048):
            chunk_end = min(i + 2048, total)
            if chunk_end <= tail_start:
                continue
            keep_from = max(0, tail_start - i)
            kept.extend(range(i + keep_from, chunk_end))
        expected = list(range(max(0, total - tap_keep), total))
        assert kept == expected, (total, len(kept), len(expected))


def test_exact_mcnemar_analytical() -> None:
    mod = _load_exp19()
    same = mod.exact_mcnemar([True, False, True], [True, False, True])
    assert same["discordant"] == 0 and same["p_two_sided"] == 1.0 and same["p_degrade_one_sided"] == 1.0
    # a_only=4, b_only=0 -> p_deg = 1/16, p_two = 2/16 = 0.125
    deg = mod.exact_mcnemar([True, True, True, True, False], [False, False, False, False, False])
    assert deg["a_only"] == 4 and deg["b_only"] == 0
    assert math.isclose(deg["p_degrade_one_sided"], 1.0 / 16.0)
    assert math.isclose(deg["p_two_sided"], 2.0 / 16.0)
    # a_only=1, b_only=3 -> p_deg = (C(4,1)+C(4,2)+C(4,3)+C(4,4))/16 = 15/16
    gain = mod.exact_mcnemar([True, False, False, False], [False, True, True, True])
    assert gain["a_only"] == 1 and gain["b_only"] == 3
    assert math.isclose(gain["p_degrade_one_sided"], 15.0 / 16.0)


def test_paired_bootstrap_deterministic() -> None:
    mod = _load_exp19()
    a = [True] * 20 + [False] * 16
    b = [True] * 21 + [False] * 15
    r1 = mod.paired_bootstrap_pass_delta(a, b, n_boot=2000, seed=123)
    r2 = mod.paired_bootstrap_pass_delta(a, b, n_boot=2000, seed=123)
    assert r1 == r2
    assert r1["delta"] > 0 and r1["ci95_low"] <= r1["delta"] <= r1["ci95_high"]


def test_strip_qwen4_thinking_handles_preopened_tag() -> None:
    mod = _load_exp19()
    vis, thk = mod.strip_qwen4_thinking("step 1\n</think>\n\\boxed{42}", prompt_opened_think=True)
    assert vis == "\\boxed{42}" and "step 1" in thk
    vis_trunc, thk_trunc = mod.strip_qwen4_thinking("still thinking", prompt_opened_think=True)
    assert vis_trunc == "" and "still thinking" in thk_trunc
    vis_off, thk_off = mod.strip_qwen4_thinking("FINAL_ANSWER: 4", prompt_opened_think=False)
    assert vis_off == "FINAL_ANSWER: 4" and thk_off == ""


def test_run_exp19_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(EXP19_SCRIPT), "--help"],
        env={"PYTHONPATH": str(REPO_ROOT / "bench/tps-suite")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for stage in ("check", "ablations", "scaling", "champion", "quality", "raw_probe", "summary"):
        assert stage in proc.stdout


def test_timed_call_uses_context_manager() -> None:
    mod = _load_exp19()
    events: list[str] = []

    class FakeSampler:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("exit")
            return False

        def summary(self):
            events.append("summary")
            return {"valid": True}

    orig = mod.telemetry.TelemetrySampler
    mod.telemetry.TelemetrySampler = FakeSampler
    try:
        out, hw = mod._timed_call(lambda: 42)
    finally:
        mod.telemetry.TelemetrySampler = orig
    assert out == 42
    assert hw == {"valid": True}
    assert events == ["enter", "exit", "summary"]


def test_measure_block_retry_cooldown_only_on_nonfinal_failed_attempt() -> None:
    mod = _load_exp19()
    sleeps: list[float] = []

    class FakeWorker:
        def generate(self, **kwargs):
            return {"decode_tps": 100.0}

    def fake_run_block(arm_a, arm_b, *, max_attempts, on_record, **kwargs):
        attempts = [
            {"attempt": 1, "valid": False, "reasons": ["drift"], "telemetry": {}},
            {"attempt": 2, "valid": False, "reasons": ["drift"], "telemetry": {}},
            {"attempt": 3, "valid": True, "reasons": [], "telemetry": {"gpu_freq_mhz_mean": 1200.0}},
        ]
        for a in attempts:
            on_record({"block_attempt": a})
        return {
            "valid": True,
            "attempts": attempts,
            "drift_pct": 0.5,
            "b_drift_pct": 0.4,
        }

    def fake_run_block_exhausted(arm_a, arm_b, *, max_attempts, on_record, **kwargs):
        attempts = [
            {"attempt": 1, "valid": False, "reasons": ["drift"], "telemetry": {}},
            {"attempt": 2, "valid": False, "reasons": ["drift"], "telemetry": {}},
        ]
        for a in attempts:
            on_record({"block_attempt": a})
        return {"valid": False, "attempts": attempts}

    orig_rv = mod.gpu_guard.repo_violations
    orig_rb = mod.runner.run_block
    orig_sleep = mod.time.sleep
    orig_budget = mod.comparison.budget
    mod.gpu_guard.repo_violations = lambda *a, **k: []
    mod.runner.run_block = fake_run_block
    mod.time.sleep = lambda s: sleeps.append(s)
    mod.comparison.budget = lambda wk, mt: 256
    try:
        row = {"name": "short_code", "target_context": 512, "token_ids": [1, 2, 3]}
        mod.measure_block(
            FakeWorker(),
            mod.champion_spec("bf16"),
            mod.champion_spec("8bit"),
            row,
            "greedy",
            0.0,
            1.0,
            0,
            42,
            set(),
            max_attempts=3,
            retry_cooldown_s=20.0,
        )
        assert sleeps == [20.0, 20.0]

        sleeps.clear()
        mod.runner.run_block = fake_run_block_exhausted
        try:
            mod.measure_block(
                FakeWorker(),
                mod.champion_spec("bf16"),
                mod.champion_spec("8bit"),
                row,
                "greedy",
                0.0,
                1.0,
                0,
                42,
                set(),
                max_attempts=2,
                retry_cooldown_s=20.0,
            )
            raise AssertionError("Expected RuntimeError on invalid block")
        except RuntimeError:
            pass
        assert sleeps == [20.0]
    finally:
        mod.gpu_guard.repo_violations = orig_rv
        mod.runner.run_block = orig_rb
        mod.time.sleep = orig_sleep
        mod.comparison.budget = orig_budget


def test_html_renderers_smoke() -> None:
    mod = _load_exp19()
    probe_stat = {"n": 9, "geo_mean_ratio": 1.012, "ci95_low": 0.99, "ci95_high": 1.04}
    abl_doc = {
        "run_name": "smoke-abl",
        "champion": mod.champion_spec("bf16", dcut=False),
        "drafter_probe": {
            "arm_a": mod.champion_spec("bf16"),
            "arm_b": mod.champion_spec("8bit"),
            "verdict": "REJECT 8bit",
            "summary": {
                "all": probe_stat,
                "per_workload": {
                    "short_code-512": {**probe_stat, "a_mean_decode_tps": 105.0, "b_mean_decode_tps": 99.0}
                },
                "a_pooled_decode_tps": 95.0,
                "b_pooled_decode_tps": 93.0,
            },
        },
        "dcut_probe": {
            "arm_a": mod.champion_spec("bf16", dcut=False),
            "arm_b": mod.champion_spec("bf16", dcut=True),
            "verdict": "REJECT dcut",
            "summary": {
                "all": probe_stat,
                "per_workload": {
                    "long_code-4096": {**probe_stat, "a_mean_decode_tps": 88.0, "b_mean_decode_tps": 89.0}
                },
                "a_pooled_decode_tps": 88.0,
                "b_pooled_decode_tps": 89.0,
            },
        },
    }
    abl_html = mod.render_ablations_html(abl_doc)
    assert "turbo-bf16-frspec-m6" in abl_html and "REJECT 8bit" in abl_html and "1.012×" in abl_html

    scl_rows = []
    for c in mod.SCALING_CONTEXTS:
        scl_rows.append(
            {
                "context": c,
                "mode": "primary",
                "seed": 42,
                "stock": {"decode_tps": 42.0, "ttft_ms": 1000.0},
                "champion": {
                    "decode_tps": 90.0,
                    "ttft_ms": 800.0,
                    "gpu_in_use_gb_max": 44.0,
                    "mean_emitted_per_round": 3.5,
                },
            }
        )
    scl_doc = {
        "run_name": "smoke-scl",
        "champion": mod.champion_spec("bf16"),
        "hygiene_ab": [
            {
                "context": 16384,
                "legacy_ttft_ms": 15000.0,
                "hygiene_ttft_ms": 12000.0,
                "ttft_speedup": 1.25,
                "legacy_peak_gb": 48.0,
                "hygiene_peak_gb": 45.0,
            }
        ],
        "scaling": scl_rows,
    }
    scl_html = mod.render_scaling_html(scl_doc)
    assert "32K" in scl_html and "1.250×" in scl_html and "<svg" in scl_html

    bs = {"n": 36, "a_pass_count": 28, "b_pass_count": 28, "delta_pp": 0.0}
    mc = {"p_two_sided": 1.0}
    qty_doc = {
        "run_name": "smoke-qty",
        "champion": mod.champion_spec("bf16"),
        "all_tiers_passed": True,
        "tier1": {"passed": True, "tests": ["t1"] * 42},
        "tier2": {"passed": True, "pooled_rel_ppl_delta_pct": 0.1, "pooled_excess_kl": 0.001},
        "tier3": {
            "passed": True,
            "paired_excess_nll": {"primary": {"ci_high": 0.01}},
            "max_greedy_margin": 0.125,
        },
        "tier4": {
            "passed": True,
            "overall": {"bootstrap": bs, "mcnemar": mc},
            "by_category": {"coding": {"bootstrap": {**bs, "n": 8}, "mcnemar": mc}},
            "visible_math": {
                "stock": {"closed_think": True},
                "champion": {"closed_think": True},
                "answers_match": True,
            },
        },
    }
    qty_html = mod.render_quality_html(qty_doc)
    assert "42 tests" in qty_html and "PASS" in qty_html and "coding" in qty_html


def test_slice_prefill_prompt_preserves_suffix() -> None:
    mod = _load_exp19()
    tokens = list(range(2048))
    sliced = mod._slice_prefill_prompt(tokens, 512)
    assert len(sliced) == 512
    assert sliced[: 512 - 77] == tokens[: 512 - 77]
    assert sliced[-77:] == tokens[-77:]
    assert mod._slice_prefill_prompt(tokens, 2048) == tokens


def test_render_raw_probe_html_smoke() -> None:
    mod = _load_exp19()
    ex = {"n": 5, "mean": 0.012, "ci_low": -0.04, "ci_high": 0.06}
    doc = {
        "run_name": "smoke-raw",
        "champion": mod.champion_spec("bf16"),
        "overall": {"n": 25, "mean": 0.01, "ci_low": -0.03, "ci_high": 0.045},
        "a_mean_nll": 0.42,
        "b_mean_nll": 0.43,
        "a_mean_tps": 43.0,
        "b_mean_tps": 90.0,
        "raw_null_consistent": True,
        "raw_non_inferior": True,
        "per_workload": {
            "short_code-512": {
                "a_mean_nll": 0.42,
                "b_mean_nll": 0.43,
                "excess_nll": ex,
                "a_mean_tps": 43.0,
                "b_mean_tps": 90.0,
            }
        },
    }
    raw_html = mod.render_raw_probe_html(doc)
    assert "PASS · non-inferior" in raw_html and "short_code-512" in raw_html and "+0.0450" in raw_html
