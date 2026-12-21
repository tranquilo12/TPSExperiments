"""Phase 1 U1.1 tests verifying zero-mlx host venv, layout, CLI, and results provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tps_suite.core.results import (
    REPO_ROOT,
    append_jsonl_atomic,
    build_results_bundle,
    collect_provenance,
    hash_directory,
    read_json,
    sha256_file,
    write_json_atomic,
)


def test_forbidden_modules_unimportable_in_host_venv() -> None:
    """Ensure mlx and scipy cannot even be imported inside ~/.local/share/tps-suite/venv."""
    for mod in ("mlx", "scipy"):
        with pytest.raises(ModuleNotFoundError):
            __import__(mod)


def test_expected_package_and_experiment_directories_exist() -> None:
    """Verify the suite skeleton and Qwen4 experiment directories (16-19) exist."""
    suite_root = REPO_ROOT / "bench" / "tps-suite"
    for rel in (
        "pyproject.toml",
        "tps_suite/__init__.py",
        "tps_suite/__main__.py",
        "tps_suite/core/__init__.py",
        "tps_suite/core/results.py",
        "tps_suite/adapters/__init__.py",
        "tps_suite/workers/__init__.py",
        "tps_suite/qwen4/__init__.py",
        "tps_suite/qwen4/kernels/__init__.py",
    ):
        assert (suite_root / rel).is_file(), f"Missing {rel}"

    for exp_dir in (
        "16-qwen4-baseline-and-tap",
        "17-qwen4-dflash2-chain",
        "18-qwen4-kernel-fusion",
        "19-qwen4-context-and-qa",
    ):
        assert (REPO_ROOT / "experiments" / exp_dir / "scripts").is_dir()
        assert (REPO_ROOT / "experiments" / exp_dir / "runs").is_dir()


def test_cli_help_runs_cleanly_without_mlx() -> None:
    """Verify python -m tps_suite --help succeeds lazily without extra imports."""
    proc = subprocess.run(
        [sys.executable, "-m", "tps_suite", "--help"],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "bench" / "tps-suite")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for cmd in ("audit", "figures", "guard", "publish", "qa", "roofline", "run"):
        assert cmd in proc.stdout


def test_atomic_json_jsonl_and_hash_directory(tmp_path: Path) -> None:
    """Verify atomic persistence, symlink handling, and deterministic directory hashing."""
    sample = {"b": 2, "a": 1}
    dest = write_json_atomic(tmp_path / "nested" / "out.json", sample)
    assert read_json(dest) == sample
    # Temp files should be cleaned up on success.
    assert [p.name for p in dest.parent.iterdir()] == ["out.json"]

    jpath = tmp_path / "events.jsonl"
    append_jsonl_atomic(jpath, {"step": 1, "tps": 102.4})
    append_jsonl_atomic(jpath, {"step": 2, "tps": 105.1})
    rows = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"step": 1, "tps": 102.4}, {"step": 2, "tps": 105.1}]

    d = tmp_path / "tree"
    (d / "sub").mkdir(parents=True)
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "ignored.pyc").write_bytes(b"pyc")
    (d / "sub" / "a.txt").write_text("hello", encoding="utf-8")
    (d / "link.txt").symlink_to("sub/a.txt")
    digest = hash_directory(d)
    assert set(digest) == {"link.txt", "sub/a.txt"}
    assert digest["sub/a.txt"] == sha256_file(d / "sub" / "a.txt")
    assert digest["link.txt"] == "symlink:sub/a.txt"


def test_provenance_and_results_bundle() -> None:
    """Verify immutable provenance capture and canonical results bundle validation."""
    prov = collect_provenance(
        experiment="16-qwen4-baseline-and-tap",
        model_digests={"target": "abc123"},
        prompt_manifest_sha256="def456",
        extra={"note": "unit-test"},
    )
    assert prov["experiment"] == "16-qwen4-baseline-and-tap"
    assert prov["repos"]["mlx_dspark"]["head"] == "2d35faeb607a22adb4bedada5f07b9528a9287de"
    assert prov["repos"]["mlx_dspark"]["clean"] is True
    assert prov["inputs"]["prompt_manifest_sha256"] == "def456"

    bundle = build_results_bundle(
        experiment="16-qwen4-baseline-and-tap",
        target_model="orcarouter/Qwen4-35B-A3B-abliterated-MLX",
        provenance=prov,
        baseline={"stock_m1_tps": 72.1},
        kept_stages=[],
        rejected_stages=[],
        tiers={"tier1": "PASS"},
        telemetry_summary={"coverage": 1.0},
        verdict="KEEP",
    )
    assert bundle["verdict"] == "KEEP"

    with pytest.raises(ValueError, match="verdict must be one of"):
        build_results_bundle(
            experiment="16-qwen4-baseline-and-tap",
            target_model="x",
            provenance=prov,
            baseline={},
            kept_stages=[],
            rejected_stages=[],
            tiers={},
            telemetry_summary={},
            verdict="BOGUS",
        )
