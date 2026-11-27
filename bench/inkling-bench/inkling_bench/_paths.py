"""Resolve bifurcated experiment artifacts under TPSExperiments/experiments/*/runs/."""

from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
TPS_ROOT = BENCH_ROOT.parents[1]
EXPERIMENTS_ROOT = TPS_ROOT / "experiments"


def find_artifact(filename: str) -> Path:
    """Locate an archived baseline/reference artifact across bifurcated experiment runs."""
    legacy = BENCH_ROOT / "baselines" / filename
    if legacy.exists():
        return legacy
    if EXPERIMENTS_ROOT.exists():
        for run_dir in sorted(EXPERIMENTS_ROOT.glob("*/runs")):
            cand = run_dir / filename
            if cand.exists():
                return cand
    return legacy
