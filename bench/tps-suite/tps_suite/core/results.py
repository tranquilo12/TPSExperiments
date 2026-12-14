"""Atomic JSON/JSONL persistence, SHA-256 directory manifests, and run provenance."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[4]
MLX_DSPARK_ROOT = REPO_ROOT / "mlx-dspark"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file sequentially."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def hash_directory(root: Path | str, *, ignore_names: tuple[str, ...] = (".DS_Store", "__pycache__")) -> dict[str, str]:
    """Return a deterministic mapping of relative POSIX file paths to SHA-256 digests."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {base}")
    entries: dict[str, str] = {}
    for p in sorted(base.rglob("*")):
        if any(part in ignore_names or part.endswith(".pyc") for part in p.relative_to(base).parts):
            continue
        if p.is_file() and not p.is_symlink():
            entries[p.relative_to(base).as_posix()] = sha256_file(p)
        elif p.is_symlink():
            entries[p.relative_to(base).as_posix()] = f"symlink:{os.readlink(p)}"
    return entries


def write_json_atomic(path: Path | str, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON to ``path`` via a same-directory temp file and fsync."""
    return write_text_atomic(path, json.dumps(payload, indent=indent, sort_keys=True) + "\n")


def write_text_atomic(path: Path | str, serialized: str) -> Path:
    """Replace a complete report in one operation."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def append_jsonl_atomic(path: Path | str, record: Mapping[str, Any]) -> Path:
    """Append one compact JSON record to a JSONL file and flush to disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n"
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    return dest


def read_json(path: Path | str) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _git_state(repo_dir: Path) -> dict[str, Any]:
    """Inspect HEAD SHA and porcelain count for a git checkout without mutating it."""
    if not (repo_dir / ".git").exists():
        return {"exists": False, "path": str(repo_dir)}
    head = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    status = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty_lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    return {
        "exists": True,
        "path": str(repo_dir),
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "dirty_count": len(dirty_lines),
        "clean": len(dirty_lines) == 0 and status.returncode == 0,
    }


def collect_provenance(
    *,
    experiment: str,
    model_digests: Mapping[str, str] | None = None,
    prompt_manifest_sha256: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture immutable execution provenance across repos, Python env, and inputs."""
    prov: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": utc_now_iso(),
        "experiment": experiment,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "node": platform.node(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
        },
        "repos": {
            "tps_experiments": _git_state(REPO_ROOT),
            "mlx_dspark": _git_state(MLX_DSPARK_ROOT),
        },
        "inputs": {
            "model_digests": dict(model_digests or {}),
            "prompt_manifest_sha256": prompt_manifest_sha256,
        },
    }
    if extra:
        prov["extra"] = dict(extra)
    return prov


def build_results_bundle(
    *,
    experiment: str,
    target_model: str,
    provenance: Mapping[str, Any],
    baseline: Mapping[str, Any],
    kept_stages: Sequence[Mapping[str, Any]],
    rejected_stages: Sequence[Mapping[str, Any]],
    tiers: Mapping[str, Any],
    telemetry_summary: Mapping[str, Any],
    verdict: str,
) -> dict[str, Any]:
    """Assemble the single canonical ``results.json`` structure shared with Phase 3."""
    valid_verdicts = {"KEEP", "REJECT", "NO-GO"}
    if verdict not in valid_verdicts:
        raise ValueError(f"verdict must be one of {sorted(valid_verdicts)}, got {verdict!r}")
    return {
        "schema_version": 1,
        "experiment": experiment,
        "target_model": target_model,
        "verdict": verdict,
        "provenance": dict(provenance),
        "baseline": dict(baseline),
        "kept_stages": [dict(s) for s in kept_stages],
        "rejected_stages": [dict(s) for s in rejected_stages],
        "tiers": dict(tiers),
        "telemetry_summary": dict(telemetry_summary),
    }
