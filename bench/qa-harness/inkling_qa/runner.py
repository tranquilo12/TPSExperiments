"""Orchestrator for sequential, isolated multi-arm QA evaluation runs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from .arms import ArmSpec, check_arm_availability, resolve_arm_list
from .datasets_loader import DEFAULT_MANIFEST_DIR, HARNESS_ROOT, prepare_manifest


def _cmd_out(args: list[str]) -> str:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def check_live_mlx_ports(ports: tuple[int, ...] = (18128, 18129, 18130)) -> list[int]:
    """Detect active local MLX servers that may contend for GPU/unified memory."""
    active: list[int] = []
    for port in ports:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.6) as r:
                if r.status == 200:
                    active.append(port)
        except Exception:
            continue
    return active


def check_host_state() -> dict[str, Any]:
    """Capture host load, swap, power, git provenance, and live server contention."""
    la1, la5, la15 = os.getloadavg()
    batt = _cmd_out(["pmset", "-g", "batt"]).splitlines()
    mem_free = ""
    for line in _cmd_out(["memory_pressure", "-Q"]).splitlines():
        if "free percentage" in line.lower():
            mem_free = line.strip()
            break

    tps_root = HARNESS_ROOT.parents[1]
    dspark_root = tps_root / "mlx-dspark"
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "loadavg_1m": round(la1, 2),
        "loadavg_5m": round(la5, 2),
        "loadavg_15m": round(la15, 2),
        "swap": _cmd_out(["sysctl", "-n", "vm.swapusage"]),
        "power": batt[0].strip() if batt else "",
        "memory_pressure": mem_free,
        "tps_git_sha": _cmd_out(["git", "-C", str(tps_root), "rev-parse", "--short", "HEAD"]),
        "tps_git_dirty": bool(_cmd_out(["git", "-C", str(tps_root), "status", "--short"])),
        "mlx_dspark_git_sha": _cmd_out(["git", "-C", str(dspark_root), "rev-parse", "--short", "HEAD"]),
        "mlx_dspark_git_dirty": bool(_cmd_out(["git", "-C", str(dspark_root), "status", "--short"])),
        "live_ports": check_live_mlx_ports(),
    }


def _run_subprocess(module: str, cli_args: list[str], env: dict[str, str]) -> None:
    proc_env = os.environ.copy()
    proc_env.update(env)
    proc_env["PYTHONPATH"] = (
        f"{HARNESS_ROOT}{os.pathsep}{proc_env['PYTHONPATH']}"
        if proc_env.get("PYTHONPATH")
        else str(HARNESS_ROOT)
    )
    cmd = [sys.executable, "-m", module, *cli_args]
    res = subprocess.run(cmd, env=proc_env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Worker {module} failed with exit code {res.returncode}: {' '.join(cli_args)}")


def _check_resume(path: Path, requested: dict[str, Any]) -> dict[str, Any] | None:
    """Check the saved run. Return an updated configuration only for an extension."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot resume without a valid {path}. Use a new run directory.") from exc
    if not isinstance(saved, dict) or requested.keys() - saved.keys():
        raise ValueError(f"Cannot verify the settings and input hashes in {path}. Use a new run directory.")

    # The resolved arms determine the work, even when the suite name changes.
    numeric = {"temperatures": float, "seeds": int, "kl_widths": int}
    fixed = requested.keys() - numeric.keys() - {"host_start", "suite", "arms", "arm_settings"}
    changed = sorted(key for key in fixed if saved[key] != requested[key])
    if changed:
        raise ValueError(f"Cannot resume. Check {', '.join(changed)} in {path} or use a new run directory.")

    original = saved["arms"]
    if not isinstance(original, list) or not original or not all(a in requested["arms"] for a in original):
        raise ValueError(f"Cannot resume without all original arms from {path}.")
    settings = saved["arm_settings"]
    if not isinstance(settings, dict) or set(settings) != set(original):
        raise ValueError(f"Cannot verify the original arm settings in {path}.")
    for arm in original:
        if settings[arm] != requested["arm_settings"][arm]:
            raise ValueError(f"Cannot resume with different settings for {arm} in {path}.")
    # The report reads every arm directory. A new arm must not inherit unverified rows.
    for directory in (path.parent / "arms").glob("*"):
        if directory.is_dir() and directory.name not in original:
            raise ValueError(f"Cannot verify arm {directory.name} against {path}.")

    extended = set(original) != set(requested["arms"])
    for key, parse in numeric.items():
        if not isinstance(saved[key], str):
            raise ValueError(f"Invalid {key} in {path}.")
        previous = {parse(x) for x in saved[key].split(",") if x.strip()}
        current = {parse(x) for x in requested[key].split(",") if x.strip()}
        if not previous <= current:
            raise ValueError(f"Cannot resume without all original {key} from {path}.")
        extended = extended or previous != current
    if not extended:
        return None
    return {**saved, **requested, "host_start": saved["host_start"]}


def run_qa_suite(
    *,
    profile: str = "standard",
    suite: str | None = None,
    arm_ids: list[str] | None = None,
    manifest_dir: Path | None = None,
    run_dir: Path | None = None,
    resume_dir: Path | None = None,
    reasoning_effort: str = "none",
    max_tokens: int = 1024,
    temperatures: str = "0.0",
    seeds: str = "42,137,999",
    kl_widths: str = "1,8",
    skip_kl: bool = False,
    skip_oracle: bool = False,
    keep_kl_ref: bool = False,
    dry_run: bool = False,
) -> Path:
    """Plan or execute an end-to-end QA suite across isolated arm subprocesses."""
    mdir = manifest_dir or DEFAULT_MANIFEST_DIR
    manifest_path = mdir / f"{profile}.jsonl"
    kl_corpus_path = mdir / f"kl_corpus_{profile}.json"

    arms = resolve_arm_list(suite=suite, arm_ids=arm_ids)
    availability: list[tuple[ArmSpec, bool, str]] = [
        (arm, *check_arm_availability(arm)) for arm in arms
    ]
    host = check_host_state()

    target_dir = resume_dir or run_dir or (
        HARNESS_ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{profile}"
    )

    if dry_run:
        print(f"=== DRY RUN PLAN (profile={profile}, dir={target_dir}) ===")
        print(f"Manifest: {manifest_path} ({'present' if manifest_path.is_file() else 'will prepare on run'})")
        print(f"Host: load1={host['loadavg_1m']} mem={host['memory_pressure']!r} power={host['power']!r}")
        print(f"Repos: TPS={host['tps_git_sha']} mlx-dspark={host['mlx_dspark_git_sha']}")
        if host["live_ports"]:
            print(f"[WARN] Live MLX servers detected on ports {host['live_ports']} — stop them before timed GPU runs.")
        print(f"Options: effort={reasoning_effort} max_tokens={max_tokens} temps={temperatures} seeds={seeds} kl={not skip_kl} oracle={not skip_oracle}")
        print("\nOrdered Arms:")
        for arm, ok, detail in availability:
            status = "READY" if ok else "MISSING"
            print(f"  [{arm.stage_order:02d}] {arm.arm_id:30s} | {arm.backend:12s} | {status:7s} | {detail}")
        return target_dir

    config_path = target_dir / "run_config.json"
    if resume_dir is None and target_dir.is_dir():
        outputs = (
            "run_config.json", "arms", "_kl_ref", "oracle_scores.json", "report.json", "report.md", "report.html",
        )
        if any((target_dir / name).exists() for name in outputs):
            raise ValueError(f"{target_dir} contains QA results. Use --resume or a new run directory.")
    if not manifest_path.is_file():
        if resume_dir is not None:
            raise ValueError(f"Cannot resume without the original manifest {manifest_path}.")
        prepare_manifest(profile, out_dir=mdir)

    use_kl = not skip_kl and kl_corpus_path.is_file()
    config = {
        "profile": profile,
        "suite": suite,
        "arms": [a.arm_id for a in arms],
        "arm_settings": {
            a.arm_id: {
                "backend": a.backend,
                "env": a.env,
                "loader_kwargs": a.loader_kwargs,
                "gen_kwargs": a.gen_kwargs,
                "supports_kl": a.supports_kl,
            }
            for a in arms
        },
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "skip_kl": skip_kl,
        "skip_oracle": skip_oracle,
        "kl_corpus": str(kl_corpus_path.resolve()) if use_kl else None,
        "kl_corpus_sha256": hashlib.sha256(kl_corpus_path.read_bytes()).hexdigest() if use_kl else None,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperatures": temperatures,
        "seeds": seeds,
        "kl_widths": kl_widths,
        "host_start": host,
    }
    extension = _check_resume(config_path, config) if resume_dir is not None else None

    missing = [(a.arm_id, d) for a, ok, d in availability if not ok]
    if missing:
        raise RuntimeError(f"Unavailable arm dependencies: {missing}")

    if host["live_ports"]:
        print(
            f"[WARN] Live MLX servers active on ports {host['live_ports']}; "
            "stop them cleanly before production QA sweeps to avoid unified memory contention.",
            file=sys.stderr,
        )

    if resume_dir is None:
        target_dir.mkdir(parents=True, exist_ok=True)
        with config_path.open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
    elif extension is not None:
        with tempfile.TemporaryDirectory(dir=target_dir) as tmp:
            updated = Path(tmp) / config_path.name
            updated.write_text(json.dumps(extension, indent=2) + "\n", encoding="utf-8")
            updated.replace(config_path)

    kl_ref_dir = target_dir / "_kl_ref"

    try:
        for arm in arms:
            arm_out = target_dir / "arms" / arm.arm_id
            print(f"\n>>> Running [{arm.stage_order:02d}] {arm.arm_id} ({arm.label}) ...", flush=True)
            if arm.backend in ("mlx_stock", "mlx_dspark"):
                cli_args = [
                    "--arm", arm.arm_id,
                    "--manifest", str(manifest_path),
                    "--out-dir", str(arm_out),
                    "--reasoning-effort", reasoning_effort,
                    "--max-tokens", str(max_tokens),
                    "--temperatures", temperatures,
                    "--seeds", seeds,
                    "--kl-widths", kl_widths,
                ]
                if use_kl:
                    cli_args.extend(["--kl-corpus", str(kl_corpus_path), "--kl-ref-dir", str(kl_ref_dir)])
                _run_subprocess("inkling_qa.worker_mlx", cli_args, arm.env)
            elif arm.backend == "llama_server":
                cli_args = [
                    "--arm", arm.arm_id,
                    "--manifest", str(manifest_path),
                    "--out-dir", str(arm_out),
                    "--reasoning-effort", reasoning_effort,
                    "--max-tokens", str(max_tokens),
                    "--temperatures", temperatures,
                    "--seeds", seeds,
                ]
                _run_subprocess("inkling_qa.worker_llama", cli_args, arm.env)
            else:
                raise ValueError(f"Unknown backend {arm.backend!r}")

        if not skip_oracle:
            print("\n>>> Running Clean-Room Stock Oracle ...", flush=True)
            _run_subprocess("inkling_qa.worker_oracle", ["--run-dir", str(target_dir)], {})

        from .report import analyze_and_render

        analyze_and_render(target_dir)
    finally:
        if not keep_kl_ref and kl_ref_dir.is_dir():
            shutil.rmtree(kl_ref_dir, ignore_errors=True)

    return target_dir
