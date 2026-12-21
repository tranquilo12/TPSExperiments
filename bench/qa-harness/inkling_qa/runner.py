"""Orchestrator for sequential, isolated multi-arm QA evaluation runs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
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

    if not dry_run and not manifest_path.is_file():
        prepare_manifest(profile, out_dir=mdir)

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

    missing = [(a.arm_id, d) for a, ok, d in availability if not ok]
    if missing:
        raise RuntimeError(f"Unavailable arm dependencies: {missing}")

    if host["live_ports"]:
        print(
            f"[WARN] Live MLX servers active on ports {host['live_ports']}; "
            "stop them cleanly before production QA sweeps to avoid unified memory contention.",
            file=sys.stderr,
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    kl_ref_dir = target_dir / "_kl_ref"
    (target_dir / "run_config.json").write_text(
        json.dumps(
            {
                "profile": profile,
                "suite": suite,
                "arms": [a.arm_id for a in arms],
                "manifest": str(manifest_path),
                "kl_corpus": str(kl_corpus_path) if kl_corpus_path.is_file() else None,
                "reasoning_effort": reasoning_effort,
                "max_tokens": max_tokens,
                "temperatures": temperatures,
                "seeds": seeds,
                "kl_widths": kl_widths,
                "host_start": host,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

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
                if not skip_kl and kl_corpus_path.is_file():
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
