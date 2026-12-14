"""Counterbalanced A/B/B/A throughput runs with drift and telemetry gates.

An arm is any callable that takes a :class:`Trial` and returns a mapping with a
positive ``tps``. The runner never imports a model worker. A block is A1, B1, B2,
A2. A block with invalid telemetry, drift in either arm, or a failed trial
is run again as a whole.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tps_suite.core.power import CommandRunner, run_command
from tps_suite.core.results import append_jsonl_atomic, collect_provenance, utc_now_iso, write_json_atomic
from tps_suite.core.stats import paired_ratio_stats
from tps_suite.core.telemetry import TelemetryError, TelemetrySampler, summarize_samples

ABBA = (("A1", "A"), ("B1", "B"), ("B2", "B"), ("A2", "A"))
SEEDS_T1 = (42, 137, 999, 2025, 7777)
DEFAULT_SHAPES = ("short_code", "long_code", "math_reasoning", "chat_prose")
MAX_DRIFT_PCT = 2.0
TRIALS_FILE = "trials.jsonl"
SUMMARY_FILE = "summary.json"


class ArmError(RuntimeError):
    """A trial did not give a usable throughput value."""


@dataclass(frozen=True)
class Trial:
    """One requested generation."""

    arm: str
    slot: str
    shape: str
    temperature: float
    seed: int | None
    warmup: bool = False


Arm = Callable[[Trial], Mapping[str, Any]]


class CommandArm:
    """Run a command template for each trial and read its last JSON line.

    Placeholders: ``{arm} {slot} {shape} {temperature} {seed} {warmup}``. Write a
    literal brace twice. A bad template fails before any trial runs.
    """

    def __init__(self, template: str, *, runner: CommandRunner = run_command, timeout_s: float = 1800.0) -> None:
        self.tokens = shlex.split(template)
        if not self.tokens:
            raise ValueError("arm command is empty")
        try:
            self._render(Trial("A", "A1", "shape", 0.0, None))
        except (KeyError, IndexError, AttributeError) as exc:
            raise ValueError(f"bad placeholder in arm command: {exc}") from exc
        self.runner = runner
        self.timeout_s = timeout_s

    def _render(self, trial: Trial) -> list[str]:
        fields = {**asdict(trial), "warmup": int(trial.warmup), "seed": "none" if trial.seed is None else trial.seed}
        return [token.format(**fields) for token in self.tokens]

    def __call__(self, trial: Trial) -> Mapping[str, Any]:
        res = self.runner(self._render(trial), timeout_s=self.timeout_s)
        if res.returncode != 0:
            raise ArmError(f"arm {trial.arm} exited {res.returncode}: {res.stderr.strip()[-500:]}")
        for line in reversed(res.stdout.splitlines()):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "tps" in payload:
                return payload
        raise ArmError(f"arm {trial.arm} printed no JSON line with 'tps'")


def _run_trial(arm: Arm, trial: Trial) -> dict[str, Any]:
    result = dict(arm(trial))
    tps = result.get("tps")
    if isinstance(tps, bool) or not isinstance(tps, (int, float)) or not math.isfinite(tps) or tps <= 0:
        raise ArmError(f"arm {trial.arm} returned invalid tps: {tps!r}")
    return result


def run_block(
    arm_a: Arm,
    arm_b: Arm,
    *,
    shape: str,
    temperature: float,
    seed: int | None,
    sampler_factory: Callable[[], Any] | None = None,
    attempt_warmup: Callable[[], Any] | None = None,
    max_drift_pct: float = MAX_DRIFT_PCT,
    max_attempts: int = 3,
    on_record: Callable[[dict[str, Any]], Any] = lambda _record: None,
) -> dict[str, Any]:
    """Run one A/B/B/A block, repeating the whole block until it is valid."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if not math.isfinite(max_drift_pct) or max_drift_pct < 0:
        raise ValueError("invalid drift limit")
    arms = {"A": arm_a, "B": arm_b}
    attempts: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        tps: dict[str, float] = {}
        telemetry: dict[str, Any] | None = None
        reasons: list[str] = []
        events = []
        try:
            sampler_cm = sampler_factory() if sampler_factory else contextlib.nullcontext()
            with sampler_cm as sampler:
                if attempt_warmup is not None:
                    attempt_warmup()
                for slot, label in ABBA:
                    trial = Trial(label, slot, shape, temperature, seed)
                    result = _run_trial(arms[label], trial)
                    tps[slot] = float(result["tps"])
                    events.append({**asdict(trial), "attempt": attempt, "result": result})
            if sampler is not None:
                telemetry = sampler.summary()
                if not telemetry["valid"]:
                    reasons.extend(telemetry["invalid_reasons"] or ["telemetry is invalid"])
                for event in events:
                    trial_result = event["result"]
                    if "start_uptime_s" in trial_result and hasattr(sampler, "records"):
                        # Trial windows exclude the ramp and settle time. Keep the full
                        # window for host health. No file I/O occurs between slots.
                        active = summarize_samples(
                            sampler.records, trial_result["start_uptime_s"],
                            trial_result["end_uptime_s"], interval_s=sampler.interval_s,
                        )
                        trial_result["trial_telemetry"] = active
                        if not active["valid"]:
                            reasons.append(f"{event['slot']} telemetry: {active['invalid_reasons']}")
        except (ArmError, TelemetryError) as exc:
            reasons.append(str(exc))

        for event in events:
            on_record(event)
        drifts = {}
        for arm in ("A", "B"):
            first, second = arm + "1", arm + "2"
            if first not in tps or second not in tps:
                continue
            drift = abs(tps[second] - tps[first]) / tps[first] * 100.0
            drifts[arm] = drift
            if drift > max_drift_pct + 1e-9:
                reasons.append(f"{first}/{second} drift {drift:.2f}% is above {max_drift_pct:.2f}%")
        record = {
            "attempt": attempt,
            "valid": not reasons,
            "reasons": reasons,
            "tps": tps,
            "drift_pct": drifts.get("A"),
            "b_drift_pct": drifts.get("B"),
            "telemetry": telemetry,
        }
        attempts.append(record)
        on_record({"block_attempt": {"shape": shape, "seed": seed, **record}})
        if not reasons:
            break

    last = attempts[-1]
    block: dict[str, Any] = {
        "shape": shape,
        "temperature": temperature,
        "seed": seed,
        "valid": last["valid"],
        "attempts": attempts,
        "drift_pct": last["drift_pct"],
        "b_drift_pct": last["b_drift_pct"],
    }
    if last["valid"]:
        block["a_mean_tps"] = (last["tps"]["A1"] + last["tps"]["A2"]) / 2.0
        block["b_mean_tps"] = (last["tps"]["B1"] + last["tps"]["B2"]) / 2.0
        block["ratio"] = block["b_mean_tps"] / block["a_mean_tps"]
    return block


def _ratio_summary(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    good = [b for b in blocks if b["valid"]]
    if not good:
        return None
    return paired_ratio_stats([b["a_mean_tps"] for b in good], [b["b_mean_tps"] for b in good])


def _run_schedule(
    arm_a: Arm,
    arm_b: Arm,
    *,
    shapes: Sequence[str],
    temperature: float,
    seeds: Sequence[int | None],
    out_dir: Path | str | None,
    experiment: str,
    warmups: int = 1,
    sampler_factory: Callable[[], Any] | None = None,
    max_drift_pct: float = MAX_DRIFT_PCT,
    max_attempts: int = 3,
    provenance_fn: Callable[..., dict[str, Any]] = collect_provenance,
) -> dict[str, Any]:
    """Run every (shape, seed) block and persist records as they appear."""
    if not shapes or not seeds:
        raise ValueError("shapes and seeds must not be empty")
    out = Path(out_dir) if out_dir is not None else None
    if out is not None and any((out / name).exists() for name in (TRIALS_FILE, SUMMARY_FILE)):
        raise FileExistsError(f"{out} already holds a run; use a new directory")

    def record(payload: dict[str, Any]) -> None:
        if out is not None:
            append_jsonl_atomic(out / TRIALS_FILE, {"utc": utc_now_iso(), **payload})

    summary: dict[str, Any] = {
        "schema_version": 1,
        "experiment": experiment,
        "mode": "t0_abba" if temperature == 0 else "multiseed_abba",
        "temperature": temperature,
        "shapes": list(shapes),
        "seeds": list(seeds),
        "warmups": warmups,
        "max_drift_pct": max_drift_pct,
        "provenance": provenance_fn(experiment=experiment),
        "complete": False,
        "valid": False,
        "blocks": [],
    }
    total = len(shapes) * len(seeds)
    for shape in shapes:
        for index in range(warmups):
            for label, arm in (("A", arm_a), ("B", arm_b)):
                trial = Trial(label, f"W{index + 1}", shape, temperature, seeds[0], warmup=True)
                try:
                    result = _run_trial(arm, trial)
                except ArmError as exc:
                    result = {"error": str(exc)}
                record({**asdict(trial), "result": result})
        for seed in seeds:
            summary["blocks"].append(
                run_block(
                    arm_a,
                    arm_b,
                    shape=shape,
                    temperature=temperature,
                    seed=seed,
                    sampler_factory=sampler_factory,
                    max_drift_pct=max_drift_pct,
                    max_attempts=max_attempts,
                    on_record=record,
                )
            )
            blocks = summary["blocks"]
            summary["complete"] = len(blocks) == total
            summary["valid"] = summary["complete"] and all(b["valid"] for b in blocks)
            summary["paired_ratio"] = _ratio_summary(blocks)
            summary["per_shape"] = {s: _ratio_summary([b for b in blocks if b["shape"] == s]) for s in shapes}
            summary["updated_utc"] = utc_now_iso()
            if out is not None:
                write_json_atomic(out / SUMMARY_FILE, summary)
    return summary


def run_greedy_abba(arm_a: Arm, arm_b: Arm, *, shapes: Sequence[str], **options: Any) -> dict[str, Any]:
    """Temperature-zero A/B/B/A over each shape."""
    return _run_schedule(arm_a, arm_b, shapes=shapes, temperature=0.0, seeds=(None,), **options)


def run_multiseed(
    arm_a: Arm,
    arm_b: Arm,
    *,
    shapes: Sequence[str],
    seeds: Sequence[int] = SEEDS_T1,
    temperature: float = 1.0,
    **options: Any,
) -> dict[str, Any]:
    """Sampled A/B/B/A over each shape and seed; both arms get the same seed."""
    if temperature <= 0:
        raise ValueError("temperature must be positive for a multi-seed run")
    return _run_schedule(arm_a, arm_b, shapes=shapes, temperature=temperature, seeds=tuple(seeds), **options)


def _csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: exit 0 only when every block is valid."""
    parser = argparse.ArgumentParser(prog="tps_suite run", description=__doc__.splitlines()[0])
    parser.add_argument("--arm-a", required=True, help="command template for arm A")
    parser.add_argument("--arm-b", required=True, help="command template for arm B")
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--shapes", type=_csv, default=list(DEFAULT_SHAPES))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seeds", type=_csv, default=None, help="seeds for temperature > 0")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-drift", type=float, default=MAX_DRIFT_PCT)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds for each trial")
    parser.add_argument("--no-telemetry", action="store_true")
    args = parser.parse_args(argv)
    try:
        arm_a = CommandArm(args.arm_a, timeout_s=args.timeout)
        arm_b = CommandArm(args.arm_b, timeout_s=args.timeout)
        options: dict[str, Any] = {
            "shapes": args.shapes,
            "out_dir": args.out,
            "experiment": args.experiment,
            "warmups": args.warmups,
            "sampler_factory": None if args.no_telemetry else TelemetrySampler,
            "max_drift_pct": args.max_drift,
            "max_attempts": args.max_attempts,
        }
        if args.temperature == 0:
            summary = run_greedy_abba(arm_a, arm_b, **options)
        else:
            seeds = SEEDS_T1 if args.seeds is None else tuple(int(s) for s in args.seeds)
            summary = run_multiseed(arm_a, arm_b, seeds=seeds, temperature=args.temperature, **options)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: summary.get(k) for k in ("valid", "complete", "paired_ratio")}, sort_keys=True))
    return 0 if summary["valid"] else 1
