"""Validate Qwen4 trials on the host. Never infer a comparison from a winner label."""

from __future__ import annotations

import math
from statistics import mean

from tps_suite.core import runner, stats, telemetry

PRIMARY_WORKLOADS = ("short_code-512", "long_code-4096", "long_code-16384", "math_reasoning-512")
CHAT_WORKLOAD = "chat_prose-512"
WORKLOADS = (*PRIMARY_WORKLOADS, CHAT_WORKLOAD)
MODES = (
    ("greedy", 0.0, 1.0, 0, 42),
    *(("primary", 1.0, 0.95, 20, s) for s in runner.SEEDS_T1),
    ("raw", 1.0, 1.0, 0, 42),
)
SCHEDULE = tuple((key, mode, seed) for key in WORKLOADS for mode, _, _, _, seed in MODES)


def prompts(workloads):
    """Use the five decode prompts. Exclude the prefill and injection controls."""
    selected = {}
    for row in workloads:
        if row["name"] not in ("short_code", "long_code", "math_reasoning", "chat_prose"):
            continue
        key = f"{row['name']}-{row['target_context']}"
        if key in selected or row["token_count"] != len(row["token_ids"]):
            raise ValueError(f"Duplicate prompt or wrong token count: {key}")
        selected[key] = row
    if set(selected) != set(WORKLOADS):
        raise ValueError("Incomplete or unexpected prompt set")
    return {key: selected[key] for key in WORKLOADS}


def budget(workload, override=None):
    if override is not None and override < 2:
        raise ValueError("At least two tokens are necessary")
    return override or (1024 if workload == "math_reasoning-512" else 256)


def key(row):
    return row["workload"], row["mode"], row["seed"]


def speeds(row):
    return tuple(mean(row["runs"][arm + n]["decode_tps"] for n in ("1", "2")) for arm in ("A", "B"))


def validate(rows, *, expected=None, complete=True, legacy=False):
    """Require direct, complete A/B/B/A pairs. One seed is one pair."""
    seen = set()
    limits = {}
    for row in rows:
        ident = key(row)
        if ident not in SCHEDULE or ident in seen:
            raise ValueError(f"Unexpected or duplicate observation: {ident}")
        seen.add(ident)
        if not legacy and limits.setdefault(ident[0], row["token_limit"]) != row["token_limit"]:
            raise ValueError(f"Mixed token limits: {ident}")
        a, b = row["arm_a"], row["arm_b"]
        if expected is None:
            expected = (a, b)
        if (
            (a, b) != expected
            or list(row["stage_pair"]) != [a["label"], b["label"]]
            or any(
                row[k] != b[field]
                for k, field in (
                    ("precision", "drafter"),
                    ("m", "m"),
                    ("frspec", "frspec"),
                    ("tap", "tap"),
                )
            )
        ):
            raise ValueError(f"Mixed or inconsistent configurations: {ident}")
        hw = row.get("telemetry") or {}
        if (
            hw.get("valid") is not True
            or hw.get("invalid_reasons")
            or not telemetry.MIN_SAMPLE_COVERAGE <= hw.get("sample_coverage", 0) <= 1
        ):
            raise ValueError(f"Invalid telemetry: {ident}")
        limit = budget(ident[0]) if legacy else row["token_limit"]
        if not legacy and (
            tuple(row["sampling"]) not in MODES
            or row["sampling"][0] != ident[1]
            or row["sampling"][-1] != ident[2]
        ):
            raise ValueError(f"Unexpected sampling settings: {ident}")
        if type(limit) is not int or limit < 2:
            raise ValueError("Invalid token limit")
        runs = row["runs"]
        if set(runs) != {slot for slot, _ in runner.ABBA}:
            raise ValueError(f"Incomplete A/B/B/A: {ident}")
        for trial in runs.values():
            if not legacy:
                active = trial.get("trial_telemetry") or {}
                if (
                    active.get("valid") is not True
                    or not telemetry.MIN_SAMPLE_COVERAGE <= active.get("sample_coverage", 0) <= 1
                ):
                    raise ValueError(f"Missing or invalid trial telemetry: {ident}")
            emitted = trial["emitted_tokens"]
            if (
                emitted > limit
                or emitted < 2
                or (emitted < limit and trial["token_ids"][-1] not in (248044, 248046))
            ):
                raise ValueError(f"Unexpected token count: {ident}")
            if sum(item["emitted_tokens"] for item in trial["rounds"]) != emitted - 1:
                raise ValueError(f"Round totals differ from generated tokens: {ident}")
            if trial["ttft_ms"] < 0 or not math.isclose(
                (trial["ttft_ms"] / 1000 + trial["decode_s"]) * trial["e2e_tps"],
                emitted,
                rel_tol=1e-7,
            ):
                raise ValueError(f"Invalid prefill estimate: {ident}")
            tps = trial["decode_tps"]
            if (
                not math.isfinite(tps)
                or tps <= 0
                or tps != trial["tps"]
                or not trial["prefix_reused"]
            ):
                raise ValueError(f"Invalid rate or prefix policy: {ident}")
            if len(trial["token_ids"]) != trial["emitted_tokens"] or not math.isclose(
                trial["decode_s"] * tps, trial["emitted_tokens"] - 1
            ):
                raise ValueError(f"Token accounting error: {ident}")
        for arm in ("A", "B"):
            drift = abs(runs[arm + "2"]["decode_tps"] / runs[arm + "1"]["decode_tps"] - 1) * 100
            if (arm == "A" or not legacy) and not math.isclose(
                drift, row["drift_pct" if arm == "A" else "b_drift_pct"], abs_tol=1e-9
            ):
                raise ValueError(f"Invalid recorded drift: {ident}")
            if (arm == "A" or not legacy) and drift > runner.MAX_DRIFT_PCT + 1e-9:
                raise ValueError(f"{arm} drift exceeds the limit: {ident}")
    if complete and seen != set(SCHEDULE):
        raise ValueError(f"Incomplete comparison: {len(seen)}/{len(SCHEDULE)} blocks")


def summarize(rows, *, legacy=False):
    validate(rows, legacy=legacy)
    pairs = {wk: [] for wk in WORKLOADS}
    for r in rows:
        if r["mode"] == "primary":
            pairs[r["workload"]].append(speeds(r))

    def ratios(keys):
        a, b = zip(*(pair for wk in keys for pair in pairs[wk]), strict=True)
        return stats.paired_ratio_stats(a, b), mean(a), mean(b)

    per = {}
    for wk in WORKLOADS:
        stat, a, b = ratios([wk])
        per[wk] = dict(stat, a_mean_decode_tps=a, b_mean_decode_tps=b)
    primary, a, b = ratios(PRIMARY_WORKLOADS)
    primary.update(a_pooled_decode_tps=a, b_pooled_decode_tps=b)
    # Preserve the seed-level estimate and also resample complete workload groups.
    by_workload = stats.paired_ratio_stats(
        [1.0] * len(PRIMARY_WORKLOADS), [per[w]["geo_mean_ratio"] for w in PRIMARY_WORKLOADS]
    )
    clears = (
        by_workload["ci95_low"] > 1
        and primary["geo_mean_ratio"] >= 1.03
        and primary["ci95_low"] > 1
        and min(per[w]["mean_ratio"] for w in PRIMARY_WORKLOADS) >= 0.98
    )
    return dict(
        primary=primary,
        workload_bootstrap=by_workload,
        all=ratios(WORKLOADS)[0],
        per_workload=per,
        promotes_plus3pct=clears and not legacy,
    )


def direct_variant(rows, width, tap, *, legacy=False):
    validate(rows, legacy=legacy)
    arm = rows[0]["arm_b"]
    stock = rows[0]["arm_a"]
    if (
        not stock["stock"]
        or stock["m"] != 1
        or stock["drafter"] is not None
        or stock["frspec"]
        or stock.get("turbo")
        or stock["tap"] != tap
    ):
        raise ValueError("The reference must be stock")
    if (
        arm["stock"]
        or arm.get("turbo")
        or arm["m"] != width
        or arm["tap"] != tap
        or arm["drafter"] not in ("bf16", "8bit")
        or not isinstance(arm["frspec"], bool)
    ):
        raise ValueError("Unexpected candidate in the direct stock comparison")
    return (arm["drafter"], arm["frspec"])


def contract(max_tokens=None):
    """Bind resumable evidence to the actual code, frozen files and run settings."""
    from tps_suite.core import results, gpu_guard, checkpoint_audit

    root = results.REPO_ROOT
    suite = root / "bench/tps-suite"
    sources = [
        *(suite / "tps_suite").rglob("*.py"),
        *(suite / "tests/qwen4_gpu").glob("*.py"),
        *suite.glob("manifests/*.json"),
        *(root / "experiments").glob("1[678]-qwen4-*/scripts/*.py"),
    ]
    site = checkpoint_audit.DEFAULT_LOADER_PATH.parents[3]
    versions = {
        file.parent.name: results.sha256_file(file) for file in site.glob("mlx*.dist-info/METADATA")
    }
    return dict(
        versions=versions,
        files={str(p.relative_to(root)): results.sha256_file(p) for p in sources},
        token_limits={k: budget(k, max_tokens) for k in WORKLOADS},
        sampling=[list(values) for values in MODES],
        max_drift_pct=runner.MAX_DRIFT_PCT,
        min_coverage=telemetry.MIN_SAMPLE_COVERAGE,
        runtime=gpu_guard.EXPECTED_MLX_DSPARK_HEAD,
        checkpoints=[
            str(d)
            for d in (
                checkpoint_audit.DEFAULT_MODEL_DIR,
                checkpoint_audit.DEFAULT_RADIXARK_DIR,
                checkpoint_audit.DEFAULT_EXALANDRU_DIR,
            )
        ],
    )


def check_contract(saved, current):
    if saved.get("contract") != current:
        raise ValueError("Run contract changed or missing. Use a fresh output path.")
