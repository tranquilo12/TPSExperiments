"""Measure both Turbo v3 precision settings on the same offline GPU."""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
ENGINE = ROOT / "mlx-dspark"
E11 = ROOT / "experiments/11-m3max-turbo-v2-v3"
ARCHIVE = E11 / "runs/20261130T1745Z-v3-quality"
PROMPT_SOURCE = E11 / "runs/20261130T184456Z-chat-diagnosis/sweeps_and_generalization.json"
PYTHON = Path.home() / ".local/share/inkling-mlx/venv/bin/python"
ENGINE_HEAD = "fcc1d889d124d5c1f5036bfa963dd7adf3308eae"
TARGET = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
DRAFTER = "4f9088ea66c21f2b99ed657d1941c306b03e84d2"
ORDER = ("A1", "B1", "B2", "A2")
ARMS = {"A": "v3_mxfp8", "B": "v3_nvfp4"}
LEGACY = ("short_code", "long_code", "math_reasoning", "chat_prose")
CHAT = ("chat_prose", "chat_tcp", "chat_memo", "chat_compare")
METRICS = ("decode_tps", "mean_accept_len", "ms_per_round")
SETTINGS = dict(
    INKLING_TURBO="1",
    INKLING_TURBO_PRECISION="qvgo8",
    DRAFTER_Q8="1",
    FRSPEC="1",
    METAL_TREE="1",
    DCUT="1",
    DCUT_TAU_T0="0.20",
    DCUT_GAMMA_T0="1.0",
    DCUT_TAU_T1="0.08",
    DCUT_GAMMA_T1="1.35",
    SMART_LOOKUP="0",
    TREE_NODES_T0="0",
    TREE_NODES_T1="0",
)
sys.path.insert(0, str(E11 / "scripts"))


def utc():
    return datetime.now(timezone.utc)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).rstrip()


def repository_state():
    state = {
        k: command("git", "-C", str(repo), *args)
        for k, repo, args in (
            ("main_head", ROOT, ("rev-parse", "HEAD")),
            ("engine_head", ENGINE, ("rev-parse", "HEAD")),
            ("main_status", ROOT, ("status", "--short")),
            ("engine_status", ENGINE, ("status", "--short")),
        )
    }
    if state["engine_head"] != ENGINE_HEAD or state["engine_status"]:
        raise RuntimeError(f"Engine checkout differs: {state}")
    return state


def host():
    return dict(
        utc=utc().isoformat(),
        load=os.getloadavg(),
        thermal=command("pmset", "-g", "therm"),
        battery=command("pmset", "-g", "batt"),
    )


def check_host(sample, samples):
    therm = sample["thermal"].lower()
    warning = any(
        "warning level" in line and "no " not in line and not re.search(r"\b(normal|nominal|0)\b", line)
        for line in therm.splitlines()
    )
    limited = any(
        int(limit) < 100 for limit in re.findall(r"(?:speed_limit|scheduler_limit)\s*=\s*(\d+)", therm)
    )
    # Experiment 11's quiet-host timeout is 120 seconds. A single load spike can clear.
    high_since = sample["utc"]
    for past in reversed(samples):
        if past["load"][0] <= 15:
            break
        high_since = past["utc"]
    duration = datetime.fromisoformat(sample["utc"]) - datetime.fromisoformat(high_since)
    if warning or limited or (sample["load"][0] > 15 and duration.total_seconds() >= 120):
        raise RuntimeError(f"Host stop condition: {sample}")


def arm_env(nvfp4):
    config = SETTINGS | {"INKLING_MXFP8_TO_NVFP4": str(int(nvfp4))}
    return {"MLX_DSPARK_" + k: v for k, v in config.items()}


def worker_env(nvfp4):
    # Use the production defaults for unspecified settings, independent of the login shell.
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLX_DSPARK_")}
    return env | arm_env(nvfp4) | {"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}


def check_interpreter():
    if Path(sys.executable) != PYTHON or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError(f"Run offline with {PYTHON} -u")


def run_worker(run, script, stage, nvfp4, runtime):
    """Only the child imports the model. Monitor the host until the child exits."""
    argv = [str(PYTHON), "-u", str(script), str(run), "--worker", stage]
    record = dict(stage=stage, argv=argv, start=utc().isoformat())
    runtime["workers"].append(record)
    samples = runtime["host_checks"]

    def sample_host():
        sample = host()
        sample["stage"] = stage
        try:
            check_host(sample, samples)
        finally:
            samples.append(sample)
            save(run / "runtime.json", runtime)

    sample_host()
    print(stage, record["start"], flush=True)
    with subprocess.Popen(argv, env=worker_env(nvfp4), cwd=ROOT) as proc:
        record["pid"] = proc.pid
        try:
            while True:
                try:
                    code = proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    sample_host()
            if code:
                raise subprocess.CalledProcessError(code, argv)
            sample_host()
        finally:
            if proc.poll() is None:
                proc.kill()
            record.update(end=utc().isoformat(), returncode=proc.wait())
            save(run / "runtime.json", runtime)


def load_stack():
    from huggingface_hub import snapshot_download
    from mlx_dspark import inkling_turbo
    from mlx_dspark.calibrate import apply_small_m, apply_sdpa_split, apply_multirow_attn
    from mlx_dspark.load import load_target, load_dflash
    from bench_m3max_turbo2 import TARGET_REPO, DRAFTER_REPO

    assert Path(inkling_turbo.__file__).resolve().is_relative_to(ENGINE)
    nvfp4 = os.environ["MLX_DSPARK_INKLING_MXFP8_TO_NVFP4"] == "1"
    assert all(os.environ[k] == v for k, v in arm_env(nvfp4).items())
    baseline = read(ARCHIVE / "runtime.json")
    assert (baseline["target_snapshot"], baseline["drafter_snapshot"]) == (TARGET, DRAFTER)
    target_dir = snapshot_download(TARGET_REPO, revision=TARGET, local_files_only=True)
    draft_dir = snapshot_download(DRAFTER_REPO, revision=DRAFTER, local_files_only=True)
    assert Path(target_dir).name == TARGET and Path(draft_dir).name == DRAFTER
    target, tok = load_target(target_dir, require_tap=True, kv_bits=0, target_bits=0)
    assert target.inkling_turbo["mxfp8_to_nvfp4"] is nvfp4
    assert target.tree_ready() and target.inkling_turbo == baseline["turbo"] | {"mxfp8_to_nvfp4": nvfp4}
    draft, _ = load_dflash(draft_dir, quantize=False, bits=4)
    draft.bind(target.model)
    assert inkling_turbo.install_turbo_drafter(draft) and draft.fc.bits == 8
    apply_small_m(target, draft, target_repo=TARGET_REPO, drafter_repo=DRAFTER_REPO)
    apply_sdpa_split(target, target_repo=TARGET_REPO)
    apply_multirow_attn(target, draft)
    return target, tok, draft


def schedule(label):
    seeds = (42, 137, 999) if label.endswith("1") else (2025, 7777)
    for suite, names in (("legacy", LEGACY), ("direct", CHAT)):
        for name in names:
            yield suite, name, None, 256
        for name in names if suite == "legacy" else ("chat_prose",):
            for seed in seeds:
                yield suite, name, seed, 256
    if label.endswith("1"):
        yield "long", "chat_prose", None, 768


def trace_phases(row, markers, events, called, result):
    from diagnose_chat_followup import phase

    n = result.num_tokens
    clock_error = events[-1]["time"] - (called + result.seconds)
    assert abs(clock_error) < 0.05, clock_error
    previous = called + result.prefill_seconds
    pos = 1
    for event in events:
        end = min(pos + event["committed"], n)
        event.update(start=pos, end=end, ms=1000 * (event["time"] - previous))
        assert event["ms"] >= 0
        previous, pos = event["time"], end
    assert pos == n and len(events) == result.num_rounds
    positions = {k: [i for i, t in enumerate(result.token_ids) if t == v] for k, v in markers.items()}
    thinking = next(iter(positions["thinking"]), None)
    text = next(iter(positions["text"]), None)

    def channel_end(index):
        return min((i for hits in positions.values() for i in hits if i > index), default=n)

    echo_end = min(
        64, n, channel_end(thinking) if thinking is not None else n, text if text is not None else n
    )
    phases = dict(
        prompt_echo=phase(events, 1, echo_end),
        steady_thinking=phase(events, max(64, thinking + 1), max(64, channel_end(thinking)))
        if thinking is not None
        else phase(events, n, n),
        visible_answer=phase(events, text + 1, channel_end(text))
        if text is not None
        else phase(events, n, n),
    )
    row.update(
        events=events,
        markers=positions,
        phases=phases,
        t_call=called,
        last_round_clock_error_s=clock_error,
        unassigned_decode_tokens=n - 1 - sum(p["tokens"] for p in phases.values()),
    )


def do_pass(run, label):
    import mlx.core as mx
    from bench_m3max_turbo2 import build_throughput_prompts, format_prompt, wait_quiet_host
    from mlx_dspark.generate import dflash_generate

    target, tok, draft = load_stack()
    mx.synchronize()
    mem = dict(
        active_gb=mx.get_active_memory() / 1e9,
        peak_gb=mx.get_peak_memory() / 1e9,
        rss_mb=int(command("ps", "-o", "rss=", "-p", str(os.getpid()))) * 1024 / 1e6,
    )
    assert target.inkling_turbo["mxfp8_to_nvfp4"] is (label[0] == "B")
    strings = dict(
        model="<|message_model|>",
        text="<|content_text|>",
        thinking="<|content_thinking|>",
        end="<|end_message|>",
    )
    markers = {k: tok.convert_tokens_to_ids(s) for k, s in strings.items()}
    assert all(tok.decode([markers[k]], skip_special_tokens=False) == s for k, s in strings.items())
    suffix = [markers["model"], markers["text"]]
    prompts = build_throughput_prompts() | read(PROMPT_SOURCE)["extra_prompts"]
    ids = {k: format_prompt(tok, s) for k, s in prompts.items()}
    assert all(
        tok.decode(x + suffix, skip_special_tokens=False).endswith(
            strings["end"] + strings["model"] + strings["text"]
        )
        for x in ids.values()
    )

    def generate(name, seed, budget, direct, callback=None):
        return dflash_generate(
            target,
            tok,
            draft,
            prompt_ids=ids[name] + (suffix if direct else []),
            max_new_tokens=budget,
            max_draft_tokens=7,
            temperature=float(seed is not None),
            tree=0,
            seed=seed,
            top_p=1.0,
            top_k=0,
            lookup_drafts=False,
            on_round=callback,
        )

    warmups = []
    for seed, direct in ((None, False), (137, False), (None, True)):
        result = generate("chat_prose", seed, 24, direct)
        assert result.num_rounds > 0
        if direct:
            assert strings["thinking"] not in tok.decode(result.token_ids, skip_special_tokens=False)
        warmups.append(dict(seed=seed, direct=direct, tokens=result.num_tokens))
    mx.synchronize()
    mx.clear_cache()
    gc.collect()
    rows = []
    for suite, name, seed, budget in schedule(label):
        load = wait_quiet_host(max_load=12.0)
        while load > 12.0:
            load = wait_quiet_host(max_load=12.0)
        events = []

        def stamp(**event):
            events.append(dict(time=time.time(), **event))

        called = time.time()
        result = generate(name, seed, budget, suite == "direct", stamp if suite == "long" else None)
        assert 0 < result.num_tokens == len(result.token_ids) <= budget and result.num_rounds > 0
        row = dict(
            suite=suite,
            workload=name,
            seed=seed,
            temperature=float(seed is not None),
            max_new_tokens=budget,
            load1=load,
            generated_tokens=result.num_tokens,
            num_rounds=result.num_rounds,
            decode_s=result.decode_seconds,
            prefill_s=result.prefill_seconds,
            decode_tps=result.decode_tokens_per_sec,
            mean_accept_len=result.mean_accept_len,
            ms_per_round=1000 * result.decode_seconds / result.num_rounds,
            token_ids=result.token_ids,
            finish=result.finish_reason,
        )
        if suite == "direct":
            decoded = tok.decode(result.token_ids, skip_special_tokens=False)
            row.update(decoded=decoded, thinking_markers=decoded.count(strings["thinking"]))
            assert row["thinking_markers"] == 0 and markers["thinking"] not in result.token_ids
        if suite == "long":
            trace_phases(row, markers, events, called, result)
        rows.append(row)
        print(label, suite, name, seed, f"{result.decode_tokens_per_sec:.2f} tok/s", flush=True)
    save(
        run / (label + ".json"),
        dict(
            label=label,
            pid=os.getpid(),
            arm=ARMS[label[0]],
            memory=mem,
            device=mx.device_info(),
            config=arm_env(label[0] == "B"),
            turbo=target.inkling_turbo,
            prompts=prompts,
            prompt_ids=ids,
            suffix=suffix,
            markers=markers,
            warmups=warmups,
            rows=rows,
        ),
    )


def aggregate(rows):
    tokens = sum(r["generated_tokens"] for r in rows)
    seconds = sum(r["decode_s"] for r in rows)
    rounds = sum(r["num_rounds"] for r in rows)
    return dict(
        n=len(rows),
        tokens=tokens,
        rounds=rounds,
        seconds=seconds,
        pooled=dict(
            decode_tps=tokens / seconds, mean_accept_len=tokens / rounds, ms_per_round=1000 * seconds / rounds
        ),
        arithmetic={m: mean(r[m] for r in rows) for m in METRICS},
    )


def differences(a, b):
    if not a["decode_tps"] or not b["decode_tps"]:
        return dict(gain_pct=None, ms_rd_delta=None, accept_delta=None)
    return dict(
        gain_pct=100 * (b["decode_tps"] / a["decode_tps"] - 1),
        ms_rd_delta=b["ms_per_round"] - a["ms_per_round"],
        accept_delta=b["mean_accept_len"] - a["mean_accept_len"],
    )


def combine(run):
    passes = [read(run / (p + ".json")) for p in ORDER]
    assert len({p["pid"] for p in passes}) == 4
    for p in passes:
        keys = [(r["suite"], r["workload"], r["seed"], r["max_new_tokens"]) for r in p["rows"]]
        assert keys == list(schedule(p["label"]))
        assert p["prompt_ids"] == passes[0]["prompt_ids"] and p["suffix"] == passes[0]["suffix"]
        assert p["device"] == passes[0]["device"]
    comparisons = {}
    for suite, workloads in (("legacy", LEGACY), ("direct", CHAT)):
        for temp in (0, 1):
            names = list(workloads) if suite == "legacy" or temp == 0 else ["chat_prose"]
            subsets = [("all", names, False)] + [(name, [name], False) for name in names]
            if suite == "direct" and temp == 1:
                subsets.append(("excluding_seed_42", names, True))
            for key, selected, exclude in subsets:
                pair = {
                    arm: aggregate(
                        [
                            r
                            for p in passes
                            if p["arm"] == arm
                            for r in p["rows"]
                            if r["suite"] == suite
                            and r["temperature"] == temp
                            and r["workload"] in selected
                            and not (exclude and r["seed"] == 42)
                        ]
                    )
                    for arm in ARMS.values()
                }
                a, b = pair.values()
                assert a["n"] == b["n"]
                comparisons[f"{suite}_T{temp}_{key}"] = pair | {
                    k: differences(a[k], b[k]) for k in ("pooled", "arithmetic")
                }
    phases = {}
    for phase_name in ("prompt_echo", "steady_thinking", "visible_answer"):
        # One long trace per arm. The arithmetic and pooled values coincide.
        pair = {}
        for p in passes[:2]:
            raw = p["rows"][-1]["phases"][phase_name]
            pair[p["arm"]] = dict(decode_tps=raw["tps"], mean_accept_len=raw["committed_per_round"], **raw)
        delta = differences(*pair.values())
        phases[phase_name] = pair | {"pooled": delta, "arithmetic": delta}
    greedy = []
    trials = []
    for left, right in ((passes[0], passes[1]), (passes[3], passes[2])):
        for a, b in zip(left["rows"], right["rows"], strict=True):
            trials.append(
                dict(
                    a=left["label"],
                    b=right["label"],
                    suite=a["suite"],
                    workload=a["workload"],
                    seed=a["seed"],
                    max_new_tokens=a["max_new_tokens"],
                    **differences(a, b),
                )
            )
            if a["seed"] is not None:
                continue
            x, y = a["token_ids"], b["token_ids"]
            idx = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
            if idx is None and len(x) != len(y):
                idx = min(len(x), len(y))
            greedy.append(
                dict(
                    a=left["label"],
                    b=right["label"],
                    suite=a["suite"],
                    workload=a["workload"],
                    identical=idx is None,
                    first_difference=idx,
                    lengths=[len(x), len(y)],
                    first_token_ids=None
                    if idx is None
                    else [s[idx] if idx < len(s) else None for s in (x, y)],
                )
            )
    memory = {}
    for key in passes[0]["memory"]:
        a, b = (mean(p["memory"][key] for p in passes if p["arm"] == arm) for arm in ARMS.values())
        memory[key] = dict(v3_mxfp8=a, v3_nvfp4=b, savings=a - b, savings_pct=100 * (1 - b / a))
    data = dict(
        order=ORDER,
        passes=passes,
        comparisons=comparisons,
        paired_trial_deltas=trials,
        phases=phases,
        greedy=greedy,
        memory=memory,
        prompt_source=str(PROMPT_SOURCE.relative_to(ROOT)),
        prompt_sha256=hashlib.sha256(PROMPT_SOURCE.read_bytes()).hexdigest(),
        phase_method="Exclude prefill token 0. Use tokens 1 to 63 for echo. Split boundary rounds by emitted token count.",
        memory_units="MLX bytes / 1e9. macOS ps RSS KiB * 1024 / 1e6. Savings = mean A minus mean B.",
    )
    save(run / "paired_bench.json", data)
    for label in ORDER:
        (run / (label + ".json")).unlink()
    return passes[0]["device"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Worker output directory")
    parser.add_argument("--worker", choices=ORDER)
    args = parser.parse_args()
    check_interpreter()
    if args.worker:
        do_pass(args.run, args.worker)
        return
    state = repository_state()
    run = EXP / "runs" / (utc().strftime("%Y%m%dT%H%M%SZ") + "-exp12a-nvfp4")
    run.mkdir(parents=True, exist_ok=False)
    runtime = dict(
        start=host(),
        repo_start=state,
        executable=sys.executable,
        target_snapshot=TARGET,
        drafter_snapshot=DRAFTER,
        config=SETTINGS,
        versions={k: version(k) for k in ("mlx", "mlx-vlm", "mlx-dspark")},
        workers=[],
        host_checks=[],
    )
    print(run, flush=True)
    try:
        save(run / "runtime.json", runtime)
        for label in ORDER:
            run_worker(run, Path(__file__).resolve(), label, label[0] == "B", runtime)
            runtime["device"] = read(run / (label + ".json"))["device"]
        combine(run)
    finally:
        runtime.update(bench_end=host(), repo_bench_end=repository_state())
        save(run / "runtime.json", runtime)


if __name__ == "__main__":
    main()
