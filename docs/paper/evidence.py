"""Check archived experiments. No inference, network, or model installation."""

import ast
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "experiments"
PROMPTS = ["short_code", "long_code", "math_reasoning", "chat_prose"]
LABELS = ["Short code", "Long code", "Math", "Chat"]
STOCK_LIST = (65536, "f473cac2f5cbeaac5a9b68f46be0811c10762fc5ebc171d4df3642a01d7dc0a1")
SOURCES = {}
VALUES = {}
CHARTS = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(pattern, selector):
    (path,) = (p.resolve() for p in ROOT.glob(pattern))
    SOURCES[str(path.relative_to(ROOT.parent))] = dict(
        sha256=digest(path), fields=selector
    )
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text()) if path.suffix == ".json" else path.read_text()


def near(a, b, clue, eps=1e-7):
    require(math.isclose(a, b, abs_tol=eps), f"{clue}: {a} vs {b}")


def pct(x):
    return f"{x:+.2f}%".replace("-", "−")


def ratio(a, b):
    return 100 * (b / a - 1)


def chart(key, title, labels, data, fmt, first, ref=0, mark=None):
    require(len(labels) == len(data), key)
    CHARTS[key] = dict(
        title=title, labels=labels, data=data, fmt=fmt, first=first, ref=ref, mark=mark
    )


def projection_results(record, prefix, block_count):
    """Compare shared input with the control in the same session."""
    require(
        record["rule"] == (
            "At least 3% less median verification time at width 8 on all three inputs, "
            "at most 2% more time at widths 1 and 6, and exact parity."
        ),
        "Experiment 05 rule",
    )
    repeated = prefix != "initial"
    arms = ["installed", "shared_input"]
    if repeated:
        arms.append("control_twin")
    else:
        require("control_twin" not in record["arm_names"], "initial session control")
    # A fast prompt cannot offset a slow one in the same session.
    rates = record["median_ms"]
    prompts = ("chat_prose", "short_code", "cold_glass")
    require(
        all(f"{prompt}/w8" in rates for prompt in prompts)
        and any(
            rates[f"{prompt}/w8"]["shared_input"] > 0.97 * rates[f"{prompt}/w8"]["installed"]
            for prompt in prompts
        ),
        "Experiment 05 per-prompt threshold",
    )
    tests = record["passes_speed"]
    require(len(tests) == 3 and not any(tests.values()), "Test 05 speed checks")
    result = []
    for label, prompt, key in [
        ("Chat", "chat_prose", "Chat"),
        ("Short code", "short_code", "Code"),
        ("Cold glass", "cold_glass", "Glass"),
    ]:
        row = record["median_ms"][prompt + "/w8"]
        blocks = [
            b for b in record["verification"] if b["case"] == prompt and b["width"] == 8
        ]
        require(
            len(blocks) == record["pairs"] == block_count
            and (not repeated or record["inner"] == 3),
            "Test 05 block count",
        )
        for arm in arms:
            for block in blocks if repeated else ():
                samples = block["samples"][arm]
                require(len(samples) == record["inner"], "Test 05 control calls")
                near(median(samples), block["ms"][arm], "Test 05 block median")
            near(
                median(b["ms"][arm] for b in blocks),
                row[arm],
                "Test 05 median across blocks",
            )
        name = prefix + key
        VALUES[name] = pct(ratio(row["installed"], row["shared_input"]))
        VALUES[name + "Base"] = f"{row['installed']:.2f}"
        if repeated:
            VALUES[name + "Control"] = pct(ratio(row["installed"], row["control_twin"]))
            VALUES[name + "Twin"] = f"{row['control_twin']:.2f}"
        result.append(
            [
                label,
                VALUES[name + "Base"],
                VALUES[name + "Twin"] if repeated else "—",
                f"{row['shared_input']:.2f}",
                VALUES[name],
            ]
        )
    return result


def part1():
    a = source(
        "10*/runs/unified_m3max.json",
        "I · protocol, arms.*.t{0,1}.{prompt}.runs, mean_tps, mean_ms_per_round, kl_visual.spotlights[0]",
    )
    require(
        a["protocol"]["prompts"] == PROMPTS
        and a["protocol"]["seeds_t1"] == [42, 137, 999]
        and a["protocol"]["max_new_tokens"] == 256
        and a["protocol"]["reasoning_effort"] == "none",
        "I protocol",
    )
    cli = source(
        "../bench/inkling-bench/inkling_bench/cli.py",
        "I · name of the default MLX target",
    )
    require('MODEL_DEFAULT = "thinkingmachines/Inkling-2-Mini"' in cli, "MLX model")
    quality = source(
        "../bench/inkling-bench/inkling_bench/quality.py",
        "I · definition of large disagreements",
    )
    require(
        "ref_top1_val = mx.take_along_axis(ref_logits, ref_top1[" in quality
        and "ref_at_cand = mx.take_along_axis(ref_logits, cand_top1[" in quality
        and "disagree_margin = ref_top1_val - ref_at_cand" in quality,
        "reference score gap",
    )
    template = source(
        "11*/scripts/bench_m3max_turbo2.py",
        "II · format_prompt, also used by the v3 benchmark",
    )
    require('reasoning_effort="none"' in template, "reasoning setting")
    ladder = template.split("def measure_verify_ladder(", 1)[1].split("return ladder", 1)[0]
    for kind, series in (("chain", "ts_c"), ("tree", "ts_t")):
        timer = ladder.split(f"{series} = []", 1)[1].split(f"{series}.sort()", 1)[0]
        require(
            "for it in range(10):" in timer
            and re.search(rf"if it >= 3:\s+{series}\.append\(dt_ms\)", timer)
            and f"{series}.sort()" in ladder
            and f'ladder["{kind}_ms"][str(M)] = round({series}[len({series}) // 2], 3)' in ladder,
            f"{kind} target timing",
        )
    runner = source(
        "10*/run_unified_bench.py",
        "I · reference build, drafter and precision settings",
    )
    tree = ast.parse(runner)
    thresholds = [
        int(n)
        for n in re.findall(r"F[.]set_packed[(]lm, True, min_keys=([0-9]+)[)]", runner)
    ]
    require(thresholds == [1024, 1024, 64], "packed attention settings")
    VALUES.update(keysBefore=f"{thresholds[1]:,}", keysAfter=thresholds[2])
    source("10*/README.md", "I · b12629 and b12649 source distinction")
    arms = a["arms"]
    keys = [
        "llama_b12629_ngram",
        "stock_mlx_no_draft",
        "stock_mlx_dspark",
        "fused_metal_no_draft",
        "fused_metal_dspark",
        "fused_metal_dflash2",
        "turbo_cand_a_bf16",
        "turbo_cand_b_head8",
        "turbo_cand_c_qvgo8",
        "naive_tb8_dflash2",
    ]
    require(set(arms) == set(keys), "I arms must exclude imported b12649")
    for k, name in zip(keys, "lsdfxcABCn"):
        for t in (0, 1):
            arm = arms[k][f"t{t}"]
            for prompt in PROMPTS:
                trials = arm[prompt]["runs"]
                require(len(trials) == t + 2, f"{k}/{prompt} trials")
                if name in ("B", "C") and t == 0:
                    VALUES[f"{name}_{prompt}"] = f"{arm[prompt]['tps']:.2f}"
                if name in "cABC" and t == 0:
                    require(
                        arm[prompt]["accept"]
                        == round(mean(x["accept"] for x in trials), 3),
                        "Figure 4 prompt ratio",
                    )
                    for run in trials:
                        require(
                            run["tokens"] == 256
                            and run["target_forwards"] == run["rounds"] + 1
                            and run["accept"]
                            == round(run["tokens"] / run["rounds"], 3),
                            "greedy output count or round ratio",
                        )
                near(
                    mean(x["tps"] for x in trials),
                    arm[prompt]["tps"],
                    k + prompt,
                    0.011,
                )
            if name in "cABC" and t == 0:
                require(
                    arm["mean_accept"]
                    == round(mean(arm[p]["accept"] for p in PROMPTS), 3),
                    "Figure 4 mean",
                )
            near(mean(arm[p]["tps"] for p in PROMPTS), arm["mean_tps"], k, 0.011)
            VALUES[name + str(t)] = f"{arm['mean_tps']:.2f}"
            if "mean_ms_per_round" in arm:
                near(
                    mean(arm[p]["ms_per_round"] for p in PROMPTS),
                    arm["mean_ms_per_round"],
                    k,
                    0.011,
                )
                VALUES[name + "ms" + str(t)] = f"{arm['mean_ms_per_round']:.2f}"
    for k, x, y in [("stockGain", "s", "d"), ("fusedGain", "f", "x")]:
        VALUES[k] = f"{float(VALUES[y + '0']) - float(VALUES[x + '0']):.2f}"
    top = arms[keys[8]]
    baseline = arms[keys[5]]
    ref = arms[keys[0]]
    require(
        ref["model"].endswith("Uncensored-AD-Q4_K.gguf")
        and "ngram-mod" in ref["label"],
        "baseline weights",
    )
    # Check the actual generator calls as well as the saved labels.
    (stock,) = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "report['arms']['stock_mlx_no_draft']"
    ]
    require(
        '"--spec-type", "ngram-mod"' in runner
        and "no drafter" in arms[keys[1]]["label"]
        and ast.unparse(stock.func) == "_run_arm"
        and all(
            ast.unparse(fn.body.func) == "greedy_generate" for fn in stock.args[2:4]
        )
        and all(
            run["rounds"] == run["tokens"] == run["target_forwards"]
            for p in PROMPTS
            for run in arms[keys[1]]["t0"][p]["runs"]
        ),
        "baseline drafting settings",
    )
    greedy = [x for p in PROMPTS for x in baseline["t0"][p]["runs"]]
    require(all(0 <= x["tree_rounds"] <= x["rounds"] for x in greedy), "branch count")
    caps = [
        int(re.search(r"cap=(\d+)", arms[k]["label"])[1]) for k in (keys[5], keys[-1])
    ]
    require(caps == [7, 3], "different draft limits")
    # A, B and C use the same greedy and sampled generators.
    functions = {"_dflash_t0", "_dflash_t1_tree", "_dflash_t1_chain"}
    draft_limits = {
        fn.name: ast.literal_eval(kw.value)
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef) and fn.name in functions
        for call in ast.walk(fn)
        if isinstance(call, ast.Call)
        for kw in call.keywords
        if kw.arg == "max_draft_tokens"
    }
    settings = {
        call.args[0].value: [ast.unparse(arg) for arg in call.args[2:4]]
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and ast.unparse(call.func) == "_run_arm"
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value in keys[6:9]
    }
    require(
        draft_limits == dict.fromkeys(functions, caps[0])
        and settings == dict.fromkeys(keys[6:9], ["_dflash_t0", "_dflash_t1_tree"]),
        "finalist draft settings",
    )
    limits = [int(re.search(r"cap=(\d+)", arms[keys[i]]["label"])[1]) for i in (2, 4)]
    require(limits == [5, 5], "DSpark draft limit")
    VALUES["dsCap"] = limits[0]
    counts = a["protocol"]["prompt_token_counts"]
    rates = {p: mean(x["e2e_tps"] for x in top["t0"][p]["runs"]) for p in PROMPTS}
    long1, long2 = top["t0"]["long_code"]["runs"]
    short = top["t0"]["short_code"]["runs"]
    chain = arms[keys[6]]["t1_chain"]
    near(
        mean(chain[p]["tps"] for p in PROMPTS),
        chain["mean_tps"],
        "other sampling path",
        0.011,
    )
    VALUES.update(
        rounds=sum(x["rounds"] for x in greedy),
        branches=sum(x["tree_rounds"] for x in greedy),
        cap=caps[0],
        cap8=caps[1],
        e2e=f"{mean(rates.values()):.2f}",
        long1=f"{long1['e2e_tps']:.2f}",
        long2=f"{long2['e2e_tps']:.2f}",
        e2eLong=f"{rates['long_code']:.2f}",
        longDecode=f"{top['t0']['long_code']['tps']:.2f}",
        shortMean=f"{top['t0']['short_code']['tps']:.2f}",
        short1=f"{short[0]['tps']:.2f}",
        short2=f"{short[1]['tps']:.2f}",
        longPartI=f"{counts['long_code']:,}",
        promptLengths=", ".join(
            ("and " if p == PROMPTS[-1] else "") + f"{label.lower()} {counts[p]:,}"
            for label, p in zip(LABELS, PROMPTS)
        ),
        chainA=f"{chain['mean_tps']:.2f}",
        stockCost=f"{float(VALUES['dms0']) - float(VALUES['sms0']):.2f}",
        fusedCost=f"{float(VALUES['xms0']) - float(VALUES['fms0']):.2f}",
    )
    require(0 < VALUES["branches"] < VALUES["rounds"], "mixed greedy branches")
    # The summaries average rounded prompt rates. Keep the same precision and clock.
    for key, result in (
        ("B0", "BRoundOnly"),
        ("C0", "CRoundOnly"),
        ("shortMean", "shortRoundOnly"),
    ):
        VALUES[result] = f"{float(VALUES[key]) * 255 / 256:.2f}"
    VALUES["chat"] = f"{top['t0']['chat_prose']['tps']:.2f}"
    chart(
        "11",
        "Candidate C · output tokens per second",
        LABELS,
        [[top[t][p]["tps"] for t in ("t0", "t1")] for p in PROMPTS],
        ".2f",
        ["Greedy", "Sampled"],
        100,
    )
    chart(
        "12",
        "Time per greedy round · ms",
        ["Stock MLX", "Fused Metal"],
        [
            [arms[keys[i]]["t0"]["mean_ms_per_round"] for i in pair]
            for pair in [(1, 2), (3, 4)]
        ],
        ".2f",
        ["Alone", "DSpark"],
    )
    spot = a["kl_visual"]["spotlights"][0]
    require(
        spot["prefix_text"] == "Looped transformers de"
        and spot["actual_next_text"] == "couple",
        "prefix",
    )
    dist = spot["distributions"]
    for model, word in (
        ("stock_bf16", "compose"),
        ("naive_tb8", "coding"),
        ("cand_c_qvgo8", "compose"),
    ):
        require(
            max(dist[model], key=lambda row: row["prob"])["text"] == word,
            f"first choice in fixed passage for {model}",
        )
    chart(
        "13",
        "Next token · probability (%)",
        ["Stock bf16", "Broad 8-bit", "Candidate C"],
        [
            [
                100 * next(x["prob"] for x in dist[k] if x["text"] == word)
                for word in ("compose", "coding")
            ]
            for k in ("stock_bf16", "naive_tb8", "cand_c_qvgo8")
        ],
        ".2f",
        ["compose", "coding"],
    )
    # Figure 4 gives each prompt equal weight. Each prompt has two greedy runs.
    rounds_only = mean(
        (run["tokens"] - 1) / run["rounds"]
        for p in PROMPTS
        for run in top["t0"][p]["runs"]
    )
    VALUES.update(
        cPerRound=f"{top['t0']['mean_accept']:.2f}", cPerRoundOnly=f"{rounds_only:.2f}"
    )
    chart(
        "14",
        "Greedy output · tokens per round",
        ["DFlash 2", "A · Turbo", "B · Output layer", "C · Attention"],
        [[arms[keys[i]]["t0"]["mean_accept"]] for i in [5, 6, 7, 8]],
        ".2f",
        ["Tokens"],
    )
    q = source(
        "06*/runs/turbo_quality*.json",
        "I · candidates.C_head_qvgo8_gs32_turbo.tier2.by_width.M=8",
    )
    w = q["candidates"]["C_head_qvgo8_gs32_turbo"]["tier2"]["by_width"]["M=8"]
    VALUES.update(
        positions=w["positions"],
        flips=w["top1_mismatches"],
        large=w["large_margin_mismatches"],
        kl=f"{w['kl_mean']:.6f}",
        klMax=f"{w['kl_max']:.6f}",
        largest=f"{w['max_disagree_margin']:.2f}",
    )
    t = source("06*/runs/turbo_tier4*.json", "I · arms.C.capability.tasks")["arms"][
        "C"
    ]["capability"]
    VALUES["tasks"] = f"{sum(x['passed'] for x in t['tasks'])}/{len(t['tasks'])}"
    require(VALUES["tasks"] == t["score"] == "22/22", "C tasks")
    config = source("06*/README.md", "I · A/B/C configurations and quality limits")
    require(
        "Candidate B + 8-bit" in config
        and "`q_proj`, `v_proj`, `gate_proj`, `o_proj` across attention layers" in config,
        "selected weights in C",
    )
    r = source("02*/runs/council_stock_oracle.json", "I · long_code_divergence_replay")[
        "long_code_divergence_replay"
    ]
    require(
        r["256"]["position"] == r["512"]["position"]
        and r["256"]["control_token"] == r["512"]["control_token"],
        "replay",
    )
    VALUES.update(
        rank1=r["256"]["control_rank"],
        rank2=r["512"]["control_rank"],
        pos=r["512"]["position"],
    )
    comp = source(
        "03*/runs/*confirm.json",
        "I · start, end, median_ms.chat_prose/w8 and verify_speed_gate",
    )
    for filename, fragment in (
        ("planner.rs", "r.rows.checked_mul(l.top_k)"),
        ("shaders.py", "u += groups.z"),
    ):
        key = "native/fixed_grid/" + filename
        program = source(
            "../bench/inkling-bench/" + key,
            "I · scheduling slots and expert groups per slot",
        )
        require(
            fragment in program
            and comp["source_sha256"][key]
            == hashlib.sha256(program.encode()).hexdigest(),
            "Test 03 scheduling code",
        )
    times = comp["median_ms"]["chat_prose/w8"]
    VALUES.update(
        inst=f"{times['installed']:.2f}", compact=f"{times['compact_fixed']:.2f}"
    )
    initial = source(
        "05*/runs/fused_projections_m3max.json",
        "I · Experiment 05 first session, one control and 12 blocks per prompt",
    )
    trial = source(
        "05*/runs/*confirm.json",
        "I · start, end, passes_speed, verification samples by block and median_ms at width 8",
    )
    require(
        datetime.fromisoformat(comp["start"])
        < datetime.fromisoformat(comp["end"])
        < datetime.fromisoformat(initial["start"])
        < datetime.fromisoformat(initial["end"])
        < datetime.fromisoformat(trial["start"])
        < datetime.fromisoformat(trial["end"]),
        "Test 03 and Test 05 control sessions",
    )
    twin = source(
        "../bench/inkling-bench/inkling_bench/bench_projections.py",
        "I · repeated installed control in Test 05",
    )
    require(
        'actual = "installed" if a == "control_twin" else a' in twin, "repeated control"
    )
    ac = source(
        "05*/runs/*_ac.json",
        "I · Test 05 on AC power, controls, sample medians and shared input at width 8",
    )
    require(
        datetime.fromisoformat(trial["end"]) < datetime.fromisoformat(ac["start"]),
        "Test 05 session order",
    )
    VALUES.update(
        controlBlocks=trial["pairs"], controlCalls=trial["inner"], acBlocks=ac["pairs"]
    )
    VALUES["packSaving"] = f"{-ratio(times['installed'], times['compact_fixed']):.1f}%"
    require(comp["verify_speed_gate"] is False, "Test 03 speed check")
    VALUES["initialBlocks"] = initial["pairs"]
    for record, prefix, blocks in [
        (initial, "initial", 12), (trial, "join", 15), (ac, "ac", 10)
    ]:
        VALUES[prefix + "Rows"] = projection_results(record, prefix, blocks)
    require(
        VALUES["initialChat"].startswith("+")
        and all(row[-1].startswith("−") for row in VALUES["initialRows"][1:])
        and VALUES["joinChat"].startswith("−")
        and all(row[-1].startswith("+") for row in VALUES["joinRows"][1:])
        and all(row[-1].startswith("+") for row in VALUES["acRows"]),
        "Test 05 direction across prompts and sessions",
    )
    VALUES.update(
        joinGlassSpread=VALUES["joinGlassControl"].lstrip("+−"),
        acGlassSpread=VALUES["acGlassControl"].lstrip("+−"),
        joinChatSpread=VALUES["joinChatControl"].removeprefix("−"),
        joinCodeSpread=VALUES["joinCodeControl"].removeprefix("−"),
        joinChatCut=VALUES["joinChat"].removeprefix("−"),
        acChatSpread=VALUES["acChatControl"].removeprefix("−"),
        acCodeSpread=VALUES["acCodeControl"].lstrip("+−"),
    )
    schedule = source("03*/README.md", "I · width, route slots per tile and speed rule")
    require(
        "At width 8, the compact schedule cuts per-output-tile route slots from 64 to 32"
        in schedule,
        "expert schedule",
    )
    report = source("05*/README.md", "I · projection tests and AC session")
    require(
        "fused_projections_m3max_ac.json` — Session 3 on AC power" in report,
        "AC session",
    )


def check_greedy_sources(tree):
    """Check the distinct inputs to the two pairs of columns in Table 2."""
    assignments = {
        ast.unparse(node.targets[0]): node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and len(node.targets) == 1
    }
    summary = assignments["t0_per[k]"]
    fields = {
        ast.literal_eval(k): ast.unparse(v)
        for k, v in zip(summary.keys, summary.values)
    }
    for version, arm in [(2, "a"), (3, "b")]:
        runs = f"t0_{arm}_runs"
        require(
            fields[f"turbo{version}_accept"] == f"{runs}[0][k]['mean_accept']"
            and ast.unparse(assignments[f"{arm}_toks"]) == f"{runs}[0][k]['token_ids']",
            "first run supplies token ratios and split positions",
        )
        require(
            fields[f"turbo{version}_ms_rd"]
            == f"round(float(np.mean([r[k]['ms_rd'] for r in {runs}])), 2)",
            "round times must average both runs",
        )


def check_switches(script, config):
    """Read the benchmark's assignments, independent of its descriptive header."""
    tree = ast.parse(script)
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    check_greedy_sources(tree)
    arm = functions["set_arm"]
    loads = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "load_target"
    ]
    require(len(loads) == 1 and loads[0].lineno < arm.lineno, "shared target")
    (split,) = [stmt for stmt in arm.body if isinstance(stmt, ast.If)]
    require(ast.unparse(split.test) == "arm == 'A'", "benchmark order")

    def settings(block):
        result = {}
        for stmt in block:
            require(
                isinstance(stmt, ast.Assign) and len(stmt.targets) == 1,
                "unexpected arm operation",
            )
            dest = stmt.targets[0]
            require(
                isinstance(dest, ast.Subscript)
                and ast.unparse(dest.value) == "os.environ",
                "arm switch",
            )
            result[ast.literal_eval(dest.slice).removeprefix("MLX_DSPARK_").lower()] = (
                float(ast.literal_eval(stmt.value))
            )
        return result

    a, b = settings(split.body), settings(split.orelse)
    keys = {
        "frspec",
        "metal_tree",
        "dcut_tau_t0",
        "dcut_tau_t1",
        "dcut_gamma_t0",
        "dcut_gamma_t1",
    }
    require(
        set(a) == set(b) == keys and all(b[k] == config[k] for k in keys),
        "D-Cut settings or arm switches",
    )
    require(
        a["frspec"] == a["metal_tree"] == 0 and b["frspec"] == b["metal_tree"] == 1,
        "draft switches",
    )
    require(
        a["dcut_gamma_t0"] == a["dcut_gamma_t1"] == b["dcut_gamma_t0"] == 1
        and b["dcut_gamma_t1"] > 1,
        "D-Cut depth",
    )
    for t in [0, 1]:
        for label, row in [("v2", a), ("v3", b)]:
            VALUES[f"{label}Tau{t}"] = f"{row[f'dcut_tau_t{t}']:.2f}"
    VALUES["gamma"] = b["dcut_gamma_t1"]
    VALUES["vocab"] = f"{config['frspec_v']:,}"


def check_chat(stops):
    audit = source(
        "11*/runs/*chat-diagnosis/denominator_audit.json",
        "II · context_tokens, prefix, methodology, fixed-width target and expert samples",
    )
    data = source(
        "11*/runs/*chat-diagnosis/funnel_and_stages.json",
        "II · greedy chat output IDs, terminal events and uncut replays",
    )
    (chat,) = [
        r
        for r in data["runs"]
        if r["workload"] == "chat_prose" and r["temperature"] == 0
    ]
    rounds = chat["rounds"]
    emitted = [e["token"] for r in rounds for e in r["events"] if e["emitted"]]
    require(
        [chat["prefill_token"]["token"], *emitted] == chat["token_ids"],
        "chat emissions",
    )
    require(len(audit["tree_tokens"]) == 8, "fixed-width chat tree")
    require(
        "Eleven interleaved samples after two warmups" in audit["methodology"],
        "chat warm-ups",
    )
    code = source(
        "11*/scripts/diagnose_chat_throughput.py",
        "II · sample_times and components for the expert replay",
    )
    timer = code.split("def sample_times(", 1)[-1].split("@contextmanager", 1)[0]
    require(
        "repeats=9" in timer and "range(repeats+2)" in timer
        and re.search(r"if i>=2:\s+ts.append\(elapsed\)", timer)
        and "mega_moe_48_ms=sample_times(mega)" in code,
        "expert replay warm-ups",
    )
    for width in ("4", "8"):
        timing = audit["ladder"]["masked"][width]
        samples = timing["samples_ms"]
        require(len(samples) == 11, "isolated mask sample count")
        near(median(samples), timing["median_ms"], "isolated mask median")
        VALUES["mask" + width] = f"{median(samples):.2f}"
        replay = audit["component_timings"]["mask" + width]["mega_moe_48_ms"]
        times = replay["samples_ms"]
        require(len(times) == 9, "expert replay sample count")
        near(median(times), replay["median_ms"], "expert replay median")
        VALUES["moe" + width] = f"{median(times):.2f}"
    context = audit["prefix"]
    lengths = [
        n for n in range(1, len(context)) if context[-n:] == chat["token_ids"][:n]
    ]
    require(
        len(lengths) == 1 and len(context) == audit["context_tokens"], "chat context"
    )
    output = lengths[0]
    matched = [r for r in rounds if r["events"][-1]["cut_match"]]
    require(
        len(rounds) == sum(stops.values())
        and len(matched) == stops["matching_child_masked"],
        "chat trace counts",
    )
    for r in matched:
        end = r["events"][-1]
        replay = r["uncut_replay"]
        require(
            end["emitted"]
            and not end["accepted"]
            and not end["active_match"]
            and replay["masked_emitted"] == len(r["events"])
            and replay["uncut_emitted"] > replay["masked_emitted"],
            "chat emission and replay",
        )
    VALUES.update(
        chatPrefix=len(context), chatPrompt=len(context) - output, chatOutput=output
    )


def part2():
    old = source("11*/runs/m3max_turbo2_final.json", "II · t0.turbo2_mean_tps")
    VALUES["earlier"] = f"{old['t0']['turbo2_mean_tps']:.2f}"
    v = source(
        "11*/runs/m3max_turbo3_final.json",
        "II · timestamp, parity, t0_summary and t1_summary including per_workload and match_stats",
    )
    require(
        v["timestamp"].startswith("2026-11-29")
        and set(v["parity"]) == {"W8_act4", "W12_act6"}
        and all(z["logits_max_abs"] == 0 for z in v["parity"].values()),
        "II kernel checks",
    )
    for t in (0, 1):
        s = v[f"t{t}_summary"]
        for k in ("turbo2_tps", "turbo3_tps", "turbo2_ms_rd", "turbo3_ms_rd"):
            near(mean(s["per_workload"][p][k] for p in PROMPTS), s[k], k, 0.011)
            VALUES[k + str(t)] = f"{s[k]:.2f}"
        near(
            ratio(s["turbo2_tps"], s["turbo3_tps"]),
            s["gain_pct"],
            "v3 mean gain",
            0.015,
        )
        VALUES["gain" + str(t)] = pct(s["gain_pct"])
    for key, prompt in [("Chat", "chat_prose"), ("Code", "long_code")]:
        row = v["t1_summary"]["per_workload"][prompt]
        near(
            ratio(row["turbo2_tps"], row["turbo3_tps"]),
            row["gain_pct"],
            "sampled gain on " + prompt,
            0.015,
        )
        VALUES["sampled" + key] = pct(row["gain_pct"])
    long = v["t0_summary"]["per_workload"]["long_code"]
    VALUES.update(
        longMs2=f"{long['turbo2_ms_rd']:.2f}",
        longMs3=f"{long['turbo3_ms_rd']:.2f}",
        longTokens=f"{long['turbo2_accept']:.2f}",
    )
    VALUES["chatMs3"] = (
        f"{v['t0_summary']['per_workload']['chat_prose']['turbo3_ms_rd']:.2f}"
    )
    near(long["turbo2_accept"], long["turbo3_accept"], "long code mean")
    chart(
        "21",
        "Change in decode speed · v3 vs v2 (%)",
        LABELS,
        [
            [v[t + "_summary"]["per_workload"][p]["gain_pct"] for t in ("t0", "t1")]
            for p in PROMPTS
        ],
        "+.2f",
        ["Greedy", "Sampled"],
    )
    for p in PROMPTS:
        z = v["t0_summary"]["per_workload"][p]
        for ver in (2, 3):
            VALUES[f"v{ver}_{p}"] = f"{z[f'turbo{ver}_tps']:.2f}"
        VALUES[p] = " | ".join(
            f"{z[f'turbo{ver}_{key}']:.2f}"
            for key in ("ms_rd", "accept")
            for ver in (2, 3)
        )
        VALUES["prefix" + p] = v["t0_summary"]["match_stats"][p]["exact_prefix"]
    replay = source(
        "11*/runs/*code-replay.json.gz", "II · splits and token IDs on 30 November"
    )
    require(replay["timestamp"].startswith("2026-11-30"), "code replay date")
    for p in PROMPTS:
        stats = v["t0_summary"]["match_stats"][p]
        if p in replay["splits"]:
            require(
                stats["first_diff_pos"]
                == stats["exact_prefix"]
                == replay["splits"][p]["archived_index"],
                "replay position and first-run split",
            )
        else:
            require(
                stats == {"first_diff_pos": None, "exact_prefix": 256},
                "unsplit greedy prefix",
            )
    anchor = source(
        "14*/runs/*/stock-base.json",
        "II and III · saved input IDs and the external chat example",
    )
    external = {
        p["workload"]: p["messages"]
        for p in anchor["prompts"]
        if p["suite"] == "external"
    }
    require(
        len(external) == 4
        and "cold drinking glass" in external["cold_glass"][0]["content"],
        "external chat example",
    )
    recorded = {
        x["workload"]: x["ids"] for x in anchor["prompts"] if x["suite"] == "anchor"
    }
    code_rows = [x for x in replay["rows"] if x["workload"] == "long_code"]
    require(
        {r["arm"] for r in code_rows} == {"v2", "v3"}
        and all(r["prompt_ids"] == recorded[r["workload"]] for r in replay["rows"])
        and len(recorded["long_code"]) > int(VALUES["longPartI"].replace(",", "")),
        "code prompt in replay and later benchmark",
    )
    VALUES["longPartII"] = f"{len(recorded['long_code']):,}"
    stock = source(
        "11*/runs/*code-stock-scores.json",
        "II · prefill_chunk and scores.*.disagreements on each recorded prefix",
    )
    require(stock["prefill_chunk"] == 512, "reference chunk")
    VALUES["referenceChunk"] = stock["prefill_chunk"]
    for prompt in PROMPTS[:2]:
        seq = {r["arm"]: r["ids"] for r in replay["rows"] if r["workload"] == prompt}
        idx = next(i for i, (a, b) in enumerate(zip(seq["v2"], seq["v3"])) if a != b)
        split = replay["splits"][prompt]
        require(
            idx == VALUES["prefix" + prompt] == split["first_diff_index"],
            prompt + " prefix",
        )
        VALUES["first" + prompt] = idx + 1
        for version in ("v2", "v3"):
            VALUES[version + prompt] = split["token_text"][version].strip()
            (record,) = [
                r for r in stock["rows"] if r["arm"] == version and r["case"] == prompt
            ]
            errors = stock["scores"][record["score_key"]]["disagreements"]
            require(
                len(seq[version]) == 256 and errors[0]["position"] < idx + 1,
                "replay scope",
            )
            if version == "v3":
                (item,) = [x for x in errors if x["position"] == idx + 1]
                require(
                    item["actual"] == seq["v3"][idx] and item["top"] == seq["v2"][idx],
                    "stock preference",
                )
    script = source(
        "11*/scripts/bench_m3max_turbo3.py",
        "II · version switches, schedule, round means, first-run ratios and token comparisons",
    )
    check_switches(script, v["turbo"])
    source(
        "11*/scripts/replay_code.py",
        "II · token text from the first split in the replay",
    )
    provenance = source(
        "11*/runs/*chat-diagnosis/runtime.json",
        "II · archive_reproduction and source_manifest for the two runs and scripts",
    )
    manifest = provenance["source_manifest"]
    for suffix in (
        "m3max_turbo3_final.json",
        "code-replay.json.gz",
        "bench_m3max_turbo3.py",
        "replay_code.py",
    ):
        (path,) = [k for k in manifest if k.endswith(suffix)]
        require(manifest[path] == SOURCES[path]["sha256"], "dated input hash " + suffix)

    short = v["t0_summary"]["per_workload"]["short_code"]
    # Infer the unique denominator at this output length from the saved ratio.
    choices = [n for n in range(1, 257) if round(256 / n, 3) == short["turbo3_accept"]]
    require(len(choices) == 1, "short-code round count")
    VALUES.update(shortRounds=choices[0], shortRatioOnly=f"{255 / choices[0]:.2f}")
    for ver in (2, 3):
        VALUES[f"tokens{ver}"] = f"{short[f'turbo{ver}_accept']:.2f}"
    source(
        "11*/README.md",
        "II · November 30 code replay, stock next-token choices and visible answers",
    )
    tasks = source(
        "11*/runs/*quality/tier4-visible.json", "II · passed on visible answers only"
    )
    VALUES["visible"] = f"{sum(x['passed'] for x in tasks.values())}/{len(tasks)}"
    d = source(
        "11*/runs/dcut*.json", "II · ladder_ctx128.chain_ms and components_m8_ms"
    )["ladder_ctx128"]
    require(d["ctx_len"] == 128, "target timing input length")
    chart(
        "22",
        "Target time at 128 context tokens · ms",
        [f"{x} rows" for x in (2, 4, 6, 8)],
        [[d[k + "_ms"][str(x)] for k in ("chain", "tree")] for x in (2, 4, 6, 8)],
        ".2f",
        ["Chain", "Tree"],
    )
    for i in [1, 8]:
        for short, key in (("expert", "moe48_extrouter"), ("head", "lm_head")):
            VALUES[short + str(i)] = f"{d['components_m8_ms'][f'{key}_M{i}']:.3f}"
    probe = source(
        "11*/runs/*chat-diagnosis/summary.json",
        "II · ladder_medians_ms.masked and component_medians_ms",
    )
    stops = source(
        "11*/runs/*chat-followup/summary.json", "II · funnel.greedy_archive.chat_prose"
    )["funnel"]["greedy_archive"]["chat_prose"]
    check_chat(stops)
    VALUES.update(
        chatRounds=sum(stops.values()),
        masked=stops["matching_child_masked"],
        early=sum(stops.values()) - stops["full_depth_bonus"],
    )
    for width in ["4", "8"]:
        require(
            VALUES["mask" + width]
            == f"{probe['ladder_medians_ms']['masked'][width]:.2f}",
            "isolated check and summary",
        )
        require(
            VALUES["moe" + width]
            == f"{probe['component_medians_ms']['mask' + width]['mega_moe_48_ms']:.2f}",
            "expert replay and summary",
        )
    report = source(
        "11*/runs/m3max_optimization_roadmap_graph.html",
        "II · archived report only, section 3, M=8 context table",
    )
    body = report.split("3. Context-Length Scaling")[1].split("</tbody>")[0]
    rows = [
        re.findall(r"<td[^>]*>([^<]+)</td>", r)
        for r in body.split("<tbody>")[1].split("<tr")[1:]
    ]
    require(len(rows) == 5 and all(len(x) == 7 for x in rows), "context report shape")
    chart(
        "23",
        "Cache size · MB at each context length",
        [x[0].split()[0] + " tokens" for x in rows],
        [[int(x[k].split()[0]) for k in (2, 4)] for x in rows],
        ".0f",
        ["bf16", "KV8"],
    )
    for i, row in enumerate(rows):
        VALUES[f"context{i}"] = " | ".join([row[0].split()[0], row[1], row[3]])
    VALUES.update(
        contextRows=[" | ".join([r[0].split()[0], r[1], r[3]]) for r in rows],
        shortest=rows[0][0].split()[0],
        shortKV=rows[0][3],
        ctx0=rows[0][1],
        ctx1=rows[-1][1],
        ctx8=rows[-1][3],
        cachepct=f"{-ratio(*CHARTS['23']['data'][-1]):.0f}%",
    )


def coverage_checks(offline):
    """Recalculate the amended comparisons from counts before and after prompt processing."""
    plan = source(
        "15*/runs/*/f1_f2_preregistration.json",
        "III · original coverage and candidate rules and reference list",
    )
    require(
        offline["preregistration"] == plan
        and plan["sizes"] == {"candidates": [32768, 49152], "reference_only": [24576]}
        and plan["size_choice"] == (
            "32,768 if F1 and F2 pass at 32,768; else 49,152 if F1 and F2 pass at "
            "49,152; else NO-GO (no candidate is wired)"
        )
        and plan["reference_list"].startswith("stock_frspec_65536 ")
        and "merged coverage(stock_frspec_65536) on S1, S2 and S3" in plan["F1_rule"]
        and "static coverage(stock 65k) on S1 and S2" in plan["F1_rule"],
        "original coverage rules",
    )
    sets = offline["sets"]
    mixed = sets["S2_code_math"]
    groups = [
        ("Chat mix", "S1_teacher_cache", sets["S1_teacher_cache"]),
        ("Mixed set", "S2_code_math", mixed),
        ("Code alone", "S2_code_alone", mixed["by_kind_code"]),
        ("Multilingual", "S3_multilingual", sets["S3_multilingual"]),
    ]
    verdicts = offline["F1_amended"]["verdicts"]
    old, new = "stock_frspec_65536", "empirical_49152"
    VALUES.update(
        mixedTokens=f"{mixed['lists'][old]['gen']:,}",
        mixedOldHits=f"{mixed['lists'][old]['static']:,}",
        mixed32Hits=f"{mixed['lists']['empirical_32768']['static']:,}",
    )
    rows = []
    hits = []
    for label, key, group in groups:
        records = group["lists"]
        total = records[old]["gen"]
        require(
            total > 0 and total == group.get("generated_tokens", total),
            "coverage denominator",
        )
        for name, decision in verdicts.items():
            for metric in ("static", "merged"):
                for row in (records[name], records[old]):
                    require(
                        row["gen"] == total
                        and 0 <= row["static"] <= row["merged"] <= total,
                        "coverage totals",
                    )
                    near(
                        row[metric] / total, row[metric + "_cov"], metric + " coverage"
                    )
                if key == "S3_multilingual" and metric == "static":
                    continue
                require(
                    decision["checks"][f"{key}_{metric}"]
                    == (records[name][metric] >= records[old][metric]),
                    "coverage decision",
                )
        for metric, caption in (("static", "Before"), ("merged", "After")):
            if key == "S3_multilingual" and metric == "static":
                continue
            rates = [f"{records[name][metric] / total:.3%}" for name in (old, new)]
            rows.append([f"{label} · {caption}", f"{total:,}", *rates])
            hits.append([f"{label} · {caption}", f"{total:,}",
                         *(f"{records[name][metric]:,}" for name in (old, new))])
            if key == "S2_code_alone":
                VALUES["codeTokenTotal"] = f"{total:,}"
                VALUES["codeOld" + caption], VALUES["codeNew" + caption] = rates
    for name, decision in verdicts.items():
        require(
            decision["pass_"] == all(decision["checks"].values()), "coverage verdict"
        )
        # The added code-only condition did not reverse a coverage decision.
        without_code = all(
            passed for key, passed in decision["checks"].items()
            if not key.startswith("S2_code_alone")
        )
        require(without_code == decision["pass_"], "code-only coverage effect")
    # This subset contributes to the mixed set but has no separate pass criterion.
    fmt = mixed["by_kind_struct"]["lists"]
    for name in (old, new):
        for field in ("gen", "static", "merged"):
            require(
                sum(
                    mixed["by_kind_" + k]["lists"][name][field]
                    for k in ("code", "math", "struct")
                )
                == mixed["lists"][name][field],
                "mixed coverage counts",
            )
    require(fmt[old]["gen"] == fmt[new]["gen"], "format coverage denominator")
    VALUES.update(
        coverageTests=rows,
        coverageHits=hits,
        formatSize=fmt[old]["gen"],
        formatOldMiss=fmt[old]["gen"] - fmt[old]["merged"],
        formatNewMiss=fmt[new]["gen"] - fmt[new]["merged"],
    )


def candidate_positions(offline):
    """Rebuild exact-match rates from counts, including all component groups."""
    population = offline["sets"]["S1_teacher_cache"]
    mixed = offline["sets"]["S2_code_math"]
    require(
        all(
            sum(mixed["by_kind_" + kind][metric] for kind in ("code", "math", "struct"))
            == mixed[metric]
            for metric in ("sequences", "spans")
        )
        and mixed["by_kind_struct"]["spans"]
        == mixed["by_kind_struct"]["sequences"]
        == 4,
        "mixed set composition",
    )
    VALUES["formatSamples"] = mixed["by_kind_struct"]["sequences"]
    coverage = population["lists"]
    subsets = [population["by_category_" + kind] for kind in ("chat", "anchor")]
    VALUES["coverageTokens"] = f"{population['generated_tokens']:,}"
    for label, key in (
        ("oldCoverage", "stock_frspec_65536"),
        ("newCoverage", "empirical_49152"),
    ):
        row = coverage[key]
        require(
            row["gen"] == coverage["stock_frspec_65536"]["gen"], "shared coverage set"
        )
        near(row["static"] / row["gen"], row["static_cov"], "static coverage")
        require(
            row["gen"] == population["generated_tokens"]
            and all(
                sum(group["lists"][key][metric] for group in subsets) == row[metric]
                for metric in ("gen", "static")
            ),
            "coverage groups",
        )
        VALUES[label] = f"{row['static_cov']:.2%}"
    counts = []
    for label, group in zip(
        ("Chat", "Structured tasks", "Both"), [*subsets, population]
    ):
        old, new = (
            group["lists"][key] for key in ("stock_frspec_65536", "empirical_49152")
        )
        require(old["gen"] == new["gen"], "coverage groups")
        counts.append(
            [label, f"{old['gen']:,}", f"{old['static']:,}", f"{new['static']:,}"]
        )
    VALUES["coverageRows"] = counts
    trial = offline["F2"]
    inputs = trial["groups"]
    gens = inputs["gens-base"]
    groups = {
        "chat_S1": [inputs["s1-" + m]["S1|ALL"] for m in ("base", "uncensored")],
        "code_math_S2": [gens["S2|ALL"]],
        "code_S2": [gens["S2|code"]],
        "math_S2": [gens["S2|math"]],
        "multilingual_S3": [gens["S3|ALL"]],
    }
    for name, rates in trial["table"].items():
        for split, categories in [
            (gens["S2|ALL"], [gens["S2|" + k] for k in ("code", "math", "struct")]),
            (gens["S3|ALL"], [gens["S3|native"], gens["S3|ascii_prompt"]]),
            *[
                (dataset["S1|ALL"], [dataset["S1|chat"], dataset["S1|anchor"]])
                for dataset in (inputs["s1-base"], inputs["s1-uncensored"])
            ],
        ]:
            for key in ("rows", "exact"):
                require(
                    sum(group[name][key] for group in categories) == split[name][key],
                    f"position totals for {name}",
                )
        for metric, datasets in groups.items():
            n = sum(ds[name]["rows"] for ds in datasets)
            hits = sum(ds[name]["exact"] for ds in datasets)
            require(
                n == sum(ds["stock_frspec_65536"]["rows"] for ds in datasets),
                "same positions for each shortlist",
            )
            near(hits / n, rates[metric], f"position match for {metric}")
    manifest = source(
        "14*/runs/*/corpus_manifest.json", "III · prompt categories in the chat mix"
    )
    require(
        any(
            x["category"] == "anchor"
            and "JSON" in x["prompt"]
            and x["id"] in manifest["cache"]
            for x in manifest["rows"]
        ),
        "chat mix",
    )
    scorer = source(
        "15*/scripts/f2_worker.py",
        "III · switch threshold and automatic matches in the scoring loop",
    )
    require(
        "rows = [j for j in range(CAP) if pos + 1 + j < b]" in scorer
        and "pos = pos + n_acc + 1" in scorer
        and 'X["rows"] += 1' in scorer,
        "drafter row accounting",
    )
    require(
        "fallback = int((~is_ascii[prompt]).sum()) * 20 > len(prompt)" in scorer,
        "fallback threshold",
    )
    old, new = [
        gens["S3|ALL"][key] for key in ("stock_frspec_65536", "empirical_49152")
    ]
    require(old["fallback_rows"] == new["fallback_rows"], "fallback position counts")
    multilingual = offline["sets"]["S3_multilingual"]
    ascii_count = multilingual["ascii_prompts_nonascii_output"]["sequences"]
    require(
        ascii_count + multilingual["native_prompts"]["sequences"]
        == multilingual["sequences"]
        and all(x["fallback_rows"] == 0 for x in gens["S3|ascii_prompt"].values()),
        "multilingual prompt groups",
    )
    fallback = old["fallback_rows"]
    scored = old["rows"] - fallback
    VALUES.update(
        nativeRows=f"{gens['S3|native']['empirical_49152']['rows']:,}",
        asciiRows=f"{gens['S3|ascii_prompt']['empirical_49152']['rows']:,}",
        asciiPrompts=ascii_count,
        multiRows=f"{old['rows']:,}",
        multiFallback=f"{fallback:,}",
        multiScored=f"{scored:,}",
        multiOld=f"{100 * (old['exact'] - fallback) / scored:.2f}%",
        multiNew=f"{100 * (new['exact'] - fallback) / scored:.2f}%",
    )
    code = gens["S2|code"]
    VALUES.update(
        codeSequences=offline["sets"]["S2_code_math"]["by_kind_code"]["sequences"],
        codeRows=f"{code['empirical_49152']['rows']:,}",
        oldMatches=f"{code['stock_frspec_49152']['exact']:,}",
        newMatches=f"{code['empirical_49152']['exact']:,}",
    )


def check_perplexity(summary):
    """Compare both formats with the same reference at one position per check."""
    four = source(
        "12*/runs/*-nvfp4/tier2.json",
        "III · reference, gates, baseline_source, M=1 losses and comparison",
    )
    eight = source(
        "11*/runs/*-v3-quality/tier2.json",
        "III · reference and M=1 losses for the original eight-bit format",
    )
    require(
        all(four["by_width"][k]["passed"] for k in ("M=4", "M=8")),
        "wider four-bit checks",
    )
    ref = four["reference"]
    require(
        ref == eight["reference"]
        and ref["width"] == 1
        and not ref["candidate_modules_loaded"]
        and ref["engine"] == "mlx_vlm.load"
        and four["baseline_source"]
        == next(
            path
            for path in SOURCES
            if path.startswith("experiments/11-")
            and path.endswith("-v3-quality/tier2.json")
        )
        and four["gates"]["rel_ppl_abs_pct_max"] == 0.5,
        "perplexity reference and limit",
    )
    for run, key, name in [(eight, "v3_mxfp8", "ppl8"), (four, "v3_nvfp4", "ppl")]:
        row = run["by_width"]["M=1"]
        samples = row["per_sample"]
        n = sum(x["positions"] for x in samples.values())
        require(n == row["positions"] == 622, "perplexity positions")
        delta = 0
        for k, x in samples.items():
            base = eight["by_width"]["M=1"]["per_sample"][k]
            require(
                x["ref_nll"] == base["ref_nll"] and x["positions"] == base["positions"],
                "perplexity sample reference",
            )
            delta += (x["cand_nll"] - x["ref_nll"]) * x["positions"]
        change = 100 * math.expm1(delta / n)
        for record in (row, four["comparison"]["M=1"][key], summary["M=1"][key]):
            near(change, record["rel_ppl_delta_pct"], "perplexity change")
        require(0 < change and (change <= 0.5) == (run is eight), "perplexity limit")
        VALUES[name] = f"{change:.3f}%"


def check_forecast(fc):
    """Distinguish committed tokens from tokens delivered inside the budget."""
    probe = source(
        "13*/runs/*-exp13a-probe/short_width_acceptance.json",
        "III · greedy chat, width 4, tree with D-Cut, committed tokens and prefix hash",
    )
    (batch,) = [
        row
        for row in probe["drafter"]
        if row["B"] == row["W"] == 4 and "chat_tcp" in row["names"]
    ]
    require(batch["chain_match_fraction"] == [1, 0, 1, 1], "batched drafts vs serial")
    script = source(
        "13*/scripts/probe_batched_spec.py",
        "III · 200-token snapshots, prefix encoding and batched versus serial drafts",
    )
    require(
        "ids = ids[:200]" in script and "chain_match_fraction=chain" in script,
        "batch snapshots",
    )
    sweep = source(
        "11*/runs/*chat-diagnosis/sweeps_and_generalization.json",
        "III · width sweep, greedy chat, cap 3 with D-Cut, token IDs and rounds",
    )
    (short,) = [
        r
        for r in probe["runs"]
        if r["name"] == "chat_prose"
        and (r["T"], r["W"], r["mode"], r["dcut"]) == (0, 4, "tree", 1)
    ]
    (long,) = [
        r
        for r in sweep["runs"]
        if r["group"] == "width"
        and r["workload"] == "chat_prose"
        and r["temperature"] == 0
        and r["max_draft_tokens"] == 3
        and r["tree"] == 0
        and r["overrides"]["MLX_DSPARK_DCUT"] == 1
    ]
    # Experiment 13 stores SHA-256 over little-endian signed 32-bit token IDs.
    ids = long["token_ids"]
    n = short["tokens"]
    require(
        n == 128
        and len(ids) == long["generated_tokens"] == 256
        and hashlib.sha256(struct.pack(f"<{n}i", *ids[:n])).hexdigest()
        == short["token_sha256"],
        "forecast prefix",
    )
    lengths = long["accept_lengths"]
    k = short["rounds"]
    rounds = long["num_rounds"]
    early, late = long["early_late"]
    require(
        fc["T"] == 0
        and fc["mode"] == "tree"
        and fc["dcut"] == 1
        and k == early["round_equivalents"] == 41
        and n - 1 == short["committed"] == sum(lengths[:k]) == early["tokens"]
        and len(lengths) == rounds == k + late["round_equivalents"] == 96
        and late["tokens"] == len(ids) - n
        and sum(lengths[:-1]) < len(ids) - 1
        and sum(lengths) == len(ids)
        and set(long["text"]["text_characters"]) == {"reasoning"},
        "forecast rounds and output limit",
    )
    near(fc["E_committed"], (n - 1) / k, "original output per round")
    near(1000 * (n - 1) / k / fc["round_ms"], fc["per_user_tps"], "original forecast")
    committed = sum(lengths) / rounds
    delivered = (early["tokens"] + late["tokens"]) / rounds
    rate = 1000 / fc["round_ms"]
    audit = source(
        "13*/README.md",
        "III · historical follow-up rate only. The saved IDs contradict the prefix description.",
    )
    require(
        f"E = {committed:.4f}" in audit
        and f"{rate * committed:.2f} tok/s/user" in audit,
        "historical forecast",
    )
    VALUES.update(
        raw=f"{fc['per_user_tps']:.2f}",
        revised=f"{rate * committed:.2f}",
        revisedOutput=f"{committed:.4f}",
        original=f"{fc['E_committed']:.5f}",
        forecastMs=f"{fc['round_ms']:.4f}",
        forecastRounded=f"{fc['round_ms']:.2f}",
        shortRatio=f"{n - 1}/{k}",
        longRatio=f"{len(ids) - 1}/{rounds}",
        committedRatio=f"{sum(lengths)}/{rounds}",
        deliveredOutput=f"{delivered:.5f}",
        deliveredRate=f"{rate * delivered:.2f}",
    )


def part3():
    e = source(
        "12*/runs/*12a*/summary.json",
        "III · comparisons (tokens/seconds), memory, tier2_by_width and tier4_visible",
    )
    script = source(
        "12*/scripts/bench_nvfp4_paired.py",
        "III · total output tokens over rounds in Table 2",
    )
    require(
        all(
            fragment in script
            for fragment in (
                "generated_tokens=result.num_tokens",
                'tokens = sum(r["generated_tokens"] for r in rows)',
                'rounds = sum(r["num_rounds"] for r in rows)',
                "mean_accept_len=tokens / rounds",
            )
        ),
        "pooled output per round",
    )
    comp = e["comparisons"]
    diffs = []
    for key in (
        "legacy_T0_all",
        "legacy_T1_all",
        "direct_T0_all",
        "direct_T1_chat_prose",
    ):
        pooled = comp[key]
        a, b = (pooled[arm] for arm in ("v3_mxfp8", "v3_nvfp4"))
        delta = ratio(a["tokens"] / a["seconds"], b["tokens"] / b["seconds"])
        near(delta, pooled["pooled"]["gain_pct"], key)
        diffs.append([delta])
        if key == "legacy_T0_all":
            VALUES["roundSaving"] = (
                f"{1000 * (a['seconds'] / a['rounds'] - b['seconds'] / b['rounds']):.2f}"
            )
            VALUES["arith"] = f"{a['arithmetic']['decode_tps']:.2f}"
            for code, r in zip(("eight", "four"), (a, b)):
                VALUES[code] = (
                    f"{r['seconds'] * 1000 / r['rounds']:.2f} | {r['tokens'] / r['rounds']:.2f} | {r['tokens'] / r['seconds']:.2f}"
                )
    chart(
        "31",
        "4-bit vs 8-bit experts · speed change (%)",
        [
            "Original · greedy",
            "Original · sampled",
            "Direct · greedy",
            "One chat · sampled",
        ],
        diffs,
        "+.2f",
        ["Change"],
    )
    check_perplexity(e["tier2_by_width"])
    visible = source(
        "12*/runs/*12a-nvfp4/tier4-visible.json",
        "III · visible answers, task IDs, results and syntax error",
    )
    original = source(
        "11*/runs/*quality/tier4-visible.json", "II and III · visible answers by task"
    )
    failed = [t for t in visible["tasks"] if not t["passed"]]
    require(
        visible["arm"] == "v3_nvfp4"
        and visible["field"] == "answer"
        and len(original) == len(visible["tasks"]) == 22
        and {t["id"] for t in visible["tasks"]} == original.keys()
        and all(t["passed"] for t in original.values())
        and len(failed) == 1
        and failed[0]["category"] == "coding"
        and "SyntaxError" in failed[0]["detail"]
        and e["tier4_visible"] == visible["score"] == "21/22",
        "visible answers and task IDs",
    )
    mem = e["memory"]["active_gb"]
    near(mem["savings"], mem["v3_mxfp8"] - mem["v3_nvfp4"], "active GB")
    VALUES.update(
        saving=f"{mem['savings']:.3f}",
        grade=e["tier4_visible"],
    )
    source("12*/README.md", "III · layers, prompt formats and perplexity limit")
    f = source(
        "13*/runs/*/summary.json",
        "III · strict_gate.T0/chat/locked_tree_batched.closest_or_winning, forecast",
    )
    fc = f["strict_gate"]["T0/chat/locked_tree_batched"]["closest_or_winning"]
    require(fc["B"] == 4 and fc["W"] == 4, "forecast dimensions")
    near(fc["aggregate_tps"] / 4, fc["per_user_tps"], "forecast per user")
    check_forecast(fc)
    g = source(
        "13*/runs/*/expert_union*json",
        "III · cases where B × W = 8, exact_union_by_visit",
    )
    require(
        any("long_code" in row["names"] for row in g["cases"]),
        "wider batch test includes long code",
    )
    rows = []
    for prompts in (
        ["chat_prose"],
        ["chat_prose", "chat_tcp"],
        ["chat_prose", "short_code"],
    ):
        matches = [r for r in g["cases"] if r["names"] == prompts and r["rows"] == 8]
        numbers = {mean(z["exact_union_by_visit"]) for z in matches}
        (val,) = numbers
        for z in matches:
            near(val, z["mean"], "experts")
        rows.append([val])
    chart(
        "32",
        "Distinct experts per layer visit · eight rows",
        ["One chat", "Two chats", "Chat and short code"],
        rows,
        ".2f",
        ["Mean"],
    )
    h = source(
        "14*/runs/*run3/summary.json",
        "III · evaluations excluding step 0, gate, stage_5, paired_delta_against_stock",
    )
    source("14*/README.md", "III · selection score definition and test design")
    candidates = [x for ev in h["evaluations"].values() for x in ev if x["step"]]
    for k, ev in h["evaluations"].items():
        top = max(ev[1:], key=lambda x: x["selection_score"])
        VALUES[k] = f"{len(ev) - 1} | {top['step']} | {top['selection_score']:.4f}"
    best = max(candidates, key=lambda r: r["selection_score"])
    near(best["selection_score"], h["gate"]["value"], "Run 3 maximum")
    require(
        not h["gate"]["passed"]
        and h["stage_5"].startswith("Not run")
        and best["step"] == 100,
        "Run 3 status",
    )
    lo, hi = h["paired_delta_against_stock"]["joint_calibrated@100"]["ci95"]
    VALUES.update(
        steps=len(candidates),
        best=f"{best['selection_score']:.4f}",
        threshold=f"{h['gate']['threshold']:.4f}",
        low=f"{lo:.4f}".replace("-", "−"),
        high=f"{hi:+.4f}",
    )
    amendment = source(
        "15*/runs/*/f1_f2_f3_amendment.json",
        "III · written_utc, status, original verdicts, fallback, code, timing rules and size_status",
    )
    require(
        "AFTER the sealed F1 results" in amendment["status"]
        and "BEFORE any F2 or F3 data" in amendment["status"]
        and "Code alone" in amendment["amendment_2_code_binding"]["rule"]
        and "32768: OUT (kept in F2 as reference only)" in amendment["size_status"]
        and "49152 FAIL" in amendment["F1_literal_verdicts"],
        "F1 timing",
    )
    offline = source(
        "15*/runs/*/shortlist_offline_eval.json",
        "III · preregistration, sets.S1/S2/S3 static and merged counts, native prompts, F1, F1_amended, F2.groups, F2.metric, F2.table, F2.verdict",
    )
    native = offline["sets"]["S3_multilingual"]["native_prompts"]
    falls = {v["fallback_spans"] for v in native["lists"].values()}
    amended = offline["F1_amended"]["verdicts"]["empirical_49152"]
    require(
        not offline["F1"]["empirical_49152"]["pass_"]
        and amended["pass_"]
        and amended["checks"]["S3_fallback_decisions_identical_to_stock"]
        and "Per-prompt fallback decisions must be identical"
        in amendment["amendment_1_S3_clause"]["replacement"]
        and len(falls) == 1
        and set(native["lists"])
        == {f"stock_frspec_{n}" for n in (32768, 49152, 65536)}
        | {f"empirical_{n}" for n in (24576, 32768, 49152)},
        "revised fallback rule",
    )
    candidate_positions(offline)
    coverage_checks(offline)
    builder = source(
        "15*/scripts/shortlist_eval.py", "III · original draft list selection and vector lengths"
    )
    require(
        "successor_codebook" in builder
        and "mx.sqrt((cb[:V].astype(mx.float32) ** 2).sum(axis=-1))" in builder
        and "_build_inkling_frspec_ids(snorm, v, vocab_out=V)" in builder,
        "original list construction",
    )
    for name in ("empirical_24576", "empirical_32768"):
        require(
            not offline["F1"][name]["checks"]["S2_code_math_static"]
            and not offline["F1_amended"]["verdicts"][name]["pass_"],
            "coverage for the two shorter lists",
        )
    i = offline["F2"]
    VALUES.update(
        native=native["spans"],
        fallback=next(iter(falls)),
        oldCode=f"{100 * i['table']['stock_frspec_65536']['code_S2']:.2f}%",
        sameSize=f"{100 * i['table']['stock_frspec_49152']['code_S2']:.2f}%",
        newCode=f"{100 * i['table']['empirical_49152']['code_S2']:.2f}%",
    )
    require(
        "200,058" in i["metric"]
        and not i["verdict"]["empirical_32768"]["checks"]["code_S2"],
        "candidate scope",
    )
    require(
        i["verdict"]["empirical_49152"]["pass_"]
        and not i["verdict"]["empirical_32768"]["pass_"],
        "F2",
    )
    chart(
        "33",
        "Draft positions with the same top 16 (%)",
        ["Chat mix", "Mixed set", "Code", "Math", "Multilingual"],
        [
            [
                100 * i["table"][name][k]
                for name in ("stock_frspec_65536", "empirical_49152")
            ]
            for k in ("chat_S1", "code_math_S2", "code_S2", "math_S2", "multilingual_S3")
        ],
        ".2f",
        ["Old", "Frequency"],
    )
    metrics = ("chat_S1", "code_S2", "code_math_S2")
    reference = i["table"]["stock_frspec_65536"]
    for name in ("empirical_49152", "empirical_32768", "empirical_24576"):
        checks = {k: i["table"][name][k] >= reference[k] for k in metrics}
        require(
            checks == i["verdict"][name]["checks"]
            and all(checks.values()) == i["verdict"][name]["pass_"],
            "candidate comparison against the 65,536-entry list",
        )
    VALUES["candidateRows"] = [
        [label, *(f"{100 * i['table'][arm][metric]:.2f}%" for metric in metrics)]
        for label, arm in [
            ("Old 65,536", "stock_frspec_65536"),
            ("Old 49,152", "stock_frspec_49152"),
            ("Frequency 49,152", "empirical_49152"),
            ("Old 32,768", "stock_frspec_32768"),
            ("Frequency 32,768", "empirical_32768"),
        ]
    ]
    smaller = i["table"]["empirical_32768"]
    VALUES.update(
        oldCode32=f"{i['table']['stock_frspec_32768']['code_S2']:.2%}",
        code32=f"{smaller['code_S2']:.2%}",
        mixed32=f"{smaller['code_math_S2']:.2%}",
        mixedStock=f"{reference['code_math_S2']:.2%}",
    )
    control_chronology(amendment)
    paired(amendment["F3_amendment"])
    source(
        "15*/README.md", "III · original F3 decision, later override and future checks"
    )
    stage = source(
        "15*/runs/*/STAGE_REPORT.md",
        "II and III · prompt ID limit, pinned IDs, source weights, protocol and original verdict",
    )
    cap = re.search(r"prompt extras sorted and capped at ([0-9]+(?:,[0-9]{3})*)", stage)
    require(cap and cap[1] == "2,048", "prompt token ID limit")
    VALUES["promptExtra"] = cap[1]
    require(
        "1,688 ids" in stage
        and "count_d(t) / N_d" in stage
        and "24 MMMLU odd-row prompts in 12 languages" in stage,
        "frequency list construction",
    )


def pooled(rows):
    return sum(x["tokens"] for x in rows) / sum(x["decode_s"] for x in rows)


def control_pass(name):
    selector = "III · timing control, list size and hash, model, tokens and decode_s"
    if name in ("g1-B1.json", "g1-Bu.json"):
        selector += ", stock greedy sequences for the full-vocabulary control"
    run = source("15*/runs/*/" + name, selector)
    spec = run["frspec"]
    require(
        spec["source"] == "stock"
        and (spec["v_short"], spec["sids_sha256"]) == STOCK_LIST,
        "timing control list",
    )
    return run


def control_gains(blocks):
    """Recalculate the pooled change in each saved timing control."""
    expected = [
        ("base", "g1", ("1", "2")),
        ("base", "g1b2", ("3", "4")),
        ("uncensored", "g1", ("u",)),
    ]
    require(len(blocks) == len(expected), "block control count")
    gains = []
    for block, (model, phase, suffixes) in zip(blocks, expected):
        rates = []
        for arm in ("A", "B"):
            labels = [f"{phase}:{arm}{suffix}" for suffix in suffixes]
            require(block[arm] == labels, "block control labels")
            rows = []
            for label in labels:
                run = control_pass(label.replace(":", "-") + ".json")
                require(
                    run["complete"] and run["key"] == model and len(run["rows"]) == 24,
                    "block control pass",
                )
                greedy = {
                    (r["suite"], r["workload"])
                    for r in run["rows"]
                    if r["temperature"] == 0
                }
                sampled = {
                    (r["suite"], r["workload"], r["seed"])
                    for r in run["rows"]
                    if r["temperature"] == 1
                }
                expected_samples = {
                    (suite, task, seed)
                    for suite, task in greedy
                    if model == "uncensored" or suite == "anchor"
                    for seed in ([137] if model == "uncensored" else [42, 137, 999])
                }
                require(
                    len(greedy) == len(sampled) == 12 and sampled == expected_samples,
                    "block control prompts",
                )
                rows.extend(run["rows"])
            rates.append(pooled(rows))
        gain = ratio(*rates)
        near(gain, block["gain_pct"], "block control gain")
        gains.append(gain)
    return gains


def control_chronology(amendment):
    """Identify the results available when the team selected the timing method."""
    first = source(
        "15*/runs/*/g1-analysis.json",
        "III · first base block and Uncensored pair, output agreement and sample intervals",
    )["targets"]
    confirmation = source(
        "15*/runs/*/g1_confirmation_rule.json",
        "III · written_utc and block1 sample intervals on the four original prompts",
    )
    passes = {name: control_pass(name + ".json") for name in ("g1b2-B4", "g1b2-A4")}
    last = max(
        datetime.fromisoformat(row["end"])
        for target in first.values()
        for row in target["passes"].values()
    )
    written = datetime.fromisoformat(amendment["written_utc"])
    finish = datetime.fromisoformat(passes["g1b2-A4"]["end"])
    require(
        last < datetime.fromisoformat(confirmation["written_utc"])
        < datetime.fromisoformat(passes["g1b2-B4"]["start"])
        < written < datetime.fromisoformat(passes["g1b2-B4"]["end"]) < finish,
        "control chronology",
    )
    VALUES["amendmentTime"] = written.strftime("%H:%M:%S")
    VALUES["controlEnd"] = finish.strftime("%H:%M:%S")
    for model, suite, units, name in [
        ("base", "exp11_anchor_t0", 4, "firstGreedy"),
        ("base", "exp11_anchor_t1", 12, "firstSampled"),
        ("uncensored", "exp14_heldout_t1", 12, "uncensoredSampled"),
    ]:
        target = first[model]
        result = target["suites"][suite]
        limits = result["ci95_gain_pct"]
        lo, hi = limits
        require(
            result["units"] == units and lo < hi and lo * hi > 0
            and target["greedy"]["mismatched_units"] == 0,
            "first control samples",
        )
        if model == "base":
            require(
                limits == confirmation["block1"][suite]["ci95"],
                "first control intervals",
            )
        VALUES[name] = f"{pct(lo)} to {pct(hi)}"


def timing_control(paired_run):
    """Distinguish the planned two-block check from the saved three-block analysis."""
    control = source(
        "15*/runs/*/g1-8pass-analysis.json",
        "III · targets.base.greedy and suites.exp14_heldout_t0.ci95_gain_pct",
    )["targets"]["base"]
    greedy = control["greedy"]
    results = control["suites"]["exp14_heldout_t0"]
    lo, hi = results["ci95_gain_pct"]
    require(
        greedy["units"] == len(greedy["detail"]) == results["units"] == 12
        and not greedy["mismatched_units"]
        and all(r["ids_identical"] and r["passes"] == 8 for r in greedy["detail"])
        and lo < results["gain_pct"] < hi < 0,
        "sample control",
    )
    VALUES["controlSamples"] = f"{pct(lo)} to {pct(hi)}"
    blocks = paired_run["g1_null_calibration"]
    require(
        "base blocks 1 and 2" in paired_run["rule"]["branch_ABBA"],
        "block control plan",
    )
    analysis = source("15*/scripts/f3_analysis.py", "III · T95 and null_calibration")
    (multipliers,) = (
        ast.literal_eval(node.value)
        for node in ast.parse(analysis).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "T95"
    )
    near(multipliers[1], 12.706, "block control multiplier")
    near(multipliers[2], 4.303, "block control multiplier")
    gains = control_gains(blocks["blocks"])
    base = gains[:2]
    center = mean(base)
    margin = multipliers[1] * stdev(base) / math.sqrt(len(base))
    require(center - margin < 0 < center + margin, "base block control interval")
    VALUES["controlBaseCI"] = f"{pct(center - margin)} to {pct(center + margin)}"
    stats = blocks["across_blocks"]
    require(len(gains) == stats["n"] == 3, "block control count")
    near(stats["t"], multipliers[2], "block control multiplier")
    center = mean(gains)
    margin = stats["t"] * stdev(gains) / math.sqrt(len(gains))
    near(center, stats["mean"], "block control mean")
    near(center - margin, stats["lo"], "block control lower limit")
    near(center + margin, stats["hi"], "block control upper limit")
    require(
        stats["lo"] < 0 < stats["hi"]
        and blocks["includes_zero"]
        and paired_run["decision"]["null_calibration_includes_zero"],
        "block control interval",
    )
    VALUES["controlBlocksCI"] = f"{pct(stats['lo'])} to {pct(stats['hi'])}"


def paired(rule=None):
    prefix = "15*/runs/*/"
    j = source(
        prefix + "shortlist_paired_eval.json",
        "III · decision, greedy_tie_audit, g1_null_calibration, per_block, branch_abba.blocks and across_blocks",
    )
    timing_control(j)
    require(
        j["decision"]["F3"] == "NOT MET"
        and not j["decision"]["a_greedy_zero_mismatch"],
        "F3 decision",
    )
    require(
        (rule is None or rule == j["rule"])
        and "in-process mean block gain >= +0.5%" in j["rule"]["decision"]
        and "lower end of its across-block interval > 0" in j["rule"]["decision"]
        and "mean block gain is >= 0" in j["rule"]["decision"]
        and "no suite point estimate is below -1.0%" in j["rule"]["decision"],
        "F3 speed criteria",
    )
    require(
        "Pass-level noise is shared by all units in a pass" in j["rule"]["reason"]
        and "one gain per block" in j["rule"]["in_process"].lower(),
        "F3 timing amendment",
    )
    proc = source(
        prefix + "f3-inproc-base.json", "III · rows by block and arm, tokens/decode_s"
    )
    names = ("stock_frspec_65536", "empirical_49152")
    versions = {
        "A": (
            "8daf9ced871826211873dd6e09697795e2fa801b",
            *STOCK_LIST,
        ),
        "B": (
            "2ede57d0a1c7e668b366d8c8f90ad7b97eb2ebb9",
            49152,
            "d5478bb315726a20ac21f258f8cf451d1dd2f11ad178e260c941a48603057010",
        ),
    }
    pairs = {}
    passes = {}
    base_rates = {(arm, temp): [] for arm in versions for temp in (0, 1)}
    for key, field, blocks in [
        ("proc", "in_process", "per_block"),
        ("branch", "branch_abba", "blocks"),
    ]:
        gains = []
        for block in j[field][blocks]:
            if key == "proc":
                rates = [
                    pooled(
                        [
                            x
                            for x in proc["rows"]
                            if x["arm"] == a and x["block"] == block["block"]
                        ]
                    )
                    for a in names
                ]
            else:
                rates = []
                for arm in ["A", "B"]:
                    rows = []
                    for name in block[arm]:
                        run = source(
                            prefix + name.replace(":", "-") + ".json",
                            "III · software revision, list hash, timed rows, tokens/decode_s and greedy ids",
                        )
                        require(
                            run["complete"] and run["key"] == block["target"],
                            "branch pass",
                        )
                        require(
                            not run["tree"]["status"]
                            and (
                                run["tree"]["head"],
                                run["frspec"]["v_short"],
                                run["frspec"]["sids_sha256"],
                            )
                            == versions[arm],
                            "software version and list",
                        )
                        if run["key"] == "base":
                            for temp in (0, 1):
                                original = [
                                    r
                                    for r in run["rows"]
                                    if r["suite"] == "anchor"
                                    and r["temperature"] == temp
                                ]
                                require(
                                    len(original) == (4 if temp == 0 else 12),
                                    "original prompt runs",
                                )
                                base_rates[arm, temp].append(pooled(original))
                        rows.extend(run["rows"])
                        passes.setdefault((run["key"], arm), []).extend(run["rows"])
                        greedy = {
                            (x["suite"], x["workload"]): x["ids"]
                            for x in run["rows"]
                            if x["temperature"] == 0
                        }
                        for suite in ("anchor", "direct", "external"):
                            prompts = {p for group, p in greedy if group == suite}
                            require(len(prompts) == 4, "prompt group")
                            seeds = (
                                [42, 137, 999]
                                if suite == "anchor" and run["key"] == "base"
                                else [137]
                            )
                            for prompt in prompts:
                                trials = [
                                    r["seed"]
                                    for r in run["rows"]
                                    if r["suite"] == suite
                                    and r["workload"] == prompt
                                    and r["seed"] is not None
                                ]
                                require(sorted(trials) == seeds, "seeds per prompt")
                        prior = pairs.setdefault((run["key"], arm), greedy)
                        require(greedy == prior, "inconsistent greedy repeats")
                    rates.append(pooled(rows))
            gain = ratio(*rates)
            near(gain, block["gain_pct"], key)
            gains.append(gain)
        summary = j[field]["across_blocks"]
        require(len(gains) == summary["n"] == 3, "block count")
        avg = mean(gains)
        near(avg, summary["mean"], key)
        radius = summary["t"] * stdev(gains) / math.sqrt(3)
        near(avg - radius, summary["lo"], key)
        near(avg + radius, summary["hi"], key)
        VALUES[key] = pct(avg)
        VALUES[key + "CI"] = f"{pct(avg - radius)} to {pct(avg + radius)}"
        VALUES[key + "Blocks"] = gains
    chart(
        "34",
        "Speed change by timed block (%)",
        ["Block 1", "Block 2", "Block 3"],
        list(zip(VALUES["procBlocks"], VALUES["branchBlocks"])),
        "+.2f",
        ["Lists", "Versions"],
    )
    for key in (
        "exp11_anchor_t0",
        "exp11_anchor_t1",
        "exp14_direct_external_t0",
        "exp14_direct_external_t1",
        "exp14_heldout_t0",
        "exp14_heldout_t1",
    ):
        stats = [
            j["branch_abba"]["per_target"][target]["suites"][key]
            for target in ("base", "uncensored")
        ]
        # "Held out" combines both groups. Check pooled rates from the actual timed rows.
        suites = {
            "exp11_anchor": {"anchor"},
            "exp14_direct_external": {"direct", "external"},
            "exp14_heldout": {"anchor", "direct", "external"},
        }[key[:-3]]
        for model, z in zip(("base", "uncensored"), stats):
            for arm in ("A", "B"):
                rows = [
                    r
                    for r in passes[model, arm]
                    if r["suite"] in suites and r["temperature"] == int(key[-1])
                ]
                near(pooled(rows), z[arm + "_tps"], "appendix pass " + key)
            near(ratio(z["A_tps"], z["B_tps"]), z["gain_pct"], key)
        VALUES[key] = " | ".join(pct(z["gain_pct"]) for z in stats)
    # Use the verified rates before rounding to test all three speed cutoffs.
    decision = j["decision"]
    proc_summary = j["in_process"]["across_blocks"]
    versions_summary = j["branch_abba"]
    worst = min(
        suite["gain_pct"]
        for model in versions_summary["per_target"].values()
        for suite in model["suites"].values()
    )
    near(worst, decision["branch_worst_suite_gain_pct"], "F3 speed minimum")
    require(
        decision["b_inprocess_gain"] and proc_summary["mean"] >= 0.5 and proc_summary["lo"] > 0,
        "F3 speed in one process",
    )
    require(
        decision["c_branch_no_regression"]
        and versions_summary["across_blocks"]["mean"] >= 0
        and worst >= -1,
        "F3 speed across versions",
    )
    VALUES["originalRanges"] = []
    for temp, mode in enumerate(["Greedy", "Sampled"]):
        for arm in versions:
            rates = base_rates[arm, temp]
            require(len(rates) == 4, "four base passes")
            mean_rate = j["branch_abba"]["per_target"]["base"]["suites"][
                f"exp11_anchor_t{temp}"
            ][arm + "_tps"]
            VALUES["originalRanges"].append(
                [
                    f"{mode} {arm}",
                    f"{min(rates):.2f}",
                    f"{max(rates):.2f}",
                    f"{mean_rate:.2f}",
                ]
            )
    for k in ["exp11_anchor_t0", "exp11_anchor_t1"]:
        VALUES[k + "_base"] = VALUES[k].split(" | ")[0]
    for mode, label in [("t0", "Greedy"), ("t1", "Sampled")]:
        change = VALUES[f"exp11_anchor_{mode}_base"]
        require(change.startswith("−"), "base rate on original prompts")
        VALUES["loss" + label] = change[1:]
    for index, name in enumerate(names):
        measured = pooled([x for x in proc["rows"] if x["arm"] == name])
        VALUES[f"pooled{index}"] = f"{measured:.2f}"
    full_count = 0
    total = diffs = ties = 0
    stock_matches = []
    stock_beyond = 0
    for target in ("base", "uncensored"):
        a, b = [pairs[target, arm] for arm in ("A", "B")]
        require(a.keys() == b.keys(), "greedy units")
        diff = {k for k in a if a[k] != b[k]}
        audit = j["greedy_tie_audit"][target]
        require(
            diff == {tuple(x["unit"]) for x in audit["differences"]}, "difference list"
        )
        control = j["fullhead_control"][target]
        raw_control = source(
            prefix + f"fullhead-control-{target}.json",
            "III · full-vocabulary disagreements by prompt",
        )
        require(
            raw_control["key"] == target
            and raw_control["units"] == control["units"]
            and raw_control["stock_equals_g1_hardening"] == len(a)
            and raw_control["differing_units"] == len(raw_control["differences"])
            and len(raw_control["differences"]) == len(control["differences"])
            and all(
                all(
                    x[k] == y[k]
                    for k in ("unit", "position", "stock_text", "full_text")
                )
                for x, y in zip(raw_control["differences"], control["differences"])
            )
            and control["stock_equals_g1_hardening"] == len(a),
            "full vocabulary record",
        )
        pass_name = "g1-Bu.json" if target == "uncensored" else "g1-B1.json"
        reference = control_pass(pass_name)
        original = {
            (r["suite"], r["workload"]): r["ids"]
            for r in reference["rows"]
            if r["temperature"] == 0
        }
        require(original == a, "stock control sequences")
        # The control lists only disagreements. An absent prompt is a match
        # with stock only if both tests used the same complete set of outputs.
        listed = {tuple(x["unit"]) for x in raw_control["differences"]}
        require(
            len(listed) == raw_control["differing_units"] and listed <= diff,
            "full vocabulary record",
        )
        exceptions = diff - listed
        stock_matches.extend((target, k) for k in exceptions)
        require(
            len(a) == control["units"]
            and len(control["differences"]) == control["differing_units"],
            "full vocabulary units",
        )
        points = {tuple(x["unit"]): x for x in audit["differences"]}
        for item in raw_control["differences"]:
            x = points[tuple(item["unit"])]
            require(
                x["stock_text"] == item["stock_text"]
                and x["position"] == item["position"]
                and x["emp_text"] == item["full_text"]
                and x["stock_token"] == item["S"]["token"]
                and x["emp_token"] == item["full"]["token"],
                "full vocabulary match",
            )
            full_count += 1
        close = 0
        for x in audit["differences"]:
            k = tuple(x["unit"])
            pos = x["position"]
            require(
                a[k][:pos] == b[k][:pos]
                and a[k][pos] == x["stock_token"]
                and b[k][pos] == x["emp_token"],
                "first difference",
            )
            for arm in ("S", "E"):
                score = x[arm]
                near(
                    score["gap"],
                    score["logit"] - score["other_logit"],
                    "replay score gap",
                )
            near_tie = all(
                x[z]["reproduced"]
                and x[z]["token"] == x[z]["target_argmax"]
                and x[z]["gap"] <= x[z]["bf16_ulp"]
                for z in ("S", "E")
            )
            close += near_tie
            if not near_tie:
                require(
                    target == "uncensored"
                    and k == ("direct", "chat_tcp" if k in exceptions else "chat_memo"),
                    "full vocabulary exceptions beyond one step",
                )
            stock_beyond += k in exceptions and not near_tie
        require(
            (len(a), len(diff), close)
            == (
                audit["units_compared"],
                audit["differing_units"],
                audit["verified_ties"],
            ),
            "tie replay",
        )
        VALUES[target] = f"{len(a)} | {len(diff)} | {close} | {len(diff) - close}"
        total += len(a)
        diffs += len(diff)
        ties += close
    example = next(
        x
        for x in j["greedy_tie_audit"]["uncensored"]["differences"]
        if x["unit"] == ["direct", "chat_memo"]
    )
    tcp = next(
        x
        for x in j["greedy_tie_audit"]["uncensored"]["differences"]
        if x["unit"] == ["direct", "chat_tcp"]
    )
    require(
        example["stock_text"] == " Higher"
        and example["emp_text"] == " Add"
        and tcp["stock_text"] == " "
        and tcp["emp_text"] == " loss"
        and all(
            item[arm]["bf16_ulp"] == example["S"]["bf16_ulp"]
            for item in [example, tcp]
            for arm in ["S", "E"]
        ),
        "two replay exceptions",
    )
    VALUES.update(
        memoOther=f"{example['E']['gap']:.3f}",
        tcpOld=f"{tcp['S']['gap']:.3f}",
        tcpNew=f"{tcp['E']['gap']:.3f}",
        fullCount=full_count,
        gap=f"{example['S']['gap']:.3f}",
        step=example["S"]["bf16_ulp"],
        leftToken=example["stock_text"].strip(),
        rightToken=example["emp_text"].strip(),
    )
    require(
        stock_beyond == 1
        and len(stock_matches) + full_count == diffs
        and set(stock_matches) == {
            ("uncensored", ("anchor", "chat_prose")),
            ("uncensored", ("direct", "chat_tcp")),
        },
        "full vocabulary exceptions",
    )
    VALUES.update(
        total=total,
        diffs=diffs,
        ties=ties,
        other=diffs - ties,
        stockWins=len(stock_matches),
    )


def collect():
    part1()
    part2()
    part3()


if __name__ == "__main__":
    collect()
    print(
        json.dumps(
            {"inputs": SOURCES, "values": VALUES, "figures": CHARTS},
            indent=2,
            ensure_ascii=False,
        )
    )
