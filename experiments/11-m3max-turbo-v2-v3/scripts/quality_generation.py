"""Run the greedy token-forcing and sampled-output tests for Experiment 11."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import mlx.core as mx

BENCH = Path(__file__).resolve().parents[3] / "bench" / "inkling-bench"
sys.path.insert(0, str(BENCH))
from inkling_bench.stock_oracle import TARGET_REVISION, score_path
from inkling_bench.tasks import THROUGHPUT_PROMPTS

SEEDS = (42, 137, 999)
GREEDY = ("short_code", "math_reasoning", "chat_prose")
CANDIDATE = "tier3-v3-tokens.json.gz"
REFERENCE = "tier3-stock-tokens-scores.json.gz"


def save(path, data):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "xt", encoding="utf-8") as out:
        json.dump(data, out, allow_nan=False, indent=None if path.suffix == ".gz" else 2)
        out.write("\n")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return json.load(src)


def candidate(run):
    from mlx_dspark.generate import dflash_generate, encode_messages, encode_prompt, eos_token_ids
    from mlx_dspark.tree_sampling import SAMPLED_TREE_ENABLED
    from quality_stack import load_v3

    target, tok, draft = load_v3()
    if not (SAMPLED_TREE_ENABLED and draft.selects_paths and target.tree_ready()):
        raise RuntimeError("The production tree verification path is unavailable")
    rows = []
    for temp in (0, 1):
        for key in (GREEDY if temp == 0 else THROUGHPUT_PROMPTS):
            text = THROUGHPUT_PROMPTS[key]
            prompt = (encode_prompt(tok, text, use_chat=True) if temp == 0 else
                      encode_messages(tok, [{"role": "user", "content": text}], reasoning_effort="none"))
            budget = 192 if temp == 0 else 128
            for seed in ((None,) if temp == 0 else SEEDS):
                r = dflash_generate(target, tok, draft, prompt_ids=prompt, max_new_tokens=budget,
                                    max_draft_tokens=7, temperature=temp, top_p=1.0, top_k=0,
                                    tree=0, seed=seed, lookup_drafts=False)
                assert 0 < len(r.token_ids) == r.num_tokens <= budget
                rows.append(dict(workload=key, temp=temp, seed=seed, budget=budget,
                                 prompt_ids=prompt, ids=r.token_ids, rounds=r.num_rounds,
                                 branched_rounds=r.tree_rounds, finish=r.finish_reason))
                print("v3", key, temp, seed, r.num_tokens, flush=True)
    save(run / CANDIDATE, dict(engine="mlx_dspark.generate.dflash_generate",
                               sampled_tree_enabled=SAMPLED_TREE_ENABLED, turbo=target.inkling_turbo,
                               eos=sorted(eos_token_ids(tok)), rows=rows))


def stock_generate(lm, row, eos):
    cache = lm.make_cache()
    prompt = row["prompt_ids"]
    for i in range(0, len(prompt), 512):
        logits = lm(mx.array([prompt[i:i + 512]]), cache=cache).logits[0, -1]
        mx.eval(logits)
    if row["seed"] is not None:
        mx.random.seed(row["seed"])
    ids = []
    for step in range(row["budget"]):
        pick = mx.random.categorical(logits) if row["temp"] else mx.argmax(logits)
        token = int(pick.item())
        ids.append(token)
        if token in eos or step + 1 == row["budget"]:
            break
        logits = lm(mx.array([[token]]), cache=cache).logits[0, -1]
    return ids


def score_greedy(lm, prompt, output):
    """Match token_force.score_forced's P-1 prefill and 256-row scoring geometry."""
    cache = lm.make_cache()
    for i in range(0, len(prompt) - 1, 512):
        block = prompt[i:min(len(prompt) - 1, i + 512)]
        res = lm(mx.array([block]), cache=cache, return_hidden=True, skip_logits=True)
        mx.eval(res.hidden_states[-1])
    if not 0 < len(output) <= 256:
        raise ValueError("Tier 3a expects at most 256 scored tokens")
    rows = lm(mx.array([[prompt[-1]] + output[:-1]]), cache=cache).logits[0]
    ids = mx.array(output, dtype=mx.int32)
    top = mx.argmax(rows, axis=1)
    gap = (mx.take_along_axis(rows, top[:, None], axis=1)[:, 0].astype(mx.float32)
           - mx.take_along_axis(rows, ids[:, None], axis=1)[:, 0].astype(mx.float32))
    mx.eval(top, gap)
    return dict(top=top.tolist(), margin=gap.tolist())


def reference(run):
    from mlx_vlm import load
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download("thinkingmachines/Inkling-2-Mini", revision=TARGET_REVISION,
                                 local_files_only=True)
    lm = load(snapshot)[0].language_model
    candidate_data = read(run / CANDIDATE)
    rows = []
    for row in candidate_data["rows"]:
        stock_ids = stock_generate(lm, row, candidate_data["eos"])
        scores = {}
        for arm, output in (("stock", stock_ids), ("v3", row["ids"])):
            if row["temp"] == 0:
                scores[arm] = score_greedy(lm, row["prompt_ids"], output)
            else:
                scores[arm] = score_path(lm, row["prompt_ids"], output, width=16)
        rows.append(dict(workload=row["workload"], temp=row["temp"], seed=row["seed"],
                         stock_ids=stock_ids, scores=scores))
        print("stock generated and scored", row["workload"], row["temp"], row["seed"], flush=True)
        mx.clear_cache()
    if any(k == "mlx_dspark" or k.startswith("mlx_dspark.") for k in sys.modules):
        raise RuntimeError("Candidate imports entered the stock worker")
    save(run / REFERENCE, dict(snapshot=snapshot, target_revision=TARGET_REVISION,
                               engine="mlx_vlm.load(...)[0].language_model", prefill_chunk=512,
                               greedy_scoring="prompt[:-1] then one block of output length",
                               sampled_scoring="stock_oracle.score_path, width 16", rows=rows))


def summarize(run):
    from mlx_dspark.token_force import ForcedScores, force_stats, gate

    candidate_rows = read(run / CANDIDATE)["rows"]
    reference_rows = read(run / REFERENCE)["rows"]
    expected = [(0, k, None) for k in GREEDY] + [(1, k, s) for k in THROUGHPUT_PROMPTS for s in SEEDS]
    greedy = {"stock": [], "v3": []}
    sampled = []
    for key, cand, ref in zip(expected, candidate_rows, reference_rows, strict=True):
        if any((r["temp"], r["workload"], r["seed"]) != key for r in (cand, ref)):
            raise ValueError("Unpaired or out-of-order trials")
        scores = ref["scores"]
        if cand["temp"] == 0:
            for arm, ids in (("stock", ref["stock_ids"]), ("v3", cand["ids"])):
                greedy[arm].append(ForcedScores(ids, scores[arm]["top"], scores[arm]["margin"]))
        else:
            sampled.append(dict(workload=key[1], seed=key[2],
                                stock=scores["stock"]["mean_nll"], v3=scores["v3"]["mean_nll"]))
    stats = {arm: force_stats(result) for arm, result in greedy.items()}
    verdict = gate(stats["v3"], stats["stock"])
    diffs = [r["v3"] - r["stock"] for r in sampled]
    diff = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    z = abs(diff) / max(se, 1e-9)
    report = dict(tier3a=dict(passed=verdict.passed, verdict=verdict.to_dict(),
                              workloads=GREEDY, stats={k: v.to_dict() for k, v in stats.items()}),
                  tier3b=dict(passed=(z < 2.0 or abs(diff) < 0.05), pairs=sampled,
                              stock_mean_nll=statistics.mean(r["stock"] for r in sampled),
                              v3_mean_nll=statistics.mean(r["v3"] for r in sampled),
                              delta_nll=diff, se_delta=se, z_stat=z,
                              rule="Experiment 06 screening rule: abs(z) < 2 or abs(delta_nll) < 0.05"),
                  candidate_evidence=CANDIDATE, stock_evidence=REFERENCE)
    save(run / "tier3.json", report)
    print("tier3a", verdict.passed, "tier3b", report["tier3b"]["passed"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, help="Existing run directory")
    ap.add_argument("--stage", choices=("candidate", "reference", "summary", "all"), default="all")
    args = ap.parse_args()
    if not args.run.is_dir():
        ap.error("Run directory does not exist")
    os.environ["HF_HUB_OFFLINE"] = "1"
    stages = {"candidate": candidate, "reference": reference, "summary": summarize}
    if args.stage == "all":
        for stage in stages:
            subprocess.run([sys.executable, __file__, str(args.run), "--stage", stage], check=True)
    else:
        stages[args.stage](args.run)
