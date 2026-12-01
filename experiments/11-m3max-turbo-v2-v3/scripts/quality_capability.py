"""Run the 22 Experiment 06 capability tasks with the Experiment 11 Turbo v3 stack."""

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench" / "inkling-bench"))

import mlx.core as mx
from mlx_dspark.anthropic_api import InklingChannelParser
from mlx_dspark.generate import dflash_generate, encode_messages

from inkling_bench.quality import (
    _grade_coding,
    _grade_long_context,
    _grade_math,
    _grade_structured,
    diff_capability_against_baseline,
)
from inkling_bench.tasks import CODING_TASKS, LONG_CONTEXT_TASKS, MATH_TASKS, STRUCTURED_TASKS


def cases():
    for task in CODING_TASKS:
        yield "coding", task, _grade_coding, (task.test_code,)
    for task in MATH_TASKS:
        yield "math", task, _grade_math, (task.expected,)
    for task in STRUCTURED_TASKS:
        yield "structured", task, _grade_structured, (task.check_kind, task.spec)
    for task in LONG_CONTEXT_TASKS:
        yield "long_context", task, _grade_long_context, (task.expected_substrings,)


def references():
    live_file = ROOT / "experiments/01-baseline-gguf-vs-mlx/runs/tier4_live_dflash2.json"
    arms_file = ROOT / "experiments/06-turbo-megamoe-qvgo8/runs/turbo_tier4_results.json"
    arms = json.loads(arms_file.read_text())["arms"]
    return {
        "experiment_01_live": json.loads(live_file.read_text())["tier4_capability"],
        "experiment_06_base": arms["base"]["capability"],
        "experiment_06_candidate_C": arms["C"]["capability"],
    }


def main(directory):
    from quality_stack import load_v3

    raw_path = directory / "tier4-generations.jsonl.gz"
    score_path = directory / "tier4.json"
    if score_path.exists() or raw_path.exists():
        raise FileExistsError("Use a run directory with fresh Tier 4 output paths")
    baselines = references()
    target, tokenizer, drafter = load_v3()
    rows = []
    counts = {}
    with gzip.open(raw_path, "xt", encoding="utf-8") as raw:
        for category, task, grade, arguments in cases():
            prompt_ids = encode_messages(
                tokenizer, [{"role": "user", "content": task.prompt}], reasoning_effort="low"
            )
            result = dflash_generate(
                target, tokenizer, drafter, prompt_ids=prompt_ids, max_new_tokens=1024,
                max_draft_tokens=7, tree=0, temperature=0.0, lookup_drafts=False,
            )
            mx.clear_cache()
            text = tokenizer.decode(result.token_ids, skip_special_tokens=False)
            channels = InklingChannelParser().feed(text, final=True)
            answer = "".join(piece for channel, piece in channels if channel == "answer").strip()
            trial = dict(id=task.id, prompt_ids=list(prompt_ids), ids=list(result.token_ids),
                         raw_text=text, answer=answer)
            raw.write(json.dumps(trial, ensure_ascii=False) + "\n")
            raw.flush()
            passed, detail = grade(text, *arguments)
            row = dict(id=task.id, category=category, passed=passed, detail=detail,
                       visible_answer=bool(answer), tokens=result.num_tokens,
                       decode_tps=round(result.decode_tokens_per_sec, 2))
            rows.append(row)
            count = counts.setdefault(category, dict(passed=0, total=0))
            count["total"] += 1
            count["passed"] += int(passed)
            print(f"{category} {task.id}: {'PASS' if passed else 'FAIL'} ({detail})", flush=True)

    total = len(rows)
    assert total == 22 and len({row["id"] for row in rows}) == total
    passed = sum(row["passed"] for row in rows)
    suite = dict(score=f"{passed}/{total}", pass_rate=round(passed / total, 4),
                 by_category=counts, tasks=rows)
    comparisons = {
        name: dict(score=baseline["score"], **diff_capability_against_baseline(suite, baseline))
        for name, baseline in baselines.items()
    }
    missing_answers = [row["id"] for row in rows if not row["visible_answer"]]
    output = dict(
        tier=4, arm="Turbo v3", capability=suite, comparisons=comparisons,
        no_regressions=all(diff["no_regressions"] for diff in comparisons.values()),
        no_visible_answer=missing_answers,
        visible_answer_passes=sum(row["passed"] and row["visible_answer"] for row in rows),
        settings=dict(temperature=0.0, max_new_tokens=1024, reasoning_effort="low",
                      max_draft_tokens=7, tree=0, lookup_drafts=False),
        raw_generations=raw_path.name,
    )
    with score_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(f"Tier 4: {suite['score']}. No task regressions: {output['no_regressions']}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
