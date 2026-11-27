"""Unit tests for inkling-bench graders, KL/PPL math, and baseline diffing (model-free)."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import mlx.core as mx

from inkling_bench.profiler import _post_chat
from inkling_bench.quality import (
    _compare_logit_blocks,
    _grade_coding,
    _grade_long_context,
    _grade_math,
    _grade_structured,
    _http_chat_complete,
    diff_capability_against_baseline,
)
from inkling_bench.tasks import CODING_TASKS, LONG_CONTEXT_TASKS, MATH_TASKS, STRUCTURED_TASKS


def test_logit_comparison_identical_is_zero():
    mx.random.seed(0)
    logits = mx.random.normal((16, 128)).astype(mx.float32)
    next_ids = [int(i % 128) for i in range(16)]
    res = _compare_logit_blocks(logits, logits, next_ids)
    assert res["positions"] == 16
    assert res["kl_mean"] == 0.0
    assert res["kl_max"] == 0.0
    assert abs(res["rel_ppl_delta_pct"]) < 1e-6
    assert res["top1_agree_rate"] == 1.0
    assert res["top1_mismatches"] == 0
    assert res["large_margin_mismatches"] == 0
    assert res["top5_overlap"] == 1.0


def test_logit_comparison_detects_large_perturbation():
    mx.random.seed(1)
    ref = mx.random.normal((16, 128)).astype(mx.float32) * 3.0
    # Deliberately corrupt argmax on every row by +5.0 on index 0
    corrupt = mx.concatenate([ref[:, :1] + 20.0, ref[:, 1:]], axis=1)
    next_ids = [1] * 16
    res = _compare_logit_blocks(ref, corrupt, next_ids)
    assert res["kl_mean"] > 0.5
    assert res["large_margin_mismatches"] > 0
    assert res["top1_agree_rate"] < 0.5


def test_math_and_structured_graders():
    ok, _ = _grade_math("<think>work</think>\nTherefore FINAL_ANSWER: 15", "15")
    assert ok
    ok2, _ = _grade_math("The answer is \\boxed{3/2}.", "3/2")
    assert ok2
    bad, _ = _grade_math("FINAL_ANSWER: 14", "15")
    assert not bad

    t = STRUCTURED_TASKS[1]
    ok_s, _ = _grade_structured(
        '{"model": "Inkling-2-Mini", "target_tps": 110, "gates": ["selftest", "kl", "eval"], "lossless": true}',
        t.check_kind, t.spec,
    )
    assert ok_s
    bad_s, _ = _grade_structured(
        '{"model": "Inkling-2-Mini", "target_tps": 80, "gates": ["a", "b", "c"], "lossless": true}',
        t.check_kind, t.spec,
    )
    assert not bad_s


def test_coding_and_long_context_graders():
    t = CODING_TASKS[7]  # simulate_greedy_verify
    solution = """
```python
def simulate_greedy_verify(draft_tokens, target_argmax):
    committed = []
    for i, d in enumerate(draft_tokens):
        committed.append(target_argmax[i])
        if target_argmax[i] != d:
            return committed
    committed.append(target_argmax[len(draft_tokens)])
    return committed
```
"""
    ok, msg = _grade_coding(solution, t.test_code)
    assert ok, msg

    ok_lc, _ = _grade_long_context("QUARTZ-7419-DELTA", LONG_CONTEXT_TASKS[0].expected_substrings)
    assert ok_lc


def test_baseline_diff():
    base = {"pass_rate": 0.9, "tasks": [{"id": "a", "passed": True}, {"id": "b", "passed": False}]}
    cand_ok = {"pass_rate": 1.0, "tasks": [{"id": "a", "passed": True, "detail": "ok"}, {"id": "b", "passed": True, "detail": "ok"}]}
    d1 = diff_capability_against_baseline(cand_ok, base)
    assert d1["no_regressions"] is True and d1["improvements"] == ["b"]

    cand_reg = {"pass_rate": 0.0, "tasks": [{"id": "a", "passed": False, "detail": "fail"}, {"id": "b", "passed": False, "detail": "fail"}]}
    d2 = diff_capability_against_baseline(cand_reg, base)
    assert d2["no_regressions"] is False and len(d2["regressions"]) == 1


def test_incomplete_capability_comparison():
    task = {"id": "a", "passed": True, "detail": "ok"}
    base = {"pass_rate": 1.0, "tasks": [task]}
    for rows in ([], [task, task], [dict(task, id="b")]):
        assert not diff_capability_against_baseline({"pass_rate": 1.0, "tasks": rows}, base)["no_regressions"]
    empty = {"pass_rate": 0.0, "tasks": []}
    assert not diff_capability_against_baseline(empty, empty)["no_regressions"]


def test_nested_repetition_answer():
    task = next(t for t in CODING_TASKS if t.id == "code_03_rle_nested_decode")
    expected = "ab" * 2 + "cd" * 3 + "ef"
    assert expected in task.prompt
    assert expected in task.test_code


def test_live_timing_field():
    timing = {"decode_tokens_per_sec": 103.1}
    response = {"x_mlx_dspark": timing, "choices": [{"message": {"content": "ok"}}]}
    raw = json.dumps(response).encode()
    with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: io.BytesIO(raw)):
        assert _post_chat("http://localhost", "test")["timings"] == timing
        assert _http_chat_complete("http://localhost", "test")[1]["spec"] == timing


if __name__ == "__main__":
    test_logit_comparison_identical_is_zero()
    test_logit_comparison_detects_large_perturbation()
    test_math_and_structured_graders()
    test_coding_and_long_context_graders()
    test_baseline_diff()
    test_incomplete_capability_comparison()
    test_nested_repetition_answer()
    test_live_timing_field()
    print("ALL UNIT TESTS PASSED")
