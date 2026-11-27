"""Model-free protocol tests for the expert tile experiment. No test starts GPU work."""
import ast
import difflib
import importlib.util
import re
import types
import unittest
from collections import Counter
from pathlib import Path

from inkling_bench import expert_tile as T


def installed_source() -> str:
    """``_SOURCE_RUN`` read as text from the installed file, without an MLX import."""
    root = Path(importlib.util.find_spec("mlx_dspark").submodule_search_locations[0])
    for node in ast.parse((root / "inkling_kernels.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_SOURCE_RUN":
            return node.value.value
    raise AssertionError("_SOURCE_RUN not found")


def tile_schedule(source: str, run: int) -> list[int]:
    """Interpret the source's if/else dispatch for a run of ``run`` routes."""
    block = source[source.index("    if (nv >="):]
    branches = re.findall(r"(?:if \(nv (>=|==) (\d+)\)|else) \{\s*run_tile<[^>]*?(\d+)>"
                          r".*?begin \+= (\d+);", block, re.S)
    sizes, left = [], run
    while left:
        for op, bound, tile, step in branches:
            if not op or (left >= int(bound) if op == ">=" else left == int(bound)):
                assert tile == step, "a branch must advance by its tile size"
                sizes.append(int(tile))
                left -= int(tile)
                break
        else:
            raise AssertionError(f"no branch for {left}")
    return sizes


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.base = installed_source()
        self.wide = T.candidate_source(self.base)

    def test_installed_source_matches_pin(self):
        self.assertEqual(T._sha(self.base.encode()), T.SOURCE_RUN_SHA256)

    def test_only_dispatch_lines_change(self):
        diff = difflib.ndiff(self.base.splitlines(), self.wide.splitlines())
        removed = [line[2:].strip() for line in diff if line.startswith("- ")]
        for line in removed:
            self.assertRegex(line, r"thread int r[sd]\[4\]|v < 4|nv >= 4")
        sizes = [int(v) for v in re.findall(r"OUT_N, (\d)>", self.wide)]
        self.assertEqual(sizes, [8, 7, 6, 5, 4, 3, 2, 1])

    def test_exact_tiles_up_to_eight_then_remainder(self):
        for run in range(1, 9):
            self.assertEqual(tile_schedule(self.wide, run), [run])
        self.assertEqual(tile_schedule(self.wide, 13), [8, 5])
        self.assertEqual(tile_schedule(self.wide, 17), [8, 8, 1])
        self.assertEqual(tile_schedule(self.base, 8), [4, 4])
        self.assertEqual(tile_schedule(self.base, 7), [4, 3])

    def test_unexpected_source_is_rejected(self):
        for bad in (self.base.replace("rs[4]", "rs[6]"), self.base + self.base, self.wide):
            with self.assertRaises(ValueError):
                T.candidate_source(bad)


class ScopeTests(unittest.TestCase):
    def test_restores_factory_after_error_and_counts(self):
        def factory():
            return "installed"

        module = types.SimpleNamespace(_run_kernel=factory)
        with self.assertRaises(RuntimeError):
            with T.scoped_run_kernel(module, lambda **kw: kw["value"]) as calls:
                self.assertEqual(module._run_kernel()(value=3), 3)
                self.assertEqual(calls[0], 1)
                raise RuntimeError("compile failed")
        self.assertIs(module._run_kernel, factory)

    def test_candidate_has_its_own_metal_name(self):
        self.assertNotEqual(T.CANDIDATE_NAME, "mlx_dspark_inkling_run_qmv")


class PlanTests(unittest.TestCase):
    def test_run_lengths_keeps_non_adjacent_repeats_apart(self):
        self.assertEqual(T.run_lengths([0, 0, 9, 0, 0, 0]), [2, 1, 3])

    def test_plan_covers_each_length_and_end_experts(self):
        plan = T.route_plan(T.RUN_LENGTHS, 64, 3)
        self.assertEqual(Counter(T.run_lengths(plan)), Counter(T.RUN_LENGTHS))
        self.assertEqual(plan, sorted(plan))
        self.assertEqual((plan[0], plan[-1]), (0, 63))
        self.assertEqual(len(T.route_plan((8,), 64, 3)), 8)
        with self.assertRaises(ValueError):
            T.route_plan(T.RUN_LENGTHS, 4, 3)

    def test_pair_order_is_balanced(self):
        for cell in range(6):
            first = Counter(T.pair_order(r, cell)[0] for r in range(T.PAIRS))
            self.assertEqual(first, Counter(baseline=6, candidate=6))


def rows(case, base, cand, pairs=6):
    return [dict(repeat=r, case=case, width=8, arm=arm, ms=ms)
            for r in range(pairs) for arm, ms in (("baseline", base), ("candidate", cand))]


class DecisionTests(unittest.TestCase):
    def test_pass_needs_both_prompts(self):
        good = rows("chat_prose", 40, 38) + rows("short_code", 40, 38)
        self.assertEqual(T.decide(T.summarize(good), [])["verdict"], "pass")
        mixed = rows("chat_prose", 40, 38) + rows("short_code", 40, 39)
        verdict = T.decide(T.summarize(mixed), [])
        self.assertEqual(verdict["verdict"], "reject")
        self.assertIn("short_code", verdict["reasons"][0])

    def test_threshold_uses_time_reduction(self):
        # 40 -> 38.82 ms is a 3.04% speed gain but only a 2.95% time reduction
        edge = rows("chat_prose", 40, 38.82) + rows("short_code", 40, 38.82)
        self.assertEqual(T.decide(T.summarize(edge), [])["verdict"], "reject")

    def test_parity_failure_or_few_pairs_reject(self):
        good = rows("chat_prose", 40, 30) + rows("short_code", 40, 30)
        self.assertEqual(T.decide(T.summarize(good), [{"kind": "x"}])["verdict"], "reject")
        few = rows("chat_prose", 40, 30, 5) + rows("short_code", 40, 30, 5)
        self.assertEqual(T.decide(T.summarize(few), [])["verdict"], "reject")


class BitTests(unittest.TestCase):
    def test_bits_distinguish_signed_zero_and_match_equal_nan(self):
        import mlx.core as mx

        with mx.stream(mx.cpu):
            zero, negative = mx.array([0.0]), mx.array([-0.0])
            self.assertFalse(T.same_bits(zero, negative))
            nan = mx.array([float("nan")])
            self.assertTrue(T.same_bits(nan, nan))
            self.assertFalse(T.finite(nan))
            self.assertFalse(T.same_bits(zero, zero.astype(mx.bfloat16)))


if __name__ == "__main__":
    unittest.main()
