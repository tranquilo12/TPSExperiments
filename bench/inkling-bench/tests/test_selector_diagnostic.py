"""Tests for the fixed-path selector ceiling. These tests do not load the model."""

import itertools
import unittest

from inkling_bench.selector_diagnostic import ideal_rounds, summary


class SelectorReplay(unittest.TestCase):
    def test_minimum_matches_exhaustive_segmentation(self):
        def brute(pos, counts):
            if pos >= len(counts):
                return 0
            return 1 + min(brute(pos + j, counts) for j in range(1, counts[pos] + 2))

        for counts in itertools.product(range(3), repeat=5):
            best, path = ideal_rounds(counts)
            self.assertEqual(best, brute(0, counts))
            self.assertLessEqual(best, len(path))

    def test_earlier_stop_can_help(self):
        best, path = ideal_rounds([1, 3, 0, 0, 0])
        self.assertEqual((best, path), (2, [0, 2, 3, 4]))
        self.assertEqual(ideal_rounds([]), (0, []))

    def test_bonus_and_initial_target_token(self):
        # Four output tokens: initial anchor, one accepted draft, one replacement, one bonus.
        record = dict(
            ids=[5, 6, 7, 8],
            commits=[2, 1],
            starts=[0, 2],
            timings=[dict(decode_s=0.05), dict(decode_s=0.05)],
            slots=[
                [[1, 0.9, 0.8, 1], [0, 0.7, 0.6, None]],
                [[0, 0.8, 0.6, None]],
                [[0, 0.4, 0.3, None]],
            ],
        )
        s = summary(record)
        self.assertEqual((s["rounds"], s["support_rounds"], s["tps"]), (2, 2, 80))
        self.assertAlmostEqual(s["first_mass"], 0.65)
        record["slots"][0][0][0] = 0
        with self.assertRaises(ValueError):
            summary(record)


class VisibleAnswerSpan(unittest.TestCase):
    def test_boundaries_exclude_reasoning_and_stop_token(self):
        from inkling_bench.selector_visible import visible_span

        ids = [8, 5, 9, 20, 31, 32, 33, 34, 35, 36, 99]
        starts = [0, 2, 4, 7, 9, 12]
        self.assertEqual(visible_span(ids, starts, 20, {99}), (2, 4))
        self.assertIsNone(visible_span(ids, starts, 21, {99}))
        self.assertIsNone(visible_span([20, 31, 99], [0, 1, 5], 20, {99}))
