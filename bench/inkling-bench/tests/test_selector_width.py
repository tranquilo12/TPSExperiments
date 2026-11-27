"""Model-free validation of the width comparison and the visible stock-scoring window."""

import unittest

from inkling_bench.selector_width_oracle import select_paths
from inkling_bench.selector_width_results import grouped_trials, reduction


class SelectorWidthChecks(unittest.TestCase):
    def test_visible_oracle_has_the_correct_prefix(self):
        timing = {
            "status": "complete",
            "prompt_ids": {"test": [9]},
            "pairs": [
                {
                    "valid": True,
                    "rep": 0,
                    "case": "test",
                    "temp": 1,
                    "seed": 2,
                    "budget": 1280,
                    "rows": [
                        {"ids": [1, 2, 3, 4, 5], "width": 32, "visible": {"start": 1, "end": 3}}
                    ],
                }
            ],
        }
        (row,) = select_paths(timing)
        self.assertEqual(row["prompt_ids"], [9, 1, 2])
        self.assertEqual(row["ids"], [3, 4])

    def test_incomplete_timing_schedule(self):
        with self.assertRaisesRegex(ValueError, "Incomplete timing schedule"):
            grouped_trials({"pairs": []})

    def test_cell_median(self):
        self.assertEqual(reduction([{"tps": 30}, {"tps": 40}, {"tps": 200}]), {"tps": 40})
