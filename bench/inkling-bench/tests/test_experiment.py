"""Model-free protocol tests for experiment settings and policy."""
import unittest
from unittest.mock import patch
from inkling_bench.experiment import LaggedController, resolved_settings, generate


class PolicyTests(unittest.TestCase):
    def test_lagged_observes_only_completed_rounds(self):
        c = LaggedController()
        for _ in range(3):
            self.assertEqual(c.cap, 7)
            c.update(0, 7)
        self.assertEqual(c.cap, 7)
        c.update(0, 7)
        self.assertEqual(c.cap, 5)
        for _ in range(3):
            c.update(5, 5)
        self.assertEqual(c.cap, 7)  # 3/4 = .75
        c.update(2, 5)
        self.assertEqual(c.cap, 7)  # hysteresis retains 7

    def test_resolved_settings(self):
        for arm, cap in (("fixed7", 7), ("fixed5", 5), ("lagged", 7), ("auto", None)):
            self.assertEqual(resolved_settings(arm), dict(max_draft_tokens=cap, tree=0,
                lookup_drafts=False, top_p=1.0, top_k=0))
        with self.assertRaises(ValueError):
            resolved_settings("unknown")

    def test_generation_uses_fresh_controllers_and_encoded_ids(self):
        row = dict(arm="lagged", prompt_ids=[2, 3], seed=42, temp=1, budget=8)
        calls = []
        def fake(*args, **kwargs):
            calls.append(kwargs)
            kwargs['cap_controller'].update(0, 7)
            return object()
        with patch("mlx_dspark.generate.dflash_generate", fake):
            generate(None, None, None, row)
            generate(None, None, None, row)
        self.assertIsNot(calls[0]['cap_controller'], calls[1]['cap_controller'])
        self.assertEqual(calls[0]['prompt_ids'], [2, 3])
        self.assertEqual(calls[0]['seed'], 42)
        self.assertEqual(calls[0]['temperature'], 1)
        self.assertEqual(calls[0]['tree'], 0)

if __name__ == '__main__':
    unittest.main()
