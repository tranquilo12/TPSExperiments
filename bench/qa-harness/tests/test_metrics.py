"""Unit tests for statistical pairing, McNemar tests, KL divergence, and response diffs."""

from __future__ import annotations

import math
import unittest

import numpy as np

from inkling_qa.metrics import (
    compare_logit_arrays,
    compute_response_diff,
    paired_binary_comparison,
    paired_continuous_comparison,
    repetition_4gram_rate,
)


class TestMetrics(unittest.TestCase):
    def test_response_diff_and_repetition_loop(self) -> None:
        ref = {
            "answer_text": "The answer is 42.",
            "token_ids": [10, 20, 30, 40],
            "output_tokens": 4,
            "grade": {"extracted": "42"},
        }
        same = dict(ref)
        d_same = compute_response_diff(ref, same)
        self.assertTrue(d_same["exact_text_match"])
        self.assertTrue(d_same["exact_token_match"])
        self.assertEqual(d_same["char_similarity"], 1.0)
        self.assertEqual(d_same["rouge_l_f1"], 1.0)

        cand = {
            "answer_text": "The final answer equals 42.",
            "token_ids": [10, 99, 30, 40, 50],
            "output_tokens": 5,
            "grade": {"extracted": "42"},
        }
        d_drift = compute_response_diff(ref, cand)
        self.assertFalse(d_drift["exact_text_match"])
        self.assertEqual(d_drift["exact_prefix_tokens"], 1)
        self.assertTrue(d_drift["extracted_answer_match"])
        self.assertGreater(d_drift["rouge_l_f1"], 0.4)

        loop_txt = " ".join(["repeat token loop here"] * 12)
        self.assertGreater(repetition_4gram_rate(loop_txt), 0.7)

    def test_paired_binary_verdicts(self) -> None:
        # 1. Exact equivalent
        r = [True] * 80 + [False] * 20
        v_eq = paired_binary_comparison(r, list(r))
        self.assertEqual(v_eq["verdict"], "EXACT_EQUIVALENT")
        self.assertEqual(v_eq["mcnemar_p_two_sided"], 1.0)

        # 2. Lossless minor flip noise (1 regression, 1 improvement out of 200) -> PASS_NON_INFERIOR
        r2 = [True] * 160 + [False] * 40
        c2 = list(r2)
        c2[0] = False
        c2[160] = True
        v_ni = paired_binary_comparison(r2, c2)
        self.assertEqual(v_ni["verdict"], "PASS_NON_INFERIOR")
        self.assertGreaterEqual(v_ni["ci90_low"], -0.02)

        # 3. Genuine degradation (15 regressions, 1 improvement out of 100) -> FAIL_DEGRADATION
        r3 = [True] * 80 + [False] * 20
        c3 = list(r3)
        for i in range(15):
            c3[i] = False
        c3[80] = True
        v_fail = paired_binary_comparison(r3, c3)
        self.assertEqual(v_fail["verdict"], "FAIL_DEGRADATION")
        self.assertLess(v_fail["mcnemar_p_degradation"], 0.01)
        self.assertLess(v_fail["ci95_high"], 0.0)

    def test_paired_continuous_and_kl(self) -> None:
        cont = paired_continuous_comparison([1.0, 2.0, 3.0, 4.0], [1.01, 2.01, 2.99, 4.01])
        self.assertAlmostEqual(cont["delta_mean"], 0.005, places=4)

        rng = np.random.default_rng(7)
        ref_logits = rng.normal(size=(16, 64)).astype(np.float32)
        next_ids = np.argmax(ref_logits, axis=-1).tolist()

        # Identical -> zero KL
        k0 = compare_logit_arrays(ref_logits, ref_logits.copy(), next_ids)
        self.assertAlmostEqual(k0["kl_mean"], 0.0, places=6)
        self.assertEqual(k0["top1_mismatches"], 0)

        # Perturbed -> positive KL & large-margin mismatch
        cand_logits = ref_logits.copy()
        top_tok = next_ids[3]
        alt_tok = (top_tok + 1) % 64
        cand_logits[3, top_tok] -= 4.0
        cand_logits[3, alt_tok] += 4.0
        k1 = compare_logit_arrays(ref_logits, cand_logits, next_ids)
        self.assertGreater(k1["kl_mean"], 0.01)
        self.assertGreaterEqual(k1["top1_mismatches"], 1)
        self.assertTrue(math.isfinite(k1["rel_ppl_delta_pct"]))


if __name__ == "__main__":
    unittest.main()
