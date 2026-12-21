"""Unit tests for all 8 dataset graders and all 25 google/IFEval verifiers."""

from __future__ import annotations

import unittest

from inkling_qa.graders import (
    check_ifeval_instruction,
    grade_coding_humanevalplus,
    grade_coding_mbppplus,
    grade_ifeval,
    grade_item,
    grade_math,
    grade_mcq,
    grade_mrcr,
    strip_thinking,
)


class TestStripThinking(unittest.TestCase):
    def test_inkling_channels_and_think_tags(self) -> None:
        raw_ch = "<|message_model|><|content_thinking|>let me compute 2+2=4<|end_message|><|message_model|><|content_text|>FINAL_ANSWER: 4<|end_message|><|content_model_end_sampling|>"
        ans, thk = strip_thinking(raw_ch)
        self.assertEqual(ans, "FINAL_ANSWER: 4")
        self.assertIn("2+2=4", thk)

        raw_t = "<think>scratchpad</think>\nFinal output"
        ans2, thk2 = strip_thinking(raw_t)
        self.assertEqual(ans2, "Final output")
        self.assertEqual(thk2, "scratchpad")


class TestCodingGraders(unittest.TestCase):
    def test_humanevalplus_pass_fail_syntax_timeout(self) -> None:
        meta = {
            "entry_point": "add_two",
            "prompt_prefix": "def add_two(a: int, b: int) -> int:\n    \"\"\"Add two ints.\"\"\"\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        }
        good = "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```"
        self.assertTrue(grade_coding_humanevalplus(good, meta).passed)

        # Completion-only response (missing `def add_two`)
        body_only = "```python\nreturn a + b\n```"
        self.assertTrue(grade_coding_humanevalplus(body_only, meta).passed)

        bad = "```python\ndef add_two(a: int, b: int) -> int:\n    return a - b\n```"
        self.assertFalse(grade_coding_humanevalplus(bad, meta).passed)

        syn = "```python\ndef add_two(:\n```"
        self.assertFalse(grade_coding_humanevalplus(syn, meta).passed)

        hang = "```python\ndef add_two(a: int, b: int) -> int:\n    while True: pass\n```"
        r_to = grade_coding_humanevalplus(hang, meta, timeout_sec=1)
        self.assertFalse(r_to.passed)
        self.assertEqual(r_to.detail, "timeout")

    def test_mbppplus_pass_fail(self) -> None:
        meta = {
            "entry_point": "square_num",
            "test_imports": ["import math"],
            "test_list": ["assert square_num(4) == 16"],
            "test": "assert square_num(-3) == 9",
        }
        good = "```python\ndef square_num(x):\n    return int(math.pow(x, 2))\n```"
        self.assertTrue(grade_coding_mbppplus(good, meta).passed)

        bad = "```python\ndef square_num(x):\n    return x + 1\n```"
        self.assertFalse(grade_coding_mbppplus(bad, meta).passed)


class TestMathAndMCQAndMRCR(unittest.TestCase):
    def test_math_nested_boxed_and_fractions(self) -> None:
        self.assertTrue(grade_math(r"Step 1... \boxed{\frac{3}{2}}", {"answer": "1.5"}).passed)
        self.assertTrue(grade_math(r"FINAL_ANSWER: \boxed{1,250}", {"answer": "1250"}).passed)
        self.assertTrue(grade_math(r"Answer is \boxed{\left( 3, \frac{\pi}{2} \right)}", {"answer": r"\left( 3, \frac{\pi}{2} \right)"}).passed)
        self.assertFalse(grade_math(r"FINAL_ANSWER: 41", {"answer": "42"}).passed)

    def test_mcq_mmlu_and_longbench(self) -> None:
        self.assertTrue(grade_mcq("Reasoning...\nFINAL_ANSWER: H", {"answer": "H", "num_options": 10}).passed)
        self.assertTrue(grade_mcq("The final answer is **(C)**", {"answer": "C", "num_options": 4}).passed)
        self.assertFalse(grade_mcq("FINAL_ANSWER: A", {"answer": "D", "num_options": 4}).passed)

    def test_mrcr(self) -> None:
        meta = {"random_string_to_prepend": "XyZ123", "answer": "XyZ123Hello world poem line"}
        self.assertTrue(grade_mrcr("XyZ123Hello world poem line", meta).passed)
        r_bad_prefix = grade_mrcr("Hello world poem line", meta)
        self.assertFalse(r_bad_prefix.passed)
        self.assertEqual(r_bad_prefix.score, 0.0)


class TestIFEvalAll25Constraints(unittest.TestCase):
    def test_all_25_verifiers_positive_and_negative(self) -> None:
        cases = [
            ("punctuation:no_comma", {}, "Clean sentence without any pause.", "Hello, world."),
            ("length_constraints:number_words", {"num_words": 4, "relation": "at least"}, "One two three four.", "One two."),
            ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, "First one. Second two.", "Only one sentence."),
            ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "Para one.\n***\nPara two.", "Para one.\nPara two."),
            ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"}, "First para.\n\nSecond para starts right.", "First para.\n\nWrong word here."),
            ("keywords:existence", {"keywords": ["metal", "mlx"]}, "MLX runs on Metal.", "CPU only."),
            ("keywords:forbidden_words", {"forbidden_words": ["slow", "bug"]}, "Fast and clean.", "This is a bug."),
            ("keywords:frequency", {"keyword": "gpu", "frequency": 2, "relation": "at least"}, "GPU speed and GPU memory.", "Single GPU mention."),
            ("keywords:letter_frequency", {"letter": "e", "let_frequency": 3, "let_relation": "at least"}, "three trees", "two cats"),
            ("change_case:english_capital", {}, "ALL CAPS ONLY!", "All Caps Mixed"),
            ("change_case:english_lowercase", {}, "all lowercase only.", "One Uppercase"),
            ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "FAST METAL kernel.", "fast metal kernel."),
            ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "See *one* and **two**.", "Plain text."),
            ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* First item\n* Second item", "* Only one"),
            ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "not json {a:1}"),
            ("detectable_format:title", {}, "<<My Essay Title>>\nBody.", "My Essay Title\nBody."),
            ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, "SECTION 1\nHi\nSECTION 2\nBye", "SECTION 1\nOnly one"),
            ("detectable_format:constrained_response", {}, "My answer is yes.", "Probably yes."),
            ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body text.\nP.S. Don't forget.", "Body text only."),
            ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hello [name], welcome to [city].", "Hello [name]."),
            ("startend:quotation", {}, '"Quoted response."', "Unquoted response."),
            ("startend:end_checker", {"end_phrase": "Have a nice day."}, "Summary complete. Have a nice day.", "Summary complete."),
            ("combination:repeat_prompt", {"prompt_to_repeat": "Tell me a joke."}, "Tell me a joke. Why did the chicken...", "Why did the chicken..."),
            ("combination:two_responses", {}, "First answer\n******\nSecond different answer", "Single answer"),
            ("language:response_language", {"language": "de"}, "Das ist ein guter Test für die deutsche Sprache.", "This is clearly an English response."),
        ]
        for iid, kw, good_txt, bad_txt in cases:
            ok_g, info_g = check_ifeval_instruction(good_txt, iid, kw)
            ok_b, info_b = check_ifeval_instruction(bad_txt, iid, kw)
            self.assertTrue(ok_g, f"Expected PASS for {iid}: {info_g}")
            self.assertFalse(ok_b, f"Expected FAIL for {iid}: {info_b}")

        # Full item fractional grading
        res = grade_ifeval(
            "ALL CAPS NO COMMA",
            {"instruction_id_list": ["change_case:english_capital", "punctuation:no_comma"], "kwargs": [{}, {}]},
        )
        self.assertTrue(res.passed)
        self.assertEqual(res.score, 1.0)

        # Unified dispatcher test
        item = {"item_id": "x", "grader": "math", "meta": {"answer": "42"}}
        self.assertTrue(grade_item(item, "FINAL_ANSWER: 42").passed)


if __name__ == "__main__":
    unittest.main()
