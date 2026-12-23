"""Exercise publication failures without editing the archive or the website."""

import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import evidence
import publish


class PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        evidence.collect()
        cls.lock = json.loads(publish.LOCK.read_text())

    def test_baseline_draft_paths_are_checked(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("run_unified_bench.py"):
                return data.replace(
                    "lambda pids, mt: greedy_generate(",
                    "lambda pids, mt: speculative_generate(",
                    1,
                )
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "baseline drafting"),
        ):
            evidence.part1()

    def test_scope_in_headlines_and_comparisons(self):
        first, second, third = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        lead = first.split("Figure 1.")[0]
        for term in ("ngram-mod", "repeated text", "with no drafter", "29.82", "30.20"):
            self.assertIn(term, lead)
        self.assertIn("first run", second)
        self.assertNotIn("first run", publish.TEASERS[1])
        self.assertEqual(evidence.CHARTS["32"]["labels"][-1], "Chat and short code")
        self.assertIn("9,957 multilingual positions", third)
        self.assertLess(
            third.index("9,957 multilingual positions"), third.index("12,570")
        )

    def test_first_use_and_measurement_populations(self):
        first, second, third = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        self.assertIn("raw score", first.split("| Candidate B |")[0])
        self.assertNotIn("timed the unchanged program twice", first)
        self.assertIn("15 trials", first)
        cap = first.split("Table 2.")[1].split("Figure 4.")[0]
        for word in ("4.43", "4.27", "4.25"):
            self.assertIn(word, cap)
        self.assertIn("exact published mean speed", first.split("Figure 4.")[1].split("](")[0])
        self.assertIn("weighted equally", first)
        intro = third.split("When we changed the rule")[0].split("**Coverage**")[1]
        for word in ("206,451", "chat and structured tasks", "98.36%", "99.32%"):
            self.assertIn(word, intro)

    def test_pdf_footer_matches_series_and_part(self):
        for part, slug in enumerate(publish.SLUGS, 1):
            text = publish.manuscript(part, slug)
            self.assertIn(f'footer: "Apple Silicon Inference · Part {"I" * part}"', text)

    def test_zero_em_dashes_and_prose_density(self):
        import re as _re

        for part, slug in enumerate(publish.SLUGS, 1):
            text = publish.manuscript(part, slug)
            self.assertNotIn("\u2014", text, f"em dash found in {slug}")
            long_sents = []
            for line in text.splitlines():
                s = line.strip()
                if not s or s.startswith(("#", "|", "![", "<!--", "@", ">", ":", ":::")):
                    continue
                s = _re.sub(r"^\[[\s\S]*?\]\{\.aside\}", "", s)
                clean = _re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
                clean = _re.sub(r"[`*_]", "", clean)
                for sent in _re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"‘“(\[])", clean):
                    if len(sent.split()) > 35:
                        long_sents.append(sent[:80])
            self.assertLessEqual(len(long_sents), 3, f"{slug} >35w sentences: {long_sents}")
        self.assertNotIn("\u2014", publish.evidence_index(), "em dash found in metal-evidence.html")
        for slug in publish.SLUGS:
            prev = (publish.HERE / f"{slug}.preview.html").read_text(encoding="utf-8")
            self.assertNotIn("\u2014", prev, f"em dash found in {slug}.preview.html")
        self.assertNotIn(
            "\u2014",
            (publish.HERE / "pdf_navigation.py").read_text(encoding="utf-8"),
            "em dash found in pdf_navigation.py",
        )
        p3_pdf = subprocess.check_output(
            ["pdftotext", "-layout", str(publish.HERE / f"{publish.SLUGS[2]}.pdf"), "-"],
            text=True,
        )
        self.assertNotIn("\u22c5", p3_pdf.split("When we changed the rule")[1].splitlines()[0])
        self.assertIn("When we changed the rule: After coverage", p3_pdf)
        self.assertIn("Revised coverage and candidate tests: Only the 49,152-entry", p3_pdf)

    def test_coverage_sets_precede_chat_result(self):
        doc = publish.manuscript(3, publish.SLUGS[2])
        intro = doc.split("**Coverage**")[1].split("]{.aside}")[1].split(":::")[0]
        opening, result = intro.strip().split("\n\n")
        for label in ("65,536", "chat mix", "multilingual", "mixed set of code"):
            self.assertIn(label, opening)
        for label in ("206,451", "old list", "new 49,152-entry frequency list", "chat and structured tasks"):
            self.assertIn(label, result)

    def test_reader_can_interpret_the_control_intervals(self):
        text = publish.manuscript(3, publish.SLUGS[2])
        section = text.split("### Rules and output")[1].split("## Appendix A")[0]
        for phrase in ("95%", "excluded zero", "include zero", "recalculated",
                       "modified-variant block", "two base blocks", "individual samples"):
            self.assertIn(phrase, section)

    def test_expert_replay_is_separate_from_target_checks(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        chat = second.split("## What could a cut save on chat?")[1].split("## Did the answers")[0]
        self.assertIn("nine", chat)
        self.assertIn("expert", chat)
        self.assertIn("512", second.split("**Replay.**")[1].split("]{.aside}")[0])

    def test_reject_changed_expert_samples(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("denominator_audit.json") and fault != "timer":
                samples = data["component_timings"]["mask" + width]["mega_moe_48_ms"]["samples_ms"]
                if fault == "count":
                    samples.pop()
                else:
                    samples[:] = [0.0] * 9
            if pattern.endswith("diagnose_chat_throughput.py") and fault == "timer":
                return data.replace("repeats=9", "repeats=11")
            return data

        for width, fault in (("8", "count"), ("4", "median"), ("4", "timer")):
            with (
                self.subTest(fault=fault),
                patch.object(evidence, "source", corrupt),
                self.assertRaisesRegex(ValueError, "expert replay"),
            ):
                evidence.part2()

    def test_coverage_results_and_rules_are_separate(self):
        doc = publish.manuscript(3, publish.SLUGS[2])
        intro = doc.split("**Coverage**")[1].split("]{.aside}")[1].split(":::")[0]
        chat = next(p for p in intro.split("\n\n") if "206,451" in p)
        self.assertIn("chat and structured tasks", chat)
        self.assertNotIn("multilingual", chat)
        self.assertNotIn("mixed set", chat)
        self.assertIn("after input additions only", intro)
        self.assertNotIn("second rate", intro)

    def test_same_list_before_timing_control_intervals(self):
        doc = publish.manuscript(3, publish.SLUGS[2])
        note = doc.split("**Timing control.**")[1].split("]{.aside}")[0]
        for text in (note, publish.evidence_index().split("first control block")[0]):
            self.assertIn("same 65,536", text.split("−0.68%")[0])

    def test_reject_changed_timing_control_list(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith(file):
                data["frspec"][field] = replacement
            return data

        for file, field, replacement in (
            ("g1-B2.json", "v_short", 49152),
            ("g1b2-A3.json", "sids_sha256", "0" * 64),
            ("g1-Bu.json", "source", "empirical"),
        ):
            with (
                self.subTest(file=file),
                patch.object(evidence, "source", corrupt),
                self.assertRaisesRegex(ValueError, "timing control list"),
            ):
                evidence.paired()

    def test_fallback_rewrite_keeps_both_requirements(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        note = third.split("When we changed the rule")[1].split(":::")[0]
        for term in ("to fail", "14", "24", "old list", "per prompt",
                     "mixed set", "code", "both coverage rates", "top-16"):
            self.assertIn(term, note)

    def test_fallback_applies_only_to_second_measure(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        coverage = third.split("**Coverage**")[1].split("]{.aside}")[0]
        self.assertIn("only the second rate", coverage.lower())
        self.assertIn("5%", coverage)
        self.assertIn("non-ASCII", coverage)

    def test_block_scope_and_sample_scope(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        note = third.split("**Timing control.**")[1].split("]{.aside}")[0]
        self.assertIn("greedy and sampled", note)
        self.assertIn("four", note)

    def test_control_timeline_and_sample_groups(self):
        doc = publish.manuscript(3, publish.SLUGS[2])
        rules = doc.split("### Rules and output")[1].split("## Appendix A")[0]
        self.assertNotIn("After the control", rules)
        for term in ("second control block", "first block", "four", "before", "candidate"):
            self.assertIn(term, rules)
        index = publish.evidence_index()
        for term in ("g1-analysis.json", "g1_confirmation_rule.json", "18:26:37",
                     "18:30:00", "+0.69% to +1.33%", "+0.38% to +0.69%"):
            self.assertIn(term, index)

    def test_reject_incorrect_control_order_and_samples(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith(file):
                if file == "f1_f2_f3_amendment.json":
                    data["written_utc"] = "2026-12-10T18:31:00+00:00"
                elif file == "g1-analysis.json":
                    data["targets"]["base"]["suites"]["exp11_anchor_t0"]["units"] = 12
                else:
                    data["block1"]["exp11_anchor_t0"]["ci95"][0] = -0.5
            return data

        for file in ("f1_f2_f3_amendment.json", "g1-analysis.json", "g1_confirmation_rule.json"):
            with (
                self.subTest(file=file),
                patch.object(evidence, "source", corrupt),
                self.assertRaisesRegex(ValueError, "control chronology|first control"),
            ):
                evidence.part3()

    def test_chat_samples_and_reference_chunk(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        chat = second.split("## What could a cut save on chat?")[1].split("## Did the answers change?")[0]
        self.assertIn("11 checks after two warm-ups", chat)
        self.assertIn("512", second.split("**Replay.**")[1].split("]{.aside}")[0])

    def test_reject_changed_chat_protocol(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith(file):
                if file == "denominator_audit.json":
                    data["methodology"] = "No warm-ups."
                else:
                    data["prefill_chunk"] = 1024
            return data

        for file in ("denominator_audit.json", "code-stock-scores.json"):
            with (
                self.subTest(file=file),
                patch.object(evidence, "source", corrupt),
                self.assertRaisesRegex(ValueError, "chat warm-ups|reference chunk"),
            ):
                evidence.part2()

    def test_first_difference_uses_a_common_cache(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        replay = third.split("**Clean-cache replay.**")[1].split("**Task grades.**")[0]
        self.assertIn("earlier tokens match", replay)
        self.assertIn("shared cache", replay)
        self.assertNotIn("differences in token history", replay)

    def test_control_plan_and_analysis_are_separate(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        note = third.split("**Timing control.**")[1].split("]{.aside}")[0]
        for term in ("two base", "modified-variant", "−4.12% to +4.00%", "−0.92% to +1.09%"):
            self.assertIn(term, note)
        idx = publish.evidence_index()
        for term in ("two base", "Modified variant", "−4.12% to +4.00%", "−0.92% to +1.09%"):
            self.assertIn(term, idx)
        self.assertIn("f3_analysis.py", idx)
        self.assertIn("12 greedy and 12 sampled", idx)

    def test_reject_changed_control_pass_or_plan(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith(file):
                if file == "g1b2-B4.json":
                    data["rows"][0]["decode_s"] *= 2
                elif file == "g1-Au.json":
                    data["key"] = "base"
                elif file == "g1-A2.json":
                    data["rows"][0]["temperature"] = 0.5
                else:
                    data["rule"]["branch_ABBA"] = "Use three blocks for calibration."
            return data

        for file in ("g1b2-B4.json", "g1-Au.json", "g1-A2.json", "shortlist_paired_eval.json"):
            with (
                self.subTest(file=file),
                patch.object(evidence, "source", corrupt),
                self.assertRaisesRegex(ValueError, "block control"),
            ):
                evidence.paired()

    def test_control_intervals_and_amendment_order(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        methods = third.split("### Rules and output")[1].split("## Appendix A")[0]
        for text in ("before", "control", "−0.68% to −0.36%", "−0.92% to +1.09%"):
            self.assertIn(text, methods)
        self.assertIn("g1-8pass-analysis.json", publish.evidence_index())

    def test_reject_bad_block_control(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("/shortlist_paired_eval.json"):
                data["g1_null_calibration"]["blocks"][1]["gain_pct"] = 3
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "block control"),
        ):
            evidence.paired()

    def test_shorter_lists_at_equal_size(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        for text in (third, publish.evidence_index()):
            for word in ("53.90%", "81.63%", "32,768", "drafter row"):
                self.assertIn(word, text)

    def test_note_and_step_labels(self):
        self.assertIn("**How a cut ends a round.**", publish.manuscript(2, publish.SLUGS[1]))
        third = publish.manuscript(3, publish.SLUGS[2])
        self.assertIn("one step (0.125)", third)
        self.assertIn("No prompt set", third)

    def test_experiment_05_requires_every_prompt_in_one_session(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        rule = first.split("**Experiment 05: sharing one input read.**")[1].split("| Session")[0]
        for term in ("at least 3%", "*every* prompt", "same session"):
            self.assertIn(term, rule)
        self.assertIn("eight-row", first.split("**Experiment 05: sharing one input read.**")[0].split("## Shortcuts")[1])

    def test_reject_averaged_projection_limit(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("fused_projections_m3max.json"):
                data["rule"] = data["rule"].replace("on all three inputs", "on average")
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "Experiment 05 rule"),
        ):
            evidence.part1()

    def test_chain_and_tree_statistic_at_figure(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        caption = next(line for line in second.splitlines() if "Figure 2." in line)
        for term in ("median", "seven", "three", "warm", "128", "drafter"):
            self.assertIn(term, caption)

    def test_reject_changed_target_warmups(self):
        original = evidence.source

        def corrupt(pattern, selector):
            text = original(pattern, selector)
            if pattern.endswith("bench_m3max_turbo2.py"):
                return text.replace("if it >= 3:", "if it >= 4:")
            return text

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "target timing"),
        ):
            evidence.part1()

    def test_input_additions_and_fallback_count(self):
        text = publish.manuscript(3, publish.SLUGS[2])
        for source in (text, publish.evidence_index()):
            self.assertIn("absent from the list", source)
            self.assertIn("every output token", source)

    def test_speed_note_follows_both_token_examples(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        self.assertLess(third.index("On the memo prompt"), third.index("**Speed requirements.**"))
        self.assertLess(third.index("“loss.”"), third.index("**Speed requirements.**"))

    def test_mixed_match_rates_for_both_frequency_lists(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        result = third.split("Revised coverage and candidate tests")[1].split(":::")[0]
        for rate in ("81.85%", "82.30%"):
            self.assertIn(rate, result)
        chart = evidence.CHARTS["33"]
        mixed = chart["data"][chart["labels"].index("Mixed set")]
        self.assertEqual([f"{v:.2f}" for v in mixed], ["82.30", "88.29"])
        self.assertIn("88.29", publish.web_body(third))

    def test_fixed_passage_includes_the_original_model(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        self.assertIn("missed by all four models", first)

    def test_replay_index_origin(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        output = second.split("## Methods, evidence")[1].split("## Appendix A: Technical Glossary")[0]
        self.assertIn("0-indexed splits (182→183, 126→127)", output)

    def test_direct_links_to_ledger_tables(self):
        third = publish.web_body(publish.manuscript(3, publish.SLUGS[2]))
        self.assertIn("ledger.contains(target)", third)

    def test_control_changes_share_the_prompt_headings(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        table = first.split("| Session | Chat | Short code | Water on a cold glass |")[1]
        table = table.split(": Table 1.")[0]
        self.assertIn("| Control 2, repeat (unchanged) | −5.28% | −7.87% | +0.49% |", table)
        self.assertIn("| Control 2, AC power (unchanged) | −0.73% | +2.03% | −0.29% |", table)

    def test_projection_controls_use_unrounded_times(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        for term in ("unchanged baseline", "0.73%", "2.03%", "cold glass"):
            self.assertIn(term, first)
        self.assertEqual(evidence.VALUES["acCodeControl"], "+2.03%")

    def test_projection_sessions_and_weight_scope(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        for row in (
            "| Repeat (15 trials, 2 controls) | −11.46% | +11.03% | +16.97% |",
            "| AC power (10 trials, 2 controls) | +8.09% | +9.98% | +14.75% |",
        ):
            self.assertIn(row, first)
        self.assertIn("dense attention projections and output layer", first)
        self.assertIn("AD-Q4_K", first.split("### Quality and control records")[0])
        self.assertIn("GGUF", first.split("### Quality and control records")[0])
        for name in ("fused_projections_m3max_confirm.json", "fused_projections_m3max_ac.json"):
            self.assertIn(name, first)

    def test_two_stage_shortlist_decision(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        section = third.split("## How small could the list be?")[1].split("@break")[0]
        self.assertIn("65,536", section.split("When we changed the rule")[0])
        for text in ("81.85%", "82.30%", "24,576", "six of those seven"):
            self.assertIn(text, third)
        self.assertIn("256/66", publish.manuscript(2, publish.SLUGS[1]))

    def test_all_projection_sessions_and_replay_source(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        for label in ("+22.85%", "−4.35%", "−41.03%", "1 control", "12 trials",
                      "Experiment 02", "Experiment 03", "Experiment 05"):
            self.assertIn(label, first)
        index = publish.evidence_index()
        self.assertIn("fused_projections_m3max.json", index)
        for n in ("+22.85%", "−4.35%", "−41.03%"):
            self.assertIn(n, index)

    def test_reject_corrupt_initial_projection_block(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("fused_projections_m3max.json"):
                for row in data["verification"]:
                    row["ms"]["shared_input"] *= 2
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "Test 05 median across blocks"),
        ):
            evidence.part1()

    def test_coverage_lists_and_overlap_are_explicit(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        intro = third.split("**Coverage**")[1].split("When we changed the rule")[0]
        for label in ("49,152-entry frequency list", "old list", "multilingual", "99.32%", "98.36%"):
            self.assertIn(label, intro)
        appendix = third.split("### List sizes and test inputs")[1].split("Table B.1")[0]
        for label in ("24,576", "32,768", "49,152", "65,536", "old", "new", "99.174%", "99.711%"):
            self.assertIn(label, appendix)
        self.assertIn("chat prose", third.split("Why we kept the change")[1].split(":::")[0])
        for row in evidence.VALUES["coverageHits"]:
            for value in row[1:]:
                self.assertIn(value, publish.evidence_index())

    def test_split_positions_count_from_zero_in_benchmark(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        output = second.split("## Methods, evidence")[-1].split("## Appendix A: Technical Glossary")[0]
        for term in ("m3max_turbo3_final.json", "0-indexed", "182", "126"):
            self.assertIn(term, output)

    def test_selection_roles_and_overlap_at_first_use(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        rules = third.split("When we changed the rule")[1].split(":::")[0]
        for term in ("three old", "all 24"):
            self.assertIn(term, rules)
        verdict = third.split("Revised coverage and candidate tests")[1].split(":::")[0]
        for term in ("first choice", "32,768", "failed coverage"):
            self.assertIn(term, verdict)
        decision = third.split("Why we kept the change")[1].split(":::")[0]
        for term in ("six", "one bf16 step", "memo", "chat prose", "TCP"):
            self.assertIn(term, decision)

    def test_controls_and_split_offsets_in_context(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        self.assertIn("8.09% to 14.75% slower", first)
        second = publish.manuscript(2, publish.SLUGS[1])
        output = second.split("## Methods, evidence")[-1].split("## Appendix A: Technical Glossary")[0]
        for term in ("183", "127", "182", "126", "adds 1"):
            self.assertIn(term, output)

    def test_oversized_aside_cannot_turn_into_body_text(self):
        short = publish.manuscript(1, publish.SLUGS[0])
        long = short.replace("**Test conditions.**", "x" * 281)
        with self.assertRaisesRegex(ValueError, "margin note"):
            publish.web_body(long)

    def test_fixed_passage_and_control_comparison(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        self.assertIn("fixed passage", first)
        self.assertIn("relative to Control 1", first)
        self.assertNotIn("One prompt stopped", first)

    def test_input_additions_and_timing_method(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        note = third.split("**Coverage**")[1].split("]{.aside}")[0]
        self.assertIn("2,048 distinct", note)
        rules = third.split("### Rules and output")[1].split("## Appendix A")[0]
        for term in ("blocks", "individual", "timing"):
            self.assertIn(term, rules)

    def test_speed_limits_next_to_decision(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        decision = third.split("## Did the output stay the same?")[1].split(
            "## Methods and evidence"
        )[0]
        for term in ("0.5%", "lower", "above zero", "1%", "versions"):
            self.assertIn(term, decision)

    def test_reject_inconsistent_timing_reason(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_paired_eval.json"):
                data["rule"]["reason"] = "No change in timing units."
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "timing amendment"),
        ):
            evidence.paired()

    def test_first_use_of_mixed_set_and_list_roles(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        intro = third.split("## How small could the list be?")[1].split(
            "When we changed the rule"
        )[0]
        self.assertIn("mixed set of code, math and fixed-format answers", intro)
        sizes = third.split("### List sizes and test inputs")[1].split("### One bf16")[0]
        for term in ("first choice", "32,768-entry frequency list", "comparison"):
            self.assertIn(term, sizes)

    def test_reject_reversed_candidate_selection(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("f1_f2_preregistration.json"):
                data["size_choice"] = "49,152 first"
            elif pattern.endswith("shortlist_offline_eval.json"):
                data["preregistration"]["size_choice"] = "49,152 first"
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "original coverage rules"),
        ):
            evidence.part3()

    def test_chat_mean_is_separate_from_row_medians(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        chat = second.split("## What could a cut save on chat?")[1].split(
            "## Did the answers change?"
        )[0]
        self.assertNotIn("lower mean", chat)
        for term in ("33.41", "28.49", "33.27", "median", "averaged", "drafter"):
            self.assertIn(term, chat)

    def test_reject_wrong_reference_only_list(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_offline_eval.json"):
                data["F2"]["verdict"]["empirical_24576"]["pass_"] = True
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "candidate comparison"):
                evidence.part3()

    def test_methods_distinguish_score_gaps_from_control_differences(self):
        text = publish.manuscript(3, publish.SLUGS[2])
        methods = text.split("### Rules and output")[1].split("## Appendix A")[0]
        for phrase in (
            "shortlist_paired_eval.json",
            "Table 6 gaps",
            "full-vocabulary controls",
            "omits TCP",
            "already matched",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, methods)
        self.assertNotIn("covers both cases", methods)

    def test_shortlist_reference_and_separate_replay_links(self):
        text = publish.manuscript(3, publish.SLUGS[2])
        verdict = text.split("Revised coverage and candidate tests")[1].split(":::")[0]
        for label in ("32,768 entries", "top-16", "81.63%"):
            self.assertIn(label, verdict)
        methods = text.split("### Rules and output")[1].split("## Appendix A")[0]
        self.assertIn("[Appendix B](#appendix-b)", methods)
        self.assertNotIn("Table 6 ([Appendix B]", methods)
        self.assertIn("Speed requirements", text)

    def test_mixed_coverage_and_code_agreement_are_distinct(self):
        text = publish.manuscript(3, publish.SLUGS[2])
        verdict = text.split("Revised coverage and candidate tests")[1].split(":::")[0]
        counts, rates = verdict.split("top-16", 1)
        for count in ("19,400", "19,648", "19,427"):
            self.assertIn(count, counts)
            self.assertIn(count, publish.evidence_index())
        for label in ("code", "81.63%", "83.46%", "81.85%", "82.30%"):
            self.assertIn(label, rates)

    def test_quality_gap_uses_both_base_model_scores(self):
        text = publish.manuscript(1, publish.SLUGS[0])
        quality = text.split("## Testing whether speed preserved answer quality")[1].split(": Table 3.")[0]
        for label in ("reference", "subtracted", "0.27", "0.5"):
            self.assertIn(label, quality)

    def test_reject_scores_from_the_wrong_model(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("quality.py"):
                return data.replace("ref_logits, cand_top1", "cand_logits, cand_top1")
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "reference score gap"),
        ):
            evidence.part1()

    def test_speed_decisions_have_separate_evidence(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_paired_eval.json"):
                data["decision"][field] = value
            return data

        for field, value in (
            ("b_inprocess_gain", False),
            ("c_branch_no_regression", False),
            ("branch_worst_suite_gain_pct", -1.01),
        ):
            with self.subTest(field=field), patch.object(evidence, "source", corrupt):
                with self.assertRaisesRegex(ValueError, "F3 speed"):
                    evidence.paired()

    def test_methods_locate_control_records(self):
        index = publish.evidence_index()
        first = publish.manuscript(1, publish.SLUGS[0])
        methods = first.split("### Quality and control records")[1].split("## Appendix A: Technical Glossary")[0]
        self.assertIn("Experiment 05", methods)
        self.assertIn("[evidence index]", methods)
        for part, files in enumerate(
            (
                ["fixed_grid_m3max_confirm.json"],
                ["denominator_audit.json", "chat-followup", "funnel_and_stages.json"],
                [
                    "f1_f2_f3_amendment.json",
                    "fullhead-control-base.json",
                    "fullhead-control-uncensored.json",
                ],
            ),
            1,
        ):
            text = publish.manuscript(part, publish.SLUGS[part - 1])
            for filename in files:
                self.assertIn(filename, text)
                self.assertIn(filename, index)

    def test_both_coverage_measures_and_code_decision(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        note = third.split("**Coverage**", 1)[1].split("]{.aside}", 1)[0]
        for term in ("before", "after", "input", "Fallback", "top 16"):
            self.assertIn(term, note)
        rule = third.split("When we changed the rule")[1].split(":::", 1)[0]
        for term in ("coverage", "top-16", "code"):
            self.assertIn(term, rule)
        page = publish.evidence_index()
        for term in (
            "12,100",
            "99.174%",
            "99.413%",
            "99.372%",
            "99.711%",
            "91.762%",
            "95.909%",
            "f1_f2_preregistration.json",
        ):
            self.assertIn(term, page)

    def test_reject_merged_counts_and_decisions(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_offline_eval.json"):
                mutation(data)
            return data

        for mutation in (
            lambda d: d["sets"]["S2_code_math"]["by_kind_code"]["lists"][
                "empirical_49152"
            ].update(merged=12029),
            lambda d: d["F1_amended"]["verdicts"]["empirical_49152"]["checks"].update(
                S2_code_alone_merged=False
            ),
            lambda d: d["preregistration"].update(F1_rule="static only"),
        ):
            with (
                self.subTest(mutation=mutation),
                patch.object(evidence, "source", corrupt),
            ):
                with self.assertRaisesRegex(ValueError, "coverage"):
                    evidence.part3()

    def test_code_replay_filenames(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        for suffix in ("replay.json.gz", "stock-scores.json"):
            name = "20261130T1740Z-code-" + suffix
            self.assertIn(name, second)
            self.assertIn(name, publish.evidence_index())
        # A line break can make a file name unusable when copied from the PDF.
        with self.assertRaisesRegex(ValueError, "split or missing filename"):
            publish.check_pdf(
                2, "---\ntitle: Test\n---\n`sample.json.gz`", "sample.json.\ngz"
            )

    def test_candidate_rule_before_candidate_results(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        section = third.split("## How small could the list be?")[1]
        before, after = section.split("Figure 3.", 1)
        for term in ("top-16", "code", "mixed set", "65,536"):
            self.assertIn(term, before)
        self.assertIn("selection rule", after.split("12,570")[0])
        self.assertIn(
            "4", publish.evidence_index().split("The mixed set")[1].split("</p>")[0]
        )

    def test_reject_wrong_mixed_set_count(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_offline_eval.json"):
                data["sets"]["S2_code_math"]["by_kind_struct"]["spans"] += 1
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "mixed set"),
        ):
            evidence.part3()

    def test_both_projection_sessions(self):
        first = publish.manuscript(1, publish.SLUGS[0])
        self.assertIn("AC power", first)
        for rate in ("8.09%", "9.98%", "14.75%", "11.46%", "5.28%", "7.87%"):
            self.assertIn(rate, first)
        index = publish.evidence_index()
        for number in (
            "43.79",
            "47.33",
            "43.47",
            "111.48",
            "105.59",
            "104.91",
            "96.66",
        ):
            self.assertIn(number, index)

    def test_reject_inconsistent_ac_control(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("_ac.json"):
                item = next(
                    r
                    for r in data["verification"]
                    if r["case"] == "cold_glass" and r["width"] == 8
                )
                item["samples"]["installed"] = [0, 0, 0]
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "Test 05 block median"),
        ):
            evidence.part1()

    def test_check_software_version_against_list(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("f3-B1.json"):
                data["frspec"]["v_short"] = 65536
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "software version and list"),
        ):
            evidence.paired()

    def test_evidence_covers_named_data_files(self):
        import re

        index = publish.evidence_index()
        for i, slug in enumerate(publish.SLUGS, 1):
            section = index.split(f'id="part-{"i" * i}"')[1].split("</details>")[0]
            for filename in re.findall(
                r"`([\w.-]+\.(?:json|html))`", publish.manuscript(i, slug)
            ):
                with self.subTest(filename=filename):
                    self.assertIn(filename, section)

    def test_scope_of_full_vocabulary_control(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        self.assertNotIn("which token the model preferred", third)
        self.assertIn("4,987", third)
        self.assertIn("modified variant", third.split(": Table 1.")[0])
        self.assertIn("depends purely on the input", third)

    def test_reject_overlapping_control_sessions(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.startswith("05*") and pattern.endswith("confirm.json"):
                data["start"] = "2026-11-25T12:09:00+00:00"
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "control sessions"),
        ):
            evidence.part1()

    def test_reject_mismatched_populations(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_offline_eval.json"):
                data["sets"]["S1_teacher_cache"]["by_category_chat"]["lists"][
                    "empirical_49152"
                ]["gen"] -= 1
            if pattern.startswith("05*") and pattern.endswith("confirm.json"):
                item = next(
                    r
                    for r in data["verification"]
                    if r["case"] == "short_code" and r["width"] == 8
                )
                item["samples"]["control_twin"].pop()
            return data

        with patch.object(evidence, "source", corrupt):
            for fn, reason in [
                (evidence.part1, "control calls"),
                (evidence.part3, "coverage groups"),
            ]:
                with (
                    self.subTest(reason=reason),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    fn()

    def test_reject_incorrect_round_ratio_in_figure_4(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("/unified_m3max.json"):
                data["arms"]["fused_metal_dflash2"]["t0"]["mean_accept"] += 0.01
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "Figure 4 mean"),
        ):
            evidence.part1()

    def test_controls_and_first_use(self):
        first, second, third = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        self.assertIn("a slot schedules work", first.split("Experiment 03")[0])
        for value in ("105.59", "111.48", "96.66", "104.91"):
            self.assertIn(value, publish.evidence_index())
        before = second.split("| Setting |")[0]
        for term in ("D-Cut", "a tree explores", "Depth counts"):
            self.assertIn(term, before)
        self.assertIn("target alone", second)
        self.assertIn("modified", third.split(": Table 1.")[0])
        self.assertIn("3.09756", third)
        self.assertIn("non-ASCII answers", third)

    def test_both_exceptions_in_the_text(self):
        text = publish.manuscript(3, publish.SLUGS[2])
        for gap in ("0.235", "0.013", "0.246", "0.215"):
            self.assertIn(gap, text)
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_paired_eval.json"):
                for point in data["greedy_tie_audit"]["uncensored"]["differences"]:
                    if point["unit"][-1] == "chat_tcp":
                        point["E"]["gap"] += 0.1
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "replay score gap"),
        ):
            evidence.paired()

    def test_mask_medians_come_from_the_individual_checks(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("denominator_audit.json"):
                data["ladder"]["masked"]["8"]["samples_ms"] = [1.0] * 11
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "isolated mask median"),
        ):
            evidence.part2()

    def test_comma_before_line_wrap(self):
        self.assertEqual(
            publish.numbers("4,528, math"), publish.numbers("4,528,\nmath")
        )
        self.assertNotEqual(publish.numbers("4,528"), publish.numbers("4, 528"))

    def test_forecast_from_displayed_inputs(self):
        for name, rate in [("shortRatio", "raw"), ("longRatio", "deliveredRate")]:
            tokens, rounds = map(int, evidence.VALUES[name].split("/"))
            ms = float(evidence.VALUES["forecastMs"])
            self.assertEqual(
                f"{tokens * 1000 / rounds / ms:.2f}", evidence.VALUES[rate]
            )

    def test_keep_precision_labels_and_verdict(self):
        first, second, third = [
            publish.web_body(publish.manuscript(i, name))
            for i, name in enumerate(publish.SLUGS, 1)
        ]
        self.assertIn('<span class="writing-keep">8-bit</span>', first)
        self.assertEqual(third.count('class="callout callout--pass"'), 1)

    def test_text_columns_after_token_counts(self):
        _, second, third = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        for md, table, text in (
            (second, "tbl-match", "mapping"),
            (third, "tbl-gaps", "New list"),
        ):
            with self.subTest(table=table):
                html = (
                    publish.web_body(md).split(f'id="{table}"')[1].split("</table>")[0]
                )
                self.assertIn(f'<td class="ctr">{text}</td>', html)
        self.assertIn("| Per round | v2 ms | v3 ms | v2 tokens | v3 tokens |", second)

    def test_draft_limit_and_small_speed_changes(self):
        first, second, third = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        self.assertIn("Every candidate allowed 7 draft tokens", first)
        self.assertIn("unresolved rather than a proven regression", third.split("## Why did four bits")[0])
        index = publish.evidence_index()
        for speed in (
            "109.98",
            "109.31",
            "108.71",
            "109.49",
            "99.27",
            "101.20",
            "99.21",
            "99.86",
        ):
            self.assertIn(speed, index)

    def test_reject_modified_finalist_limit(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("run_unified_bench.py"):
                return data.replace(
                    "max_draft_tokens=7, n_tree_nodes=7",
                    "max_draft_tokens=6, n_tree_nodes=7",
                )
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "finalist draft settings"),
        ):
            evidence.part1()

    def test_short_code_note_names_the_round_count(self):
        second = publish.manuscript(2, publish.SLUGS[1])
        note = second.split("## Two ways to get faster")[1].split("]{.aside}")[0]
        self.assertIn("66 rounds", note)
        self.assertIn("255", note)
        self.assertIn("256", note)
        self.assertIn("3.86", note)
        self.assertIn("3.88", note)

    def test_distinguish_list_size_and_selection_controls(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        first = third.split(": Table 1.")[1].split("{#")[0]
        self.assertIn("A: old 65,536 list", first)
        self.assertIn("B: new 49,152 frequency list", first)
        verdict = third.split("Revised coverage and candidate tests")[1].split(":::")[0]
        for label in ("65,536", "83.46%", "81.63%", "mixed"):
            self.assertIn(label, verdict)
        index = publish.evidence_index()
        for label in ("70.20%", "83.46%", "81.63%", "88.72%", "81.85%", "82.30%"):
            self.assertIn(label, index)

    def test_reject_wrong_adoption_reference(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_offline_eval.json"):
                data["F2"]["verdict"]["empirical_32768"]["checks"]["code_math_S2"] = (
                    True
                )
            return data

        with (
            patch.object(evidence, "source", corrupt),
            self.assertRaisesRegex(ValueError, "candidate comparison"),
        ):
            evidence.part3()

    def test_counts_by_stage(self):
        values = evidence.VALUES
        for k, v in {
            "shortRoundOnly": "99.70",
            "BRoundOnly": "99.72",
            "CRoundOnly": "105.57",
            "shortRounds": 66,
            "shortRatioOnly": "3.86",
        }.items():
            self.assertEqual(values.get(k), v, k)
        first, second, third = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        self.assertIn("99.70", first.split("Figure 2.")[0])
        self.assertIn("99.72", first)
        self.assertIn("255/66", second)
        self.assertIn("first prompt-supplied token", third.split(": Table 2.")[1].split("\n")[0])

    def test_reject_inconsistent_token_and_coverage_counts(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("/unified_m3max.json"):
                data["arms"]["turbo_cand_b_head8"]["t0"]["math_reasoning"]["runs"][1][
                    "tokens"
                ] -= 1
            if pattern.endswith("/shortlist_offline_eval.json"):
                data["sets"]["S1_teacher_cache"]["lists"]["empirical_49152"][
                    "static"
                ] -= 1
            return data

        with patch.object(evidence, "source", corrupt):
            for fn, clue in [
                (evidence.part1, "output count"),
                (evidence.part3, "static coverage"),
            ]:
                with self.subTest(clue=clue), self.assertRaisesRegex(ValueError, clue):
                    fn()

    def test_coverage_precedes_candidates(self):
        third = publish.manuscript(3, publish.SLUGS[2])
        position = third.index("When we changed the rule")
        self.assertLess(position, third.index("Figure 3."))
        self.assertIn("98.36%", third[:position])
        self.assertIn("99.32%", third[:position])

    def test_coverage_index_separates_chat_and_structured_tasks(self):
        index = publish.evidence_index()
        for row in [
            ("Chat", "143,809", "141,055", "142,665"),
            ("Structured tasks", "62,642", "62,019", "62,383"),
            ("Both", "206,451", "203,074", "205,048"),
        ]:
            label, *counts = row
            self.assertIn(
                label + "</th>" + "".join("<td>" + k + "</td>" for k in counts), index
            )
        self.assertIn("98.36%", index)
        self.assertIn("99.32%", index)

    def test_reader_evidence_index(self):
        page = publish.evidence_index()
        self.assertNotIn("/Users/", page)
        self.assertNotIn("<script", page)
        for i, slug in enumerate(publish.SLUGS, 1):
            fragment = "part-" + "i" * i
            self.assertIn(f'id="{fragment}"', page)
            web = publish.web_body(publish.manuscript(i, slug))
            self.assertIn(f'href="/papers/metal-evidence.html#{fragment}"', web)
        for value in (
            "99.70",
            "105.57",
            "109.31",
            "3.86",
            "+1.74%",
            "+1.73%",
            "NOT MET",
        ):
            self.assertIn(value, page)
        for name in (
            "unified_m3max.json",
            "m3max_turbo3_final.json",
            "shortlist_paired_eval.json",
        ):
            (item,) = [v for k, v in evidence.SOURCES.items() if k.endswith("/" + name)]
            self.assertIn(item["sha256"], page)

    def test_execution_beats_the_label(self):
        self.assertNotIn("chain", evidence.CHARTS["14"]["labels"][0].lower())
        self.assertEqual(
            (evidence.VALUES["branches"], evidence.VALUES["rounds"]), (304, 486)
        )
        self.assertEqual(evidence.VALUES["e2e"], "81.57")
        self.assertEqual(evidence.VALUES["e2eLong"], "29.60")
        self.assertEqual((evidence.VALUES["cap"], evidence.VALUES["cap8"]), (7, 3))

    def test_readers_can_identify_the_denominator(self):
        expected = {
            "dsCap": 5,
            "codeRows": "17,906",
            "codeSequences": 28,
            "oldMatches": "12,570",
            "newMatches": "15,886",
        }
        for k, v in expected.items():
            self.assertEqual(evidence.VALUES.get(k), v, k)
        for part, word in [
            (1, "two versions of MLX"),
            (2, "Each round took less time"),
            (3, "of code examples"),
        ]:
            self.assertNotIn(word, publish.manuscript(part, publish.SLUGS[part - 1]))

    def test_clocks_and_reference(self):
        values = evidence.VALUES
        self.assertEqual((values.get("long1"), values.get("long2")), ("29.54", "29.66"))
        self.assertEqual((values.get("ppl8"), values["ppl"]), ("0.262%", "0.532%"))
        part1, _, part3 = [
            publish.manuscript(i, name) for i, name in enumerate(publish.SLUGS, 1)
        ]
        self.assertNotIn("Pack active rows", part1)
        self.assertIn("slots", part1)
        self.assertIn("shared cache", part3)
        self.assertIn("coverage", part3)
        self.assertIn("before the candidate test", part3)

    def test_changed_reference_rejects_perplexity_comparison(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.startswith("12") and pattern.endswith("tier2.json"):
                data["reference"]["width"] += 1
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "perplexity reference"):
                evidence.part3()

    def test_format_grades_require_the_same_tasks(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.startswith("12") and pattern.endswith("tier4-visible.json"):
                data["tasks"][0]["id"] = "other"
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "visible answers and task IDs"):
                evidence.part3()

    def test_forecast_counts_exclude_prefill_and_excess_output(self):
        values = evidence.VALUES
        self.assertEqual((values["raw"], values["revised"]), ("50.76", "43.70"))
        self.assertEqual(values.get("deliveredRate"), "43.53")
        self.assertEqual(values.get("deliveredOutput"), "2.65625")
        self.assertEqual(
            (values.get("nativeRows"), values.get("asciiRows")), ("8,993", "964")
        )
        article = publish.manuscript(3, publish.SLUGS[2])
        self.assertNotIn("without repeat", article)
        self.assertNotIn("excluded the prompt repeat", article)
        self.assertIn("43.53", article)

    def test_forecast_requires_source_sequences(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("sweeps_and_generalization.json"):
                for run in data["runs"]:
                    if run["group"] == "width":
                        run[field][0] += 1
            return data

        for field, message in [
            ("token_ids", "forecast prefix"),
            ("accept_lengths", "forecast rounds"),
        ]:
            with self.subTest(field=field), patch.object(evidence, "source", corrupt):
                with self.assertRaisesRegex(ValueError, message):
                    evidence.part3()

    def test_greedy_table_sources(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("code-replay.json.gz"):
                if issue == "replay date":
                    data["timestamp"] = "2026-11-29"
                if issue == "replay position":
                    data["splits"]["short_code"]["archived_index"] += 1
            if pattern.endswith("bench_m3max_turbo3.py"):
                if issue == "first run":
                    return data.replace(
                        't0_b_runs[0][k]["mean_accept"]',
                        't0_b_runs[1][k]["mean_accept"]',
                    )
                if issue == "round times":
                    return data.replace(
                        'r[k]["ms_rd"] for r in t0_a_runs]',
                        'r[k]["ms_rd"] for r in t0_a_runs[:1]]',
                    )
            return data

        for issue in ("replay date", "replay position", "first run", "round times"):
            with self.subTest(issue=issue), patch.object(evidence, "source", corrupt):
                with self.assertRaisesRegex(ValueError, issue):
                    evidence.part2()

    def test_run_and_replay_are_distinct(self):
        body = publish.manuscript(2, publish.SLUGS[1])
        times = body.split(": Table 2.")[1].split("\n")[0]
        split = body.split(": Table 5.")[1].split("\n")[0]
        self.assertIn("both November 29 runs", times)
        self.assertIn("first run", times)
        self.assertIn("first prompt-supplied token", times)
        self.assertIn("November 29", split)
        self.assertIn("November 30", split)
        self.assertIn("replay", split)

    def test_guide_to_the_three_settings(self):
        text = publish.manuscript(2, publish.SLUGS[1])
        self.assertIn("D-Cut", text.split(": Table 3.")[1].split("\n")[0])
        self.assertIn("m3max_optimization_roadmap_graph.html` §3", text)
        self.assertNotIn("Table 6 in section 3", text)
        self.assertIn("more than 5%", publish.manuscript(3, publish.SLUGS[2]))

    def test_fallback_and_four_user_comparisons(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("f2_worker.py") and issue == "fallback threshold":
                return data.replace("* 20 > len(prompt)", "* 20 >= len(prompt)")
            if (
                pattern.endswith("short_width_acceptance.json")
                and issue == "batched draft"
            ):
                for row in data["drafter"]:
                    row["chain_match_fraction"] = [1.0] * row["B"]
            return data

        for issue in ("fallback threshold", "batched draft"):
            with self.subTest(issue=issue), patch.object(evidence, "source", corrupt):
                with self.assertRaisesRegex(ValueError, issue):
                    evidence.part3()

    def test_position_counts_and_aggregate_groups(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_offline_eval.json"):
                groups = data["F2"]["groups"]["gens-base"]
                groups[group]["empirical_49152"]["rows"] += 1
            return data

        for group in ["S2|code", "S2|struct", "S2|ALL"]:
            with self.subTest(group=group), patch.object(evidence, "source", corrupt):
                with self.assertRaisesRegex(ValueError, "position"):
                    evidence.part3()

    def test_greedy_chat_emits_the_terminal_token(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("funnel_and_stages.json"):
                run = next(
                    r
                    for r in data["runs"]
                    if r["workload"] == "chat_prose" and r["temperature"] == 0
                )
                end = next(
                    r["events"][-1]
                    for r in run["rounds"]
                    if r["events"][-1]["cut_match"]
                )
                end["emitted"] = False
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "chat emission"):
                evidence.part2()

    def test_appendix_prompt_groups_match_raw_passes(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("shortlist_paired_eval.json"):
                result = data["branch_abba"]["per_target"]["base"]["suites"][
                    "exp14_heldout_t1"
                ]
                # Preserve the percentage but corrupt both rates.
                result["A_tps"] *= 2
                result["B_tps"] *= 2
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "appendix pass"):
                evidence.paired()

    def test_prompt_change_between_benchmarks(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("code-replay.json.gz"):
                row = next(x for x in data["rows"] if x["workload"] == "long_code")
                row["prompt_ids"].pop()
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "code prompt"):
                evidence.part2()

    def test_stock_control_matches_benchmark(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("g1-Bu.json"):
                row = next(x for x in data["rows"] if x["temperature"] == 0)
                row["ids"][0] = -1
            return data

        with patch.object(evidence, "source", corrupt):
            with self.assertRaisesRegex(ValueError, "control sequences"):
                evidence.paired()

    def test_interpretation_checks(self):
        original = evidence.source

        def corrupt(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith(suffix):
                change(data)
            return data

        for suffix, change, check, message in [
            (
                "fullhead-control-uncensored.json",
                lambda a: a.update(stock_equals_g1_hardening=11),
                evidence.paired,
                "full vocabulary record",
            ),
            (
                "fullhead-control-uncensored.json",
                lambda a: a.update(differing_units=4),
                evidence.paired,
                "full vocabulary record",
            ),
            (
                "fullhead-control-base.json",
                lambda a: a["differences"][0]["full"].update(token=-1),
                evidence.paired,
                "full vocabulary match",
            ),
            (
                "unified_m3max.json",
                lambda a: a["arms"]["fused_metal_dflash2"]["t0"]["short_code"]["runs"][
                    0
                ].update(tree_rounds=999),
                evidence.part1,
                "branch count",
            ),
            (
                "m3max_turbo3_final.json",
                lambda a: a["turbo"].update(dcut_gamma_t0=1.35),
                evidence.part2,
                "D-Cut",
            ),
            (
                "shortlist_offline_eval.json",
                lambda a: a["F1_amended"]["verdicts"]["empirical_49152"].update(
                    pass_=False
                ),
                evidence.part3,
                "fallback",
            ),
            (
                "shortlist_paired_eval.json",
                lambda a: a["fullhead_control"]["base"]["differences"][0].update(
                    full_text="other"
                ),
                evidence.paired,
                "full vocabulary",
            ),
        ]:
            with self.subTest(source=suffix), patch.object(evidence, "source", corrupt):
                with self.assertRaisesRegex(ValueError, message):
                    check()

    def test_reviewed_outputs(self):
        publish.verify()

    def test_missing_input(self):
        with patch.dict(evidence.SOURCES):
            evidence.SOURCES.pop(next(iter(evidence.SOURCES)))
            with self.assertRaisesRegex(ValueError, "Evidence changed"):
                publish.check_inputs(self.lock)

    def test_source_file_changed(self):
        key = next(iter(evidence.SOURCES))
        with patch.dict(evidence.SOURCES[key], sha256="0" * 64):
            with self.assertRaisesRegex(ValueError, "Evidence changed"):
                publish.check_inputs(self.lock)

    def test_different_qualitative_claim(self):
        original = publish.digest

        def modified(path):
            if path.name.endswith("md.in"):
                return "edited"
            return original(path)

        with patch.object(publish, "digest", modified):
            with self.assertRaisesRegex(ValueError, "Review required"):
                publish.verify()

    def test_unreviewed_chart(self):
        with patch.dict(evidence.CHARTS["11"], title="All chat runs passed"):
            with self.assertRaisesRegex(ValueError, "charts"):
                publish.verify()

    def test_split_record_name(self):
        with self.assertRaisesRegex(ValueError, "split or missing filename"):
            publish.check_pdf(
                2,
                "---\ntitle: Test\n---\n`funnel_and_stages.json`",
                "fun-\nnel_and_stages.json",
            )

    def test_unplanned_pdf_page(self):
        slug = publish.SLUGS[2]
        text = subprocess.check_output(
            ["pdftotext", "-layout", publish.HERE / (slug + ".pdf"), "-"], text=True
        )
        with self.assertRaisesRegex(ValueError, "unplanned page"):
            publish.check_pdf(
                3,
                publish.manuscript(3, slug),
                text.replace("\f", "\f\f", 1),
            )

    def test_wrong_pdf_number(self):
        slug = publish.SLUGS[0]
        text = subprocess.check_output(
            ["pdftotext", "-layout", publish.HERE / (slug + ".pdf"), "-"], text=True
        )
        with self.assertRaisesRegex(ValueError, "missing numbers"):
            publish.check_pdf(
                1, publish.manuscript(1, slug), text.replace("84.63", "184.63")
            )

    def test_raw_tokens_change(self):
        original = evidence.source

        def modified(pattern, selector):
            data = original(pattern, selector)
            if pattern.endswith("f3-A1.json"):
                next(x for x in data["rows"] if x["temperature"] == 0)["ids"][0] = -1
            return data

        with patch.object(evidence, "source", modified):
            with self.assertRaisesRegex(ValueError, "greedy repeats"):
                evidence.paired()

    def test_wrong_sign(self):
        self.assertNotEqual(publish.numbers("−0.62%"), publish.numbers("+0.62%"))

    def test_rounded_once(self):
        self.assertEqual(evidence.VALUES["branch"], "+1.73%")
        self.assertEqual(evidence.VALUES["proc"], "+1.74%")

    def test_stale_website_pdf(self):
        with (
            patch.object(
                publish, "site_files", return_value=[(Path("publish.py"), b"stale")]
            ),
            patch.object(publish, "site_receipt", return_value=b"data"),
        ):
            with self.assertRaisesRegex(ValueError, "Stale site file"):
                publish.sync(Path("."), False)


if __name__ == "__main__":
    unittest.main()
