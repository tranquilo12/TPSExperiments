"""Fail-closed publication and honesty tests for Series 2 (Qwen4-35B-A3B on Metal)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
if str(PAPER_DIR) not in sys.path:
    sys.path.append(str(PAPER_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
elif sys.path[0] != str(HERE):
    sys.path.remove(str(HERE))
    sys.path.insert(0, str(HERE))

import evidence  # noqa: E402
import publish  # noqa: E402
from series_engine import check_aside_lengths, check_pdf_figures, check_pdf_numbers, check_privacy  # noqa: E402


class Qwen4PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources, cls.values, cls.charts = evidence.collect()
        cls.md = publish.MD_OUT.read_text(encoding="utf-8")

    def test_reject_guard_violation(self) -> None:
        orig = evidence._src

        def corrupt(rel: str, sel: str):
            data = orig(rel, sel)
            if rel.endswith("20261220T114814Z-champion/guard.json"):
                data = dict(data, ok=False, violations=["busy_gpu"])
            return data

        with patch.object(evidence, "_src", corrupt), self.assertRaisesRegex(ValueError, "guard failed"):
            evidence.collect()

    def test_reject_bad_parity_count(self) -> None:
        orig = evidence._src

        def corrupt(rel: str, sel: str):
            data = orig(rel, sel)
            if rel.endswith("20261219T103928Z-turbo/parity.json"):
                data = dict(data, tests=data["tests"][:-1])
            return data

        with patch.object(evidence, "_src", corrupt), self.assertRaisesRegex(ValueError, "parity test count"):
            evidence.collect()

    def test_reject_flipped_ablation_verdict(self) -> None:
        orig = evidence._src

        def corrupt(rel: str, sel: str):
            data = orig(rel, sel)
            if rel.endswith("ablations.json"):
                data = json.loads(json.dumps(data))
                data["drafter_probe"]["verdict"] = "KEEP 8bit"
            return data

        with patch.object(evidence, "_src", corrupt), self.assertRaisesRegex(ValueError, "drafter verdict"):
            evidence.collect()

    def test_reject_raw_probe_claim_tamper(self) -> None:
        orig = evidence._src

        def corrupt(rel: str, sel: str):
            data = orig(rel, sel)
            if rel.endswith("raw_probe.json"):
                data = dict(data, raw_null_consistent=False)
            return data

        with patch.object(evidence, "_src", corrupt), self.assertRaisesRegex(ValueError, "null-consistent"):
            evidence.collect()

    def test_reject_oversized_aside(self) -> None:
        with self.assertRaisesRegex(ValueError, "margin note exceeds 280"):
            check_aside_lengths("[" + ("x" * 285) + "]{.aside} Body text.")

    def test_reject_privacy_leak(self) -> None:
        for bad in ("/Users/alice/secret", "Dubai office", "Vancouver hub", "tel:+15551234567"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "forbidden"):
                check_privacy({"draft.md": bad})

    def test_reject_split_filename_in_pdf(self) -> None:
        with patch("series_engine.subprocess.check_output", return_value="sample.\njson"):
            with self.assertRaisesRegex(ValueError, "split or missing filename"):
                check_pdf_numbers("---\ntitle: T\n---\n`sample.json`", Path("fake.pdf"), {}, label="t")

    def test_reject_split_caption_and_wrong_chart_title(self) -> None:
        md = "---\ntitle: T\n---\n![Figure 1. First caption begins here and concludes cleanly on the same page.](figures/a.svg)\n"
        split_pdf = "Chart A\nFigure 1. First caption begins here\fand concludes cleanly on the same page.\n"
        with self.assertRaisesRegex(ValueError, "caption split"):
            check_pdf_figures(md, split_pdf, [{"title": "Chart A"}], label="t")
        wrong_chart_pdf = "Chart B\nFigure 1. First caption begins here and concludes cleanly on the same page.\n"
        with self.assertRaisesRegex(ValueError, "exact graphic title"):
            check_pdf_figures(md, wrong_chart_pdf, [{"title": "Chart A"}], label="t")
        suffix_title_pdf = "Chart A suffix\nFigure 1. First caption begins here and concludes cleanly on the same page.\n"
        with self.assertRaisesRegex(ValueError, "exact graphic title"):
            check_pdf_figures(md, suffix_title_pdf, [{"title": "Chart A"}], label="t")
        altered_mid_pdf = "Chart A\nFigure 1. First caption begins here and concludes badly on the same page.\n"
        with self.assertRaisesRegex(ValueError, "full caption split, altered, or missing"):
            check_pdf_figures(md, altered_mid_pdf, [{"title": "Chart A"}], label="t")
        good_pdf = "Chart A\nFigure 1. First caption begins here and concludes cleanly on the same page.\n"
        check_pdf_figures(md, good_pdf, [{"title": "Chart A"}], label="t")

    def test_r11_regression_guards(self) -> None:
        import re as _re

        tp_a = self.values["ch_tok_pool_a"]
        tp_b = self.values["ch_tok_pool_b"]
        tp_r = self.values["ch_tok_pool_ratio"]
        self.assertIn(tp_r, self.md)
        sentences = [s for ln in self.md.splitlines() for s in _re.split(r"(?<=[.!?])\s+", ln)]
        pooled_sents = [s for s in sentences if tp_a in s and tp_b in s]
        self.assertTrue(pooled_sents, f"missing pooled sentence with {tp_a} and {tp_b}")
        for s in pooled_sents:
            self.assertIn(tp_r, s, f"missing pooled ratio {tp_r} in sentence: {s}")
            self.assertNotIn("2.31×", s, f"primary ratio 2.31× misattached in pooled sentence: {s}")
        self.assertIn(self.values["e17_8bit_ci"], self.md)
        self.assertIn(self.values["ch_all_ci"], self.md)
        for forbidden in ("unguarded", "nominal thermal telemetry", "12.7×", "#gloss-ulp"):
            self.assertNotIn(forbidden, self.md)
        self.assertIn("32/140", self.md)

    def test_r12_regression_guards(self) -> None:
        import re as _re

        # Shortlist primary-mean gain vs token-weighted pooled gain must stay paired to their own rates.
        fr_a, fr_b = self.values["e17_fr_a"], self.values["e17_fr_b"]
        fr_pg = self.values["e17_frspec_pooled_gain"]
        fr_tpa, fr_tpb = self.values["e17_fr_tp_a"], self.values["e17_fr_tp_b"]
        fr_tpg = self.values["e17_frspec_tok_pool_gain"]
        self.assertIn(f"{fr_pg} ({fr_a} → {fr_b} tok/s", self.md)
        self.assertIn(f"{fr_tpg} ({fr_tpa} → {fr_tpb} tok/s", self.md)
        self.assertNotIn(f"{fr_pg} ({fr_tpa} → {fr_tpb}", self.md)

        # Exp 17 verification timings are arithmetic means, never medians.
        self.assertNotIn("Math median verify", self.md)
        self.assertIn("mean verification time", self.md)

        # Exp 20 cutoff honesty and vocabulary distinction.
        self.assertNotIn("248,320-token shortlist", self.md)
        self.assertIsNone(_re.search(r"Experiment 20[^.\n]*planned", self.md, _re.IGNORECASE))

        # Early 32K repeat spread and exact non-chat turbo control max must appear; rounded-down bound banned.
        self.assertIn(self.values["sc_early_h32_aa_spread"], self.md)
        self.assertIn(self.values["e18t_nonchat_ctl_max"], self.md)
        self.assertNotIn("≤ 0.19%", self.md)
        self.assertIn(self.values["ch_256_obs_a"], self.md)
        self.assertIn(self.values["ch_256_obs_b"], self.md)

        # Series II teaser readability budget and explicit geo-mean label.
        bundle = json.loads(publish.SITE_BUNDLE.read_text(encoding="utf-8"))
        desc = bundle["parts"][0]["description"]
        self.assertIn("geo-mean", desc)
        first_sent = _re.split(r"(?<=[.!?])\s+", desc.strip())[0]
        self.assertLessEqual(len(first_sent.split()), 25, f"teaser first sentence too long: {first_sent}")
        self.assertLessEqual(len(desc.split()), 65, f"teaser description too long: {desc}")

    def test_r13_regression_guards(self) -> None:
        import re as _re

        ev_html = publish.EVIDENCE_HTML.read_text(encoding="utf-8")
        bundle_raw = publish.SITE_BUNDLE.read_text(encoding="utf-8")
        # Zero em dashes across manuscript, evidence HTML, and site bundle.
        for label, body in (
            ("qwen4.md", self.md),
            ("qwen4-evidence.html", ev_html),
            ("site_bundle.json", bundle_raw),
        ):
            self.assertNotIn("\u2014", body, f"em dash found in {label}")

        # Prose density and above-the-fold opening leading with observed 6.16 -> 3.21 s wait.
        body_part = self.md.split("::: {.pagebreak}", 1)[1].split(":::", 1)[1]
        opening_para = next(p.strip() for p in body_part.split("\n\n") if p.strip())
        first_opening_sent = _re.split(r"(?<=[.!?])\s+", opening_para)[0]
        self.assertLessEqual(len(first_opening_sent.split()), 30, f"opening sentence too long: {first_opening_sent}")
        self.assertLessEqual(len(opening_para.split()), 75, f"opening too long: {opening_para}")
        self.assertIn(self.values["ch_256_obs_a"], opening_para)
        self.assertIn(self.values["ch_256_obs_b"], opening_para)
        long_sents = []
        for line in self.md.splitlines():
            s = line.strip()
            if not s or s.startswith(("#", "|", "![", "<!--", "@", ">", ":", ":::")):
                continue
            s = _re.sub(r"^\[[\s\S]*?\]\{\.aside\}", "", s)
            clean = _re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
            clean = _re.sub(r"[`*_]", "", clean)
            for sent in _re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"‘“(\[])", clean):
                if len(sent.split()) > 35:
                    long_sents.append(sent[:80])
        self.assertLessEqual(len(long_sents), 3, f"Qwen4 >35w sentences: {long_sents}")

        # Exp 20 closing cutoff honesty: completed 2,423-item QA results reported, ongoing phrasing banned.
        closing = self.md.split("### Where the two-series investigation stands")[1].split("::: {.pagebreak}")[0]
        for stale in ("run continues", "is under way", "planned"):
            self.assertNotIn(stale, closing.lower(), f"stale Exp 20 phrase '{stale}' in closing")
        for req in ("unresolved", "+1.16 pp", "−0.98 pp", "2,423"):
            self.assertIn(req, closing, f"missing '{req}' in Exp 20 closing")

        # Separate 8-bit drafter speed verdicts, 20-block pooled scope, early-stop seeds, roofline floor, and guard verdicts.
        self.assertIn(f"**passed** the geometric-mean threshold at {self.values['e17_8bit_geo']}", self.md)
        self.assertIn(f"**failed** the 0.97× minimum ratio ({self.values['e17_8bit_min']})", self.md)
        self.assertIn("across the 20 non-chat primary blocks", self.md)
        self.assertIn(self.values["ch_sc_early_seeds"], self.md)
        self.assertIn(self.values["ch_sc_early_toks"], self.md)
        self.assertIn(self.values["p0_m6_moe_floor"], self.md)
        self.assertIn("Hardware guard verdicts", ev_html)
        guards = json.loads(self.values["guard_verdicts_json"])
        self.assertEqual(len(guards), 8)
        for g in guards:
            self.assertIn(g["path"], ev_html)
            self.assertIn("<td>true</td>", ev_html)

    def test_r14_regression_guards(self) -> None:
        ev_html = publish.EVIDENCE_HTML.read_text(encoding="utf-8")
        preview_path = publish.HERE / f"{publish.SLUG}.preview.html"
        self.assertNotIn("\u2014", preview_path.read_text(encoding="utf-8"))

        # Archive-wide guard.json check: caption must match actual 29-file archive truth.
        tps_root = publish.HERE.parent.parent.parent
        all_guards = sorted(
            list((tps_root / "experiments/18-qwen4-kernel-fusion").rglob("guard.json"))
            + list((tps_root / "experiments/19-qwen4-context-and-qa").rglob("guard.json"))
        )
        ok_false = 0
        with_viol = 0
        for gp in all_guards:
            gd = json.loads(gp.read_text(encoding="utf-8"))
            if gd.get("ok") is not True:
                ok_false += 1
                if gd.get("violations"):
                    with_viol += 1
        self.assertEqual((len(all_guards), ok_false, with_viol), (29, 17, 7))
        self.assertNotIn("every recorded run", ev_html)
        self.assertIn("eight published runs", ev_html)
        self.assertIn("17 earlier failed", ev_html)

        # Opening, roofline grammar/ratios, EOS completion, clocks, Table numbering, and Exp 20 closing.
        self.assertIn(f"**{self.values['ch_math_champ_s']} seconds**", self.md.split("## Experiment 16:")[0])
        self.assertIn("fused Metal kernels and block drafting", self.md.split("## Experiment 16:")[0])
        self.assertNotIn("a **8.70 ms**", self.md)
        self.assertIn("an **8.70 ms**", self.md)
        self.assertIn("1.37×", self.md)
        self.assertIn("3.25 ms", self.md)
        self.assertIn("end-of-sequence token", self.md)
        self.assertIn("sampled champion clocks", self.md)
        self.assertIn("sampled and greedy modes", self.md)
        self.assertNotIn("Table 6a", self.md)

        closing = self.md.split("### Where the two-series investigation stands")[1].split("::: {.pagebreak}")[0]
        for req in ("unpublished local Experiment 20", "four open freeze blockers", "+0.0900 nats", "practical lesson"):
            self.assertIn(req, closing)
        self.assertNotIn("experiments/20-qwen4-drafter-alignment-and-gguf/", closing)

    def test_r14_hotfix_regression_guards(self) -> None:
        ev_html = publish.EVIDENCE_HTML.read_text(encoding="utf-8")
        lo = self.values["q_t3_raw5_lo"]
        hi = self.values["q_t3_raw5_hi"]
        callout = self.md.split('title="Summary of results: Quality contract"}', 1)[1].split(":::", 1)[0]
        self.assertNotIn("worst plausible", callout)
        self.assertIn("lower confidence bound", callout)
        self.assertIn(lo, callout)
        self.assertIn(hi, callout)

        tbl7_and_after = self.md.split("| Tier 3 (all) |", 1)[1].split("@figure", 1)[0]
        self.assertIn(hi, tbl7_and_after.splitlines()[0])
        self.assertIn(f"95% CI [{lo}, {hi}]", tbl7_and_after)
        self.assertIn(hi, ev_html)

        self.assertNotIn("narrower 0.94", self.md)
        self.assertNotIn("for fusion to recover", self.md)
        for req in (
            "wider 0.94 GiB",
            "measured gap above the floor",
            "exceeded their three-attempt limit",
            "timed decode tokens, excluding token 1",
            "[F1](https://shriramsunder.com/writing/glossary/#gloss-f1-f2-f3)",
        ):
            self.assertIn(req, self.md)
        self.assertIn("4 diagnostic passes", ev_html)
        self.assertIn("unguarded 34-block confirm run", ev_html)

        tps_root = publish.HERE.parent.parent.parent
        all_guards = sorted(
            list((tps_root / "experiments/18-qwen4-kernel-fusion").rglob("guard.json"))
            + list((tps_root / "experiments/19-qwen4-context-and-qa").rglob("guard.json"))
        )
        ok_true = sum(1 for gp in all_guards if json.loads(gp.read_text(encoding="utf-8")).get("ok") is True)
        ok_false = sum(1 for gp in all_guards if json.loads(gp.read_text(encoding="utf-8")).get("ok") is not True)
        with_viol = sum(
            1
            for gp in all_guards
            if (gd := json.loads(gp.read_text(encoding="utf-8"))).get("ok") is not True and gd.get("violations")
        )
        self.assertEqual((len(all_guards), ok_false, with_viol, ok_true), (29, 17, 7, 12))

        # Exact Unicode callout title parity (no U+22C5 dot drift in PDF text).
        pdf_text = subprocess.check_output(
            ["pdftotext", "-layout", str(publish.PDF_OUT), "-"], text=True
        )
        for title in ("Summary of results: Speed and memory", "Summary of results: Quality contract"):
            self.assertIn(title, self.md)
            self.assertIn(title, pdf_text)

    def test_honesty_and_rejected_branches_present(self) -> None:
        pdf_text = subprocess.check_output(
            ["pdftotext", "-layout", str(publish.PDF_OUT), "-"], text=True
        )
        # Ensure every rejected branch, caveat, raw n=5 vs n=25, long_code-4096, and discordant item appear.
        required_tokens = (
            "0.989×",
            "0.983×",
            "0.999×",
            "1.010×",
            "+0.0540",
            "+0.0754",
            "−0.0436",
            "+0.1957",
            "+0.4114",
            "mbppplus_462",
            "3.24%",
        )
        for token in required_tokens:
            with self.subTest(token=token):
                self.assertIn(token, self.md)
                self.assertIn(token.replace("−", "-"), pdf_text.replace("−", "-"))

    def test_web_svgs_follow_two_font_contract(self) -> None:
        for _, stem in publish.FIGURES_MAP:
            svg = (publish.FIG_DIR / f"{stem}.svg").read_text(encoding="utf-8")
            self.assertNotIn("Libertinus", svg)
            self.assertNotIn("Newsreader", svg)
            self.assertIn("Instrument Sans", svg)
            self.assertIn("JetBrains Mono", svg)
            self.assertIn("var(--fig-", svg)

    def test_sequential_riso_reader_structure(self) -> None:
        self.assertIn("palette: riso", self.md)
        self.assertIn("edition: reader", self.md)
        headings = [
            "## Experiment 16:",
            "## Experiment 17:",
            "## Experiment 18:",
            "## Experiment 19:",
        ]
        positions = [self.md.index(h) for h in headings]
        self.assertEqual(positions, sorted(positions))
        pdf_text = subprocess.check_output(
            ["pdftotext", "-layout", str(publish.PDF_OUT), "-"], text=True
        )
        pdf_pos = [
            pdf_text.index(tok)
            for tok in ("Experiment 16:", "Experiment 17:", "Experiment 18:", "Experiment 19:")
        ]
        self.assertEqual(pdf_pos, sorted(pdf_pos))

    def test_verify_round_trip(self) -> None:
        publish.verify()


if __name__ == "__main__":
    unittest.main()
