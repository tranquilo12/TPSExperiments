"""Verification tests for unified N-series site sync (sync_site.py)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import unittest

import sync_site

HERE = Path(__file__).resolve().parent
SITE = Path("/Users/shriramsunder/Projects/personal-website/shriramsunder-site")


class SiteSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.files, cls.receipt = sync_site.build_site_payload(SITE)

    def test_manifest_is_n_series_schema_v2(self) -> None:
        self.assertEqual(self.receipt["schema_version"], 2)
        self.assertEqual(len(self.receipt["series"]), 2)
        ids = [g["id"] for g in self.receipt["series"]]
        self.assertEqual(ids, ["inkling-metal", "qwen4-metal"])
        total = sum(len(g["papers"]) for g in self.receipt["series"])
        self.assertEqual(total, 4)
        self.assertEqual(len(self.receipt["parts"]), total)
        self.assertEqual(
            set(self.receipt["publications"].keys()),
            {"inkling-metal", "qwen4-metal"},
        )

    def test_qwen4_article_structure_and_privacy(self) -> None:
        astro_path = SITE / "src/pages/writing/qwen4-35b-a3b-on-metal.astro"
        html = self.files[astro_path].decode("utf-8")
        self.assertEqual(html.count('class="pdf-download"'), 2)
        self.assertEqual(html.count('<figure class="essay-figure"'), 4)
        self.assertEqual(html.count('<b class="measure-line"'), 21)
        self.assertIn('id="appendix-b"', html)
        self.assertIn('href="/papers/qwen4-evidence.html#part-i"', html)
        for pat in sync_site.FORBIDDEN_SITE_PATTERNS:
            self.assertIsNone(pat.search(html), f"Forbidden match {pat.pattern} in qwen4 astro")

    def test_glossary_targets_resolve(self) -> None:
        glossary = (SITE / "src/pages/writing/glossary.astro").read_text(encoding="utf-8")
        glossary_ids = set(re.findall(r'id="(gloss-[^"]+)"', glossary))
        astro_path = SITE / "src/pages/writing/qwen4-35b-a3b-on-metal.astro"
        html = self.files[astro_path].decode("utf-8")
        targets = set(re.findall(r'href="/writing/glossary/#(gloss-[^"]+)"', html))
        self.assertGreaterEqual(len(targets), 6)
        self.assertEqual(targets - glossary_ids, set())

    def test_tamper_rejected_by_forbidden_check(self) -> None:
        with self.assertRaisesRegex(ValueError, "Forbidden text"):
            sync_site._check_forbidden("sample.astro", "Built with Tufte layout")
        with self.assertRaisesRegex(ValueError, "Forbidden text"):
            sync_site._check_forbidden("sample.astro", "/Users/alice/test")

    def test_site_hashes_match_generated_payload(self) -> None:
        index_path = SITE / "src/pages/writing/index.astro"
        for path, data in self.files.items():
            if path == index_path:
                continue
            rel = str(path.relative_to(SITE))
            self.assertEqual(self.receipt["files"][rel], sha256(data).hexdigest(), rel)
        self.assertEqual(
            self.receipt["files"]["src/pages/writing/glossary.astro"],
            sha256((SITE / "src/pages/writing/glossary.astro").read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
