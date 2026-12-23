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
        self.assertEqual(len(re.findall(r'<b class="measure-line(?:\s|")', html)), 26)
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
        for path, data in self.files.items():
            rel = str(path.relative_to(SITE))
            self.assertEqual(self.receipt["files"][rel], sha256(data).hexdigest(), rel)
        self.assertEqual(
            self.receipt["files"]["src/pages/writing/glossary.astro"],
            sha256((SITE / "src/pages/writing/glossary.astro").read_bytes()).hexdigest(),
        )

    def test_contents_nav_matches_roadmap_toc_for_all_papers(self) -> None:
        slugs = [
            "chasing-100-tps-on-metal",
            "m3max-turbo-v2-v3",
            "m3max-ceilings-and-shortlists",
            "qwen4-35b-a3b-on-metal",
        ]
        for slug in slugs:
            html = self.files[SITE / "src/pages/writing" / f"{slug}.astro"].decode("utf-8")
            m_contents = re.search(r'<nav\b[^>]*id="contents"[^>]*>([\s\S]*?)</nav>', html)
            m_roadmap = re.search(r'<nav\b[^>]*id="roadmap-toc"[^>]*>([\s\S]*?)</nav>', html)
            self.assertIsNotNone(m_contents, f"missing #contents in {slug}")
            self.assertIsNotNone(m_roadmap, f"missing #roadmap-toc in {slug}")
            c_hrefs = re.findall(r'href="#([^"]+)"', m_contents.group(1))
            r_hrefs = re.findall(r'href="#([^"]+)"', m_roadmap.group(1))
            self.assertEqual(c_hrefs, r_hrefs, f"#contents != #roadmap-toc in {slug}")

    def test_glossary_backlinks_match_article_sections(self) -> None:
        glossary = (SITE / "src/pages/writing/glossary.astro").read_text(encoding="utf-8")
        items = re.findall(
            r'<div class="glossary-item" id="(gloss-[^"]+)">([\s\S]*?)</div>', glossary
        )
        self.assertGreaterEqual(len(items), 49)
        for gid, body in items:
            links = re.findall(r'href="/writing/([^/#"]+)/?(?:#([^"]+))?"', body)
            self.assertTrue(links, f"orphan glossary term #{gid} has no backlinks")
            for slug, sec in links:
                html = self.files[SITE / "src/pages/writing" / f"{slug}.astro"].decode("utf-8")
                if not sec:
                    # Intro region before the first H2
                    intro = html.split("<h2 ", 1)[0]
                    self.assertIn(
                        f'href="/writing/glossary/#{gid}"',
                        intro,
                        f"#{gid} backlink to {slug} (intro) not referenced before first H2",
                    )
                else:
                    m_sec = re.search(rf'<(?:h2|details)[^>]*id="{re.escape(sec)}"[^>]*>', html)
                    self.assertIsNotNone(m_sec, f"missing #{sec} in {slug} for #{gid}")
                    tail = html[m_sec.start():]
                    next_h2 = re.search(r'<(?:h2|details)\s', tail[1:])
                    region = tail[: next_h2.start() + 1] if next_h2 else tail
                    self.assertIn(
                        f'href="/writing/glossary/#{gid}"',
                        region,
                        f"#{gid} backlink to {slug}#{sec} not referenced inside #{sec}",
                    )

    def test_glossary_definitions_verbatim_parity(self) -> None:
        from html import unescape

        glossary = (SITE / "src/pages/writing/glossary.astro").read_text(encoding="utf-8")
        web_defs: dict[str, str] = {}
        for gid, dd_html in re.findall(
            r'<div class="glossary-item" id="(gloss-[^"]+)">\s*<dt>[^<]+</dt>\s*<dd>([\s\S]*?)\s*<span class="glossary-refs">',
            glossary,
        ):
            txt = re.sub(r"<[^>]+>", "", dd_html)
            web_defs[gid] = re.sub(r"\s+", " ", unescape(txt)).strip()
        md_paths = [
            HERE / "chasing-100-tps-on-metal.md",
            HERE / "m3max-turbo-v2-v3.md",
            HERE / "m3max-ceilings-and-shortlists.md",
            HERE / "qwen4/qwen4-35b-a3b-on-metal.md",
        ]
        for mp in md_paths:
            md = mp.read_text(encoding="utf-8")
            for gid, para in re.findall(r"### [^\n]+ \{#(gloss-[^}]+)\}\n\n([^\n]+)", md):
                clean_md = re.sub(r"`([^`]+)`", r"\1", para)
                clean_md = re.sub(r"\s+", " ", clean_md).strip()
                self.assertIn(gid, web_defs, f"missing #{gid} in glossary.astro (from {mp.name})")
                self.assertEqual(clean_md, web_defs[gid], f"glossary drift for #{gid} in {mp.name}")

    def test_zero_em_dashes_across_all_site_outputs(self) -> None:
        check_paths = [
            SITE / "src/layouts/Writing.astro",
            SITE / "src/pages/writing/chasing-100-tps-on-metal.astro",
            SITE / "src/pages/writing/m3max-turbo-v2-v3.astro",
            SITE / "src/pages/writing/m3max-ceilings-and-shortlists.astro",
            SITE / "src/pages/writing/qwen4-35b-a3b-on-metal.astro",
            SITE / "src/pages/writing/index.astro",
            SITE / "src/pages/writing/glossary.astro",
            SITE / "public/papers/metal-evidence.html",
            SITE / "public/papers/qwen4-evidence.html",
        ]
        for p in check_paths:
            txt = self.files[p].decode("utf-8") if p in self.files else p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"em dash found in {p.relative_to(SITE)}")
        idx_html = self.files[SITE / "src/pages/writing/index.astro"].decode("utf-8")
        descs = re.findall(r'<p class="series-part__desc">([\s\S]*?)</p>', idx_html)
        self.assertEqual(len(descs), 4)
        for d in descs:
            first_s = re.split(r"(?<=[.!?])\s+", d.strip())[0]
            self.assertLessEqual(len(first_s.split()), 26, f"teaser first sentence >26w: {first_s}")
            self.assertLessEqual(len(d.split()), 60, f"teaser >60w: {d}")

    def test_hotfix_turbo_glossary_and_helper_escapes(self) -> None:
        part2_md = (HERE / "m3max-turbo-v2-v3.md").read_text(encoding="utf-8")
        self.assertIn("### Turbo kernels {#gloss-turbo}", part2_md)
        for p in (HERE / "evidence.py", SITE / "src/scripts/reading-layout.js"):
            self.assertNotIn("\u2014", p.read_text(encoding="utf-8"), f"literal em dash in {p}")


if __name__ == "__main__":
    unittest.main()
