"""Repair unnumbered destinations in the Next Chapter Two-Ink Riso Reader PDFs, then verify."""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from series_engine import pdf_meta, repair_and_check_pdf  # noqa: E402

SLUGS = [
    "chasing-100-tps-on-metal",
    "m3max-turbo-v2-v3",
    "m3max-ceilings-and-shortlists",
]
CONTACT_URLS = ["shriramsunder.com", "github.com/tranquilo12/mlx-dspark"]


def main() -> None:
    if sys.argv[1:] == ["--check"]:
        check_only = True
    elif not sys.argv[1:]:
        check_only = False
    else:
        raise SystemExit("Expected no arguments or --check")

    for src in sorted(HERE.glob("*.md.in")):
        slug = src.with_suffix("").stem
        if slug not in SLUGS:
            raise ValueError(f"Unknown Series 1 manuscript: {src.name}")
        part = SLUGS.index(slug) + 1
        pdf_path = src.with_suffix("").with_suffix(".pdf")
        repair_and_check_pdf(
            pdf_path,
            expected_footer=f"Apple Silicon Inference · Part {'I' * part}",
            evidence_url=f"https://shriramsunder.com/papers/metal-evidence.html#part-{'i' * part}",
            contact_urls=CONTACT_URLS,
            check_only=check_only,
        )
        pages, _ = pdf_meta(pdf_path)
        print(pdf_path.name, pages, "pages")


if __name__ == "__main__":
    main()
