"""Repair unnumbered destinations in the digital Spice output, then check the result."""

import re
from pathlib import Path
import subprocess
import sys

import fitz

HERE = Path(__file__).resolve().parent


def headings(doc):
    """Match visible headings, excluding running heads and body references."""
    titles = [row[1] for row in doc.get_toc()]
    found = {}
    for page in doc:
        for block in page.get_text("blocks"):
            title = re.sub(r"^\d+\s+", "", " ".join(block[4].split()))
            if title in titles and 60 < block[1] < 710:
                if title in found:
                    raise ValueError(f"Duplicate heading {title}")
                found[title] = (page.number, block[1] - 3)
    if set(found) != set(titles) or not found:
        raise ValueError(f"Cannot match PDF headings: {set(titles) - set(found)}")
    return found


def destinations(doc):
    """Read the named GoTo destinations shared by bookmarks and text links."""
    for _, title, _, detail in doc.get_toc(False):
        key, name = doc.xref_get_key(detail["xref"], "A/D")
        if key != "string":
            raise ValueError(f"Unexpected destination for {title}")
        yield title, name


def running_title(page):
    return next(
        span
        for b in page.get_text("dict")["blocks"]
        for line in b.get("lines", [])
        for span in line["spans"]
        if span["bbox"][1] < 55
    )


def repair(doc):
    targets = headings(doc)
    names = dict(destinations(doc))
    # The XeLaTeX name tree stores each destination as an indirect XYZ array.
    refs = {}
    for num in range(1, doc.xref_length()):
        if doc.xref_get_key(num, "Names")[0] == "array":
            refs.update(
                re.findall(
                    r"\(([^)]+)\)\s*(\d+) 0 R", doc.xref_get_key(num, "Names")[1]
                )
            )
    for title, (index, y) in targets.items():
        if not title.startswith(("Technical glossary", "Appendix ")):
            continue
        page = doc[index]
        ref = int(refs[names[title]])
        if "/XYZ" not in doc.xref_object(ref):
            raise ValueError("Unexpected destination array")
        doc.update_object(
            ref, f"[{page.xref} 0 R /XYZ 72 {page.rect.height - y:.2f} null]"
        )
        if title.startswith("Appendix "):
            header = running_title(page)
            if header["text"] == title:
                continue
            box = fitz.Rect(header["bbox"])
            page.add_redact_annot(box, fill=False)
            page.apply_redactions(images=0, graphics=0)
            fontpath = subprocess.check_output(
                ["kpsewhich", "LibertinusSans-Regular.otf"], text=True
            ).strip()
            face = fitz.Font(fontfile=fontpath)
            size = header["size"]
            page.insert_text(
                (box.x1 - face.text_length(title, fontsize=size), header["origin"][1]),
                title,
                fontname="RunningHead",
                fontfile=fontpath,
                fontsize=size,
                color=fitz.sRGB_to_pdf(header["color"]),
            )
    cover = doc[0]
    for address in ["shriramsunder.com", "github.com/tranquilo12/mlx-dspark"]:
        (rect,) = cover.search_for(address)
        if not any(rect.intersects(x["from"]) for x in cover.get_links()):
            cover.insert_link(
                {"kind": fitz.LINK_URI, "from": rect, "uri": "https://" + address}
            )


def check_margins(page):
    """Compare marginal notes with lines that cross the main column boundary."""
    lines = [
        line
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
    ]
    # The letter profile sets prose at 10.5 pt with a 363.7 pt measure.
    # A filename can enter the note column even on a page without a note.
    for line in lines:
        if line["bbox"][2] <= 437:
            continue
        spans = line["spans"]
        text = "".join(span["text"] for span in spans)
        if any(abs(s["size"] - 10.5) < 0.1 for s in spans) and re.search(
            r"\.(?:json|html)\b", text
        ):
            raise ValueError(
                f"Page {page.number + 1}: filename outside prose column: {text}"
            )
    # The digital profile prints notes in a smaller italic serif face.
    notes = [
        fitz.Rect(line["bbox"])
        for line in lines
        if line["bbox"][0] > page.rect.width * 0.70
        and any("Italic" in span["font"] and span["size"] < 9 for span in line["spans"])
    ]
    for note in notes:
        for line in lines:
            box = fitz.Rect(line["bbox"])
            if box.x0 >= note.x0 - 1 or box.x1 <= note.x0:
                continue
            overlap = box & note
            if overlap.width > 0.75 and overlap.height > 0.7:
                text = "".join(span["text"] for span in line["spans"])
                raise ValueError(
                    f"Page {page.number + 1}: margin overlap near {text[:50]!r}"
                )


def check(doc):
    for page in doc:
        check_margins(page)
    part = re.match(r"PART (I{1,3})\b", doc[0].get_text())
    if not part:
        raise ValueError("Missing part number on the cover")
    footer = f"Apple Silicon Inference — Part {part[1]}"
    for page in doc:
        if not any(
            block[1] > 710 and block[4].splitlines()[0].strip() == footer
            for block in page.get_text("blocks")
        ):
            raise ValueError(f"Incorrect series footer on page {page.number + 1}")
    expected = (
        "https://shriramsunder.com/papers/metal-evidence.html#part-" + part[1].lower()
    )
    if not any(
        link.get("uri") == expected for page in doc for link in page.get_links()
    ):
        raise ValueError("Missing or incorrect evidence index link")
    names = doc.resolve_names()
    targets = headings(doc)
    for title, key in destinations(doc):
        index, y = targets[title]
        dest = names[key]
        # PyMuPDF returns native PDF coordinates for named XYZ destinations.
        top = doc[index].rect.height - dest["to"][1]
        if dest["page"] != index or abs(top - y) > 15:
            raise ValueError(
                f"{title}: expected page {index + 1} at {y:.1f}, got {dest}"
            )
        if title.startswith("Appendix ") and running_title(doc[index])["text"] != title:
            raise ValueError("Incorrect appendix header")
    if len([x for x in doc[0].get_links() if x["kind"] == fitz.LINK_URI]) < 2:
        raise ValueError("Missing cover links")


def main():
    for src in sorted(HERE.glob("*.md.in")):
        path = src.with_suffix("").with_suffix(".pdf")
        with fitz.open(path) as doc:
            if sys.argv[1:] == ["--check"]:
                check(doc)
            elif not sys.argv[1:]:
                repair(doc)
                data = doc.tobytes(garbage=3, deflate=True)
                with fitz.open(stream=data, filetype="pdf") as revised:
                    check(revised)
                path.write_bytes(data)
            else:
                raise SystemExit("Expected no arguments or --check")
            print(path.name, len(doc), "pages")


if __name__ == "__main__":
    main()
