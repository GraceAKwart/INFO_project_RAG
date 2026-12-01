"""
NutritionRAG - PDF text extraction (first step of the pipeline).

What it does:
  - re-joins words split across lines using the corpus's own vocabulary
    (meta-\\nbolic -> metabolic, but low-\\ncarbohydrate -> low-carbohydrate)
  - normalises ligatures (fi, fl) and removes stray control characters
  - removes running headers/footers and bare page numbers
  - cuts the reference list (by 'References' heading, or by numbered-list fallback)
  - records how many images/tables each page has, so you know where info may be lost

Usage (from the project root):
    python src/extract_pdfs.py
Input : data/pdfs/*.pdf
Output: data/extracted/<paper>.txt, <paper>.json, and data/extraction_report.csv
"""
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

PDF_DIR = Path("data/pdfs")
OUT_DIR = Path("data/extracted")
REPORT = Path("data/extraction_report.csv")
REF_HEADING = re.compile(r"(?im)^\s*(references|bibliography|literature cited)\s*$")
NUMBERED = re.compile(r"(?m)^\s*\d{1,3}\.\s+\S")      # lines like "12. Smith J, et al."
FIRST_REF = re.compile(r"(?m)^\s*1\.\s+\S")


def norm(line):
    """Replace digits so '641 Gardner et al.' and '642 Gardner et al.' match."""
    return re.sub(r"\d+", "#", line.strip())


def find_boilerplate(raw_pages):
    """Lines that repeat at the top/bottom of many pages = headers/footers."""
    counts = Counter()
    for raw in raw_pages:
        lines = [l for l in raw.split("\n") if l.strip()]
        for l in set(lines[:3] + lines[-3:]):
            counts[norm(l)] += 1
    cutoff = max(3, int(0.3 * len(raw_pages)))
    return {k for k, v in counts.items() if v >= cutoff and len(k) > 3}


def strip_boilerplate(raw, boiler):
    kept = [
        l for l in raw.split("\n")
        if norm(l) not in boiler and not re.fullmatch(r"\s*\d{1,4}\s*", l)
    ]
    return "\n".join(kept)


def find_ref_fallback(stripped_pages, search_from):
    """For papers with no 'References' heading: first page (in the back part) with 8+ numbered lines."""
    for i in range(search_from, len(stripped_pages)):
        t = stripped_pages[i]
        if len(NUMBERED.findall(t)) >= 8:
            m = FIRST_REF.search(t)
            return i, (m.start() if m else 0)
    return None


def basic_clean(text):
    text = text.replace("\u00ad", "").replace("\u2010", "-").replace("\u2011", "-")
    text = unicodedata.normalize("NFKC", text)             # fi / fl ligatures -> fi / fl
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)  # stray control characters


def build_vocab(pdfs):
    """Every word seen in the corpus, ignoring words broken across lines."""
    vocab = set()
    for pdf in pdfs:
        for page in pymupdf.open(pdf):
            t = basic_clean(page.get_text("text"))
            t = re.sub(r"[A-Za-z]+-\n[A-Za-z]+", " ", t)
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*", t):
                low = tok.lower()
                vocab.add(low)
                vocab.update(low.split("-"))
    return vocab


def dehyphenate(text, vocab):
    """Decide, for each 'xxx-<newline>yyy', whether the hyphen is real (low-carb) or a line-break split (meta-bolic)."""
    def fix(m):
        a, b = m.group(1), m.group(2)
        if b[0].isupper():
            return f"{a}-{b}"                              # Med-Plus
        if f"{a}-{b}".lower() in vocab:
            return f"{a}-{b}"                              # seen elsewhere with a hyphen
        if (a + b).lower() in vocab:
            return a + b                                   # seen elsewhere as one word
        if a.lower() in vocab and b.lower() in vocab:
            return f"{a}-{b}"                              # two real words: probably a compound
        return a + b                                       # otherwise: a split word
    return re.sub(r"([A-Za-z]+)-\n([A-Za-z]+)", fix, text)


def clean(text, vocab):
    text = dehyphenate(basic_clean(text), vocab)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)           # line breaks -> spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def count_tables(page):
    try:
        return len(page.find_tables().tables)
    except Exception:
        return -1


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR.resolve()}")
        return
    print("Building vocabulary from all papers...")
    vocab = build_vocab(pdfs)

    rows = []
    for pdf in pdfs:
        doc = pymupdf.open(pdf)
        raw_pages = [p.get_text("text") for p in doc]
        boiler = find_boilerplate(raw_pages)
        search_from = int(0.4 * len(raw_pages))  # only look for References in the back part
        stripped = [strip_boilerplate(r, boiler) for r in raw_pages]
        has_heading = any(REF_HEADING.search(t) for t in stripped[search_from:])
        fallback = None if has_heading else find_ref_fallback(stripped, search_from)

        pages, refs_cut = [], False
        for i, raw in enumerate(stripped):
            if i >= search_from:
                m = REF_HEADING.search(raw)
                if m:
                    raw, refs_cut = raw[: m.start()], True
                elif fallback and i == fallback[0]:
                    raw, refs_cut = raw[: fallback[1]], True
            pages.append({
                "page": i + 1,
                "text": clean(raw, vocab),
                "n_images": len(doc[i].get_images()),
                "n_tables": count_tables(doc[i]),
            })
            if refs_cut:
                break

        full = "\n\n".join(p["text"] for p in pages)
        (OUT_DIR / f"{pdf.stem}.txt").write_text(full, encoding="utf-8")
        (OUT_DIR / f"{pdf.stem}.json").write_text(
            json.dumps({"source": pdf.name, "pages": pages}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        img_pages = sum(1 for p in pages if p["n_images"] > 0)
        tab_pages = sum(1 for p in pages if p["n_tables"] > 0)
        rows.append([pdf.name, len(doc), len(pages), len(full), len(boiler),
                     "yes" if refs_cut else "NOT FOUND", img_pages, tab_pages])
        print(f"{pdf.name[:50]:50} kept {len(pages):2}/{len(doc):2} pages | "
              f"refs cut: {'yes' if refs_cut else 'NOT FOUND'} | "
              f"img pages: {img_pages} | table pages: {tab_pages}")

    with REPORT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "pages_total", "pages_kept", "chars", "header_footer_patterns",
                    "references_removed", "pages_with_images", "pages_with_tables"])
        w.writerows(rows)
    print(f"\nDone. Report saved to {REPORT}")


if __name__ == "__main__":
    main()
