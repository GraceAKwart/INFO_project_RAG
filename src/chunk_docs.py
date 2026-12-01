"""
NutritionRAG - chunking: split the extracted papers into overlapping chunks.

Usage (from the project root, after extract_pdfs.py):
    python src/chunk_docs.py                  # defaults: ~250 words, ~40 words overlap
    python src/chunk_docs.py --words 300 --overlap 50

Input : data/extracted/*.json
Optional: data/NutritionRAG_Corpus.xlsx  (adds paper ID, short label, citation and paper type)
Output: data/chunks.jsonl  (one JSON object per chunk)
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXTRACTED = Path("data/extracted")
CORPUS_XLSX = Path("data/NutritionRAG_Corpus.xlsx")
OUT = Path("data/chunks.jsonl")
ABBREV = {"al.", "fig.", "figs.", "vs.", "e.g.", "i.e.", "no.", "dr.", "approx.", "ref.", "refs.", "eq."}


def split_sentences(text):
    """Split on sentence ends, but do not break after 'et al.', 'Fig.', 'e.g.' and similar."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[“\"])", text)
    sents = []
    for p in parts:
        if sents and sents[-1].split()[-1].lower() in ABBREV:
            sents[-1] += " " + p
        else:
            sents.append(p)
    return [s.strip() for s in sents if s.strip()]


def cap_long(sentence, max_words=120, piece=100):
    """Flattened tables can become one huge 'sentence'; cut those into fixed word windows."""
    w = sentence.split()
    if len(w) <= max_words:
        return [sentence]
    return [" ".join(w[i:i + piece]) for i in range(0, len(w), piece)]


def chunk_pages(pages, target, overlap):
    """Return (units, ranges): units are (page, sentence, n_words); ranges are (start, end) index pairs."""
    units = []
    for p in pages:
        for s in split_sentences(p["text"]):
            for piece in cap_long(s):
                units.append((p["page"], piece, len(piece.split())))
    ranges, i = [], 0
    while i < len(units):
        j, words = i, 0
        while j < len(units) and (words < target or j == i):
            words += units[j][2]
            j += 1
        ranges.append((i, j))
        if j >= len(units):
            break
        back, ow = j, 0
        while back > i + 1 and ow < overlap:      # step back to create the overlap
            back -= 1
            ow += units[back][2]
        i = back
    # merge a very short last chunk into the one before it
    if len(ranges) > 1:
        li, lj = ranges[-1]
        if sum(u[2] for u in units[li:lj]) < target * 0.5:
            ranges.pop()
            pi, _ = ranges[-1]
            ranges[-1] = (pi, lj)
    return units, ranges


def pretty_label(short_name):
    """'DelgadoLista_2022_CORDIOPREV.pdf' -> 'Delgado Lista 2022'"""
    first_two = Path(short_name).stem.split("_")[:2]
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", " ".join(first_two))


def load_corpus_map():
    meta = {}
    if not CORPUS_XLSX.exists():
        print(f"(No {CORPUS_XLSX} found: chunks will carry file names only.)")
        return meta
    try:
        from openpyxl import load_workbook
    except ImportError:
        print("openpyxl is not installed (pip install openpyxl): skipping paper metadata.")
        return meta
    ws = load_workbook(CORPUS_XLSX, data_only=True)["Corpus"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        pid, short, orig, cite, _year, typ = row[:6]
        if not pid:
            continue
        info = {"paper_id": pid, "label": pretty_label(short), "citation": cite, "paper_type": typ}
        for name in (short, orig):
            if name:
                meta[Path(name).stem.lower()] = info
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=250, help="target words per chunk")
    ap.add_argument("--overlap", type=int, default=40, help="words repeated between neighbouring chunks")
    args = ap.parse_args()

    files = sorted(EXTRACTED.glob("*.json"))
    if not files:
        print(f"No JSON files in {EXTRACTED.resolve()}. Run extract_pdfs_v2.py first.")
        return
    meta = load_corpus_map()

    total, unmatched = 0, []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"{'paper':28} {'chunks':>6} {'avg words':>10} {'min':>5} {'max':>5}")
    with OUT.open("w", encoding="utf-8") as out:
        for f in files:
            doc = json.loads(f.read_text(encoding="utf-8"))
            src = doc["source"]
            stem = Path(src).stem
            info = meta.get(stem.lower())
            if meta and not info:
                unmatched.append(src)
            info = info or {"paper_id": stem[:12], "label": stem[:30], "citation": "", "paper_type": ""}
            units, ranges = chunk_pages(doc["pages"], args.words, args.overlap)
            sizes = []
            for n, (a, b) in enumerate(ranges, start=1):
                seg = units[a:b]
                text = " ".join(u[1] for u in seg)
                rec = {
                    "chunk_id": f"{info['paper_id']}_c{n:03d}",
                    "paper_id": info["paper_id"],
                    "label": info["label"],
                    "paper_type": info["paper_type"],
                    "citation": info["citation"],
                    "source_file": src,
                    "page_start": seg[0][0],
                    "page_end": seg[-1][0],
                    "n_words": len(text.split()),
                    "text": text,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sizes.append(rec["n_words"])
            total += len(sizes)
            if sizes:
                print(f"{info['label'][:28]:28} {len(sizes):6d} {sum(sizes)/len(sizes):10.0f} {min(sizes):5d} {max(sizes):5d}")
    print(f"\nWrote {total} chunks to {OUT}")
    for u in unmatched:
        print(f"WARNING: no Corpus-sheet match for {u} (rename the PDF or edit the sheet).")


if __name__ == "__main__":
    main()
