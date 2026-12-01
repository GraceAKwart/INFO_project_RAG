"""
NutritionRAG - retrieval: three ways to retrieve chunks, so you can compare them.

  bm25    keyword search (BM25)
  dense   meaning-based search (sentence embeddings + cosine similarity)
  hybrid  both, combined with Reciprocal Rank Fusion (RRF)

Usage (from the project root, after chunk_docs.py):
    python src/retrieval.py build                      # embed every chunk (first run downloads the model)
    python src/retrieval.py search "What HbA1c defines prediabetes?" --method hybrid --k 5
    python src/retrieval.py demo                       # sample questions through all methods

Input : data/chunks.jsonl
Output: data/index/embeddings.npy
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CHUNKS = Path("data/chunks.jsonl")
INDEX_DIR = Path("data/index")
EMB_FILE = INDEX_DIR / "embeddings.npy"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # recommended for BGE queries
STOP = set("""a an the and or of in on at to for with by from as is are was were be been being this that these those
it its into than then so such which who whom whose what when where how not no do does did can could may might will would
should we our their they them he she his her i you your if but also both between during after before over under about
per via et al""".split())

DEMO_QUESTIONS = [
    "What HbA1c value defines prediabetes?",
    "What are the diagnostic criteria for metabolic syndrome?",
    "How does a Mediterranean diet affect reversion of metabolic syndrome?",
    "Does time-restricted eating improve weight loss compared with calorie restriction?",
    "What happens to LDL cholesterol on a ketogenic diet?",
    "How does the Mediterranean diet affect liver fat in NAFLD?",
    "What is the recommended sodium limit on the DASH diet?",   # expected: NOT in the corpus
]


def tokenize(text):
    """Lowercase; keep decimals (6.5) and alphanumerics (hba1c); 'low-carb' becomes 'low', 'carb'."""
    toks = re.findall(r"\d+(?:\.\d+)?|[a-z][a-z0-9]*", unicodedata.normalize("NFKC", text).lower())
    return [t for t in toks if t not in STOP]


def load_chunks():
    if not CHUNKS.exists():
        raise SystemExit(f"{CHUNKS} not found. Run chunk_docs.py first.")
    with CHUNKS.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


_ENCODER = None


def get_encoder():
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer  # imported lazily: slow to load
        print(f"Loading embedding model {DENSE_MODEL} (first run downloads about 130 MB)...")
        _ENCODER = SentenceTransformer(DENSE_MODEL)
    return _ENCODER


def build_dense(chunks):
    enc = get_encoder()
    emb = enc.encode([c["text"] for c in chunks], batch_size=32,
                     normalize_embeddings=True, show_progress_bar=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_FILE, np.asarray(emb, dtype="float32"))
    print(f"Saved {len(chunks)} embeddings to {EMB_FILE}")


class Retriever:
    def __init__(self):
        from rank_bm25 import BM25Okapi
        self.chunks = load_chunks()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.emb = np.load(EMB_FILE) if EMB_FILE.exists() else None
        if self.emb is not None and len(self.emb) != len(self.chunks):
            raise SystemExit("Embeddings do not match chunks. Re-run: python src/retrieval.py build")

    @property
    def has_dense(self):
        return self.emb is not None

    def _dense_scores(self, query):
        if self.emb is None:
            raise SystemExit("Dense index missing. Run: python src/retrieval.py build")
        qv = get_encoder().encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        return self.emb @ qv  # cosine similarity (vectors are normalised)

    def search(self, query, method="hybrid", k=5, rrf_k=60):
        n = len(self.chunks)
        bm = self.bm25.get_scores(tokenize(query)) if method in ("bm25", "hybrid") else None
        de = self._dense_scores(query) if method in ("dense", "hybrid") else None
        if method == "bm25":
            fused = bm
        elif method == "dense":
            fused = de
        else:  # Reciprocal Rank Fusion: reward chunks that rank high in either list
            def ranks(scores):
                r = np.empty(n)
                r[np.argsort(-scores)] = np.arange(n)
                return r
            fused = 1.0 / (rrf_k + ranks(bm) + 1) + 1.0 / (rrf_k + ranks(de) + 1)
        order = np.argsort(-fused)[:k]
        return [{
            "rank": r + 1,
            "score": float(fused[i]),
            "bm25": None if bm is None else float(bm[i]),
            "dense": None if de is None else float(de[i]),
            "chunk": self.chunks[i],
        } for r, i in enumerate(order)]


def pages(c):
    return f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"p.{c['page_start']}–{c['page_end']}"


def show(hits, chars=300, spaced=False):
    for h in hits:
        c = h["chunk"]
        extra = " ".join(f"{k} {h[k]:.2f}" for k in ("bm25", "dense") if h[k] is not None)
        print(f"[{h['rank']}] {c['label']} ({c['paper_type']}) {pages(c)} | score {h['score']:.3f} | {extra}")
        text = c["text"].replace("\n", " ")
        print("    " + text[:chars] + ("..." if len(text) > chars else ""))
        if spaced:
            print()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    s.add_argument("--k", type=int, default=5)
    d = sub.add_parser("demo")
    d.add_argument("--k", type=int, default=6, help="results per method (default 6)")
    d.add_argument("--chars", type=int, default=500, help="characters of each passage to print (default 500)")
    args = ap.parse_args()

    if args.cmd == "build":
        build_dense(load_chunks())
        return
    r = Retriever()
    if args.cmd == "search":
        method = args.method
        if method != "bm25" and not r.has_dense:
            print("No dense index yet (run 'python src/retrieval.py build'); falling back to bm25.")
            method = "bm25"
        show(r.search(args.query, method, args.k), chars=400)
    else:  # demo
        methods = ["bm25", "dense", "hybrid"] if r.has_dense else ["bm25"]
        if not r.has_dense:
            print("(Dense index not built yet: showing BM25 only. Run 'python src/retrieval.py build' for all three.)\n")
        for q in DEMO_QUESTIONS:
            print("=" * 100)
            print("Q:", q)
            for m in methods:
                print(f"--- {m}")
                show(r.search(q, m, args.k), chars=args.chars, spaced=True)


if __name__ == "__main__":
    main()
