"""
NutritionRAG - evaluation: score the retrieval methods on the evaluation questions.

A retrieved chunk counts as RELEVANT if it comes from one of the expected papers AND its text
matches every pattern in 'must_match_patterns' (the answer is actually in that chunk).

Usage (run from the project root; needs data/chunks.jsonl and, for dense/hybrid, data/index/embeddings.npy):
    python evaluation/eval_retrieval.py
Input : evaluation/eval_questions.csv
Output: evaluation/results/retrieval_results.csv (one row per question x method) and a summary table.
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))   # find src/retrieval.py
from common import load_questions, paper_matches  # noqa: E402
from retrieval import Retriever  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KS = (1, 3, 5)
MAXK = 10


RESULTS = Path("evaluation/results/retrieval_results.csv")


def is_relevant(chunk, papers, pats):
    """A chunk is relevant if it is from an expected paper AND its text matches every answer pattern."""
    return (paper_matches(chunk["label"], papers)
            and all(re.search(p, chunk["text"], re.I) for p in pats))


def main():
    qs = load_questions()
    r = Retriever()
    methods = ["bm25", "dense", "hybrid"] if r.has_dense else ["bm25"]
    if len(methods) == 1:
        print("Dense index missing: scoring BM25 only (run: python src/retrieval.py build)\n")
    rows, agg = [], {m: {"n": 0, "mrr": 0.0, **{f"hit@{k}": 0 for k in KS},
                         **{f"p@{k}": 0.0 for k in KS}, **{f"r@{k}": 0.0 for k in KS}} for m in methods}
    top_dense_ooc, top_dense_ans = [], []
    for q in qs:
        answerable = q["answerable"] == "yes"
        papers = [p for p in q["expected_papers"].split("|") if p]
        pats = [p.strip() for p in q["must_match_patterns"].split(" ;; ") if p.strip()]
        rel_total = sum(is_relevant(c, papers, pats) for c in r.chunks) if answerable else 0
        for m in methods:
            hits = r.search(q["question"], m, MAXK)
            flags = [answerable and is_relevant(h["chunk"], papers, pats) for h in hits]
            first = next((i + 1 for i, x in enumerate(flags) if x), None)
            row = {"id": q["id"], "category": q["category"], "method": m, "answerable": q["answerable"],
                   "first_relevant_rank": first or "", "relevant_in_corpus": rel_total,
                   "top1": f"{hits[0]['chunk']['label']} {hits[0]['chunk']['page_start']}",
                   "top1_dense": "" if hits[0]["dense"] is None else round(hits[0]["dense"], 3)}
            if m == "dense":
                (top_dense_ans if answerable else top_dense_ooc).append(hits[0]["dense"])
            if answerable:
                a = agg[m]; a["n"] += 1; a["mrr"] += 1 / first if first else 0
                for k in KS:
                    got = sum(flags[:k]); hit = 1 if got else 0
                    row[f"hit@{k}"], row[f"p@{k}"], row[f"r@{k}"] = hit, round(got / k, 3), round(got / rel_total, 3)
                    a[f"hit@{k}"] += hit; a[f"p@{k}"] += got / k; a[f"r@{k}"] += got / rel_total
            rows.append(row)
    fields = ["id", "category", "method", "answerable", "first_relevant_rank", "relevant_in_corpus",
              *[f"{x}@{k}" for k in KS for x in ("hit", "p", "r")], "top1", "top1_dense"]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"{'method':8} {'n':>3} " + " ".join(f"{x:>7}" for x in
          [f"hit@{k}" for k in KS] + [f"P@{k}" for k in KS] + [f"R@{k}" for k in KS] + ["MRR"]))
    for m in methods:
        a = agg[m]; n = a["n"]
        vals = [a[f"hit@{k}"] / n for k in KS] + [a[f"p@{k}"] / n for k in KS] + [a[f"r@{k}"] / n for k in KS] + [a["mrr"] / n]
        print(f"{m:8} {n:>3} " + " ".join(f"{v:7.3f}" for v in vals))
    if top_dense_ooc:
        print(f"\nTop-1 dense score: answerable questions min {min(top_dense_ans):.3f} / mean "
              f"{sum(top_dense_ans)/len(top_dense_ans):.3f}; out-of-corpus max {max(top_dense_ooc):.3f}")
        print("(use this to choose --min-dense in rag.py)")
    print("\nQuestions where a method found nothing relevant in its top 10:")
    for row in rows:
        if row["answerable"] == "yes" and not row["first_relevant_rank"]:
            print(f"  {row['id']} {row['method']}")
    print(f"\nSaved {RESULTS}")


if __name__ == "__main__":
    main()
