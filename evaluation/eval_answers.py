"""
NutritionRAG - evaluation: run every evaluation question through the full pipeline
(hybrid retrieval -> Gemini answer) and check the answers.

Usage (run from the project root, venv active, key set with: export LLM_API_KEY=your-key-here):
    python evaluation/eval_answers.py                      # all 36 questions (about 10-15 minutes)
    python evaluation/eval_answers.py --limit 3            # quick test on the first 3 questions
    python evaluation/eval_answers.py --k 5 --out evaluation/results/answers_k5.csv

Input : evaluation/eval_questions.csv
Output: evaluation/results/answers.csv  (answers + automatic checks + empty columns for manual scores)
If it stops part-way (rate limit, internet), run it again: finished questions are skipped.
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))   # find src/rag.py
from common import load_questions, paper_matches  # noqa: E402
from rag import answer_question, make_hosted_chat  # noqa: E402
from retrieval import Retriever  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PAUSE = 8  # seconds between questions, to stay under the free-tier rate limit

# A simple key fact that a correct answer should contain (a rough automatic check, not a grade).
KEY = {
    "Q01": r"5\.7", "Q02": r"6\.5", "Q03": r"(7(\.0)?\s*mmol|126)", "Q04": r"(11\.1|200)", "Q05": r"(5\.6|6\.1)",
    "Q06": r"insulin resistance", "Q07": r"ectopic|lipid", "Q08": r"clamp|HOMA", "Q09": r"2\.5",
    "Q10": r"(102|88)", "Q11": r"EGIR|WHO|AACE|IDF|ATP", "Q12": r"150", "Q13": r"958|28\.2|revers",
    "Q14": r"960|50\.0|incid|develop", "Q15": r"nuts|prevalence", "Q16": r"39", "Q17": r"improv",
    "Q18": r"inflammation|fibrosis|hepatocyte|stellate", "Q19": r"5\.6|steat", "Q20": r"0[.·]7",
    "Q21": r"\bmen\b", "Q22": r"100", "Q23": r"foam cell|macrophage|intima", "Q24": r"caus",
    "Q25": r"9\s*%|7\s*%|no significant difference", "Q26": r"10\s*%|increas|rise|rose", "Q27": r"8\.0|6\.3|0\.26|did not produce greater|similar",
    "Q28": r"lean", "Q29": r"10\s*%|decreas|lower|reduc", "Q30": r"walk", "Q31": r"8\.4|6\.3|2\.1",
}
FIELDS = ["id", "category", "question", "answerable", "expected_papers", "reference_answer",
          "answer", "not_found", "cited_papers", "has_citations", "cited_expected_paper",
          "key_fact_found", "auto_pass", "seconds",
          "score_accuracy_0to2", "score_groundedness_0to2", "score_citations_0to2", "notes"]


def check(q, res):
    answerable = q["answerable"] == "yes"
    papers = [p for p in q["expected_papers"].split("|") if p]
    cited = [res["hits"][n - 1]["chunk"]["label"] for n in res["cited"]]
    nf = res["not_found"]
    row = {"not_found": nf, "cited_papers": "; ".join(sorted(set(cited))),
           "has_citations": "" if nf else bool(res["cited"]),
           "cited_expected_paper": "", "key_fact_found": ""}
    if answerable and not nf:
        row["cited_expected_paper"] = any(paper_matches(c, papers) for c in cited)
        row["key_fact_found"] = bool(re.search(KEY[q["id"]], res["answer"], re.I))
        row["auto_pass"] = row["has_citations"] and row["cited_expected_paper"] and row["key_fact_found"]
    elif answerable:
        row["auto_pass"] = False          # refused a question that is in the corpus
    else:
        row["auto_pass"] = nf             # out-of-corpus: the correct behaviour is to refuse
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.1-flash-lite")
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="evaluation/results/answers.csv", help="results file name")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (for a quick test)")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
    chat = make_hosted_chat("gemini", key)
    questions = load_questions()
    if args.limit:
        questions = questions[:args.limit]
    done = {}
    if OUT.exists():
        done = {r["id"]: r for r in csv.DictReader(open(OUT, encoding="utf-8-sig"))
                if not r["answer"].startswith("ERROR")}   # rows that failed are retried
    r = Retriever()
    rows, errors = [], 0
    for q in questions:
        if q["id"] in done:
            rows.append(done[q["id"]]); continue
        print(f"{q['id']}  {q['question']}")
        base = {f: "" for f in FIELDS}
        base.update({f: q[f] for f in ("id", "category", "question", "answerable", "expected_papers", "reference_answer")})
        try:
            t0 = time.time()
            res = answer_question(q["question"], r, args.method, args.k, args.model, 0.0, chat=chat)
            base.update(check(q, res))
            base["answer"] = res["answer"]
            base["seconds"] = round(time.time() - t0, 1)
            errors = 0
        except (Exception, SystemExit) as e:
            base["answer"] = f"ERROR: {e}"
            errors += 1
            print("   error:", str(e)[:150])
        rows.append(base)
        with OUT.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
        if errors >= 3:
            print("Three errors in a row: stopping. Fix the problem and run again; finished questions are kept.")
            break
        time.sleep(PAUSE)

    ok = [x for x in rows if not x["answer"].startswith("ERROR")]
    ans = [x for x in ok if x["answerable"] == "yes"]
    ooc = [x for x in ok if x["answerable"] == "no"]
    t = lambda v: str(v) == "True"
    print("\n===== SUMMARY =====")
    print(f"Answerable questions run: {len(ans)}")
    print(f"  wrongly refused ('not found'): {sum(t(x['not_found']) for x in ans)}")
    print(f"  answers with citations:        {sum(t(x['has_citations']) for x in ans)}")
    print(f"  cited an expected paper:       {sum(t(x['cited_expected_paper']) for x in ans)}")
    print(f"  key fact found:                {sum(t(x['key_fact_found']) for x in ans)}")
    print(f"  passed all automatic checks:   {sum(t(x['auto_pass']) for x in ans)}")
    print(f"Out-of-corpus questions run: {len(ooc)}")
    print(f"  correctly refused:             {sum(t(x['not_found']) for x in ooc)}")
    print(f"\nSaved {OUT}. Now fill in the three score columns (0 to 2) for each row.")


if __name__ == "__main__":
    main()
