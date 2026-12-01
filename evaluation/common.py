"""
NutritionRAG - helpers shared by the evaluation scripts (so the same logic is not written twice).
"""
import csv
import re
from pathlib import Path

QUESTIONS = Path("evaluation/eval_questions.csv")


def load_questions(path=QUESTIONS):
    """Read the evaluation questions as a list of dicts (one per row of eval_questions.csv)."""
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def paper_matches(label, papers):
    """True if a paper label such as 'Li 2022' starts with one of the expected paper names.
    The match stops at a word boundary, so 'Li' matches 'Li 2022' but not 'Liu 2022' or 'Libby 2019'."""
    return any(re.match(re.escape(p) + r"\b", label) for p in papers)
