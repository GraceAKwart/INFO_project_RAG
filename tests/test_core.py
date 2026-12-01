"""
Unit tests for the parts of NutritionRAG that do not need PDFs, the embedding model or an API key.

Run from the project root:   pip install pytest   then   pytest -q
"""
import csv
import re

import pytest

import chunk_docs
import common
import eval_answers
import extract_pdfs
import rag
import retrieval


# ---------- retrieval.tokenize ----------
def test_tokenize_keeps_decimals_and_alphanumerics():
    assert retrieval.tokenize("HbA1c 6.5% defines diabetes") == ["hba1c", "6.5", "defines", "diabetes"]


def test_tokenize_drops_stopwords_and_splits_hyphens():
    assert retrieval.tokenize("the low-carb diet") == ["low", "carb", "diet"]


# ---------- chunk_docs ----------
def test_split_sentences_keeps_et_al_together():
    text = "Smith et al. reported a result. A second sentence follows."
    assert len(chunk_docs.split_sentences(text)) == 2


def test_cap_long_splits_huge_sentences():
    words = " ".join(["w"] * 250)
    pieces = chunk_docs.cap_long(words)
    assert len(pieces) == 3 and all(len(p.split()) <= 100 for p in pieces)


def test_chunk_pages_covers_all_text_with_overlap():
    page = {"page": 1, "text": " ".join(f"Sentence number {i} has some words in it." for i in range(120))}
    units, ranges = chunk_docs.chunk_pages([page], target=100, overlap=20)
    assert ranges[0][0] == 0 and ranges[-1][1] == len(units)
    assert all(b[0] < a[1] for a, b in zip(ranges, ranges[1:]))      # neighbours overlap


def test_pretty_label():
    assert chunk_docs.pretty_label("DelgadoLista_2022_CORDIOPREV.pdf") == "Delgado Lista 2022"


# ---------- extract_pdfs ----------
def test_dehyphenate_rejoins_split_words_but_keeps_real_compounds():
    vocab = {"metabolic", "meta", "bolic", "low", "carbohydrate", "low-carbohydrate"}
    text = "meta-\nbolic syndrome on a low-\ncarbohydrate diet"
    assert extract_pdfs.dehyphenate(text, vocab) == "metabolic syndrome on a low-carbohydrate diet"


# ---------- rag ----------
class FakeRetriever:
    has_dense = True

    def search(self, query, method="hybrid", k=5):
        chunk = {"label": "Lu 2024", "paper_type": "Review", "page_start": 9, "page_end": 9,
                 "text": "HbA1c 5.7-6.4% defines prediabetes.", "paper_id": "P08", "citation": "Lu (2024)."}
        return [{"rank": 1, "score": 1.0, "bm25": 1.0, "dense": 0.8, "chunk": chunk}]


def test_build_prompt_numbers_sources_and_repeats_question():
    prompt = rag.build_prompt("What is prediabetes?", FakeRetriever().search("q"))
    assert "[1] Lu 2024 (Review)" in prompt and "QUESTION: What is prediabetes?" in prompt


def test_answer_question_parses_citations():
    res = rag.answer_question("q", FakeRetriever(), chat=lambda m, s, u: "- HbA1c 5.7-6.4% [1].")
    assert res["cited"] == [1] and not res["not_found"] and res["warning"] is None


def test_answer_question_flags_missing_citations():
    res = rag.answer_question("q", FakeRetriever(), chat=lambda m, s, u: "- An answer without a source.")
    assert res["cited"] == [] and res["warning"]


def test_answer_question_not_found_from_model():
    res = rag.answer_question("q", FakeRetriever(), chat=lambda m, s, u: "NOT_FOUND")
    assert res["not_found"] and res["gate"] == "model" and res["answer"] == rag.NOT_FOUND_TEXT


def test_answer_question_retrieval_gate_skips_model():
    def must_not_run(m, s, u):
        raise AssertionError("the model should not be called")
    res = rag.answer_question("q", FakeRetriever(), min_dense=0.95, chat=must_not_run)
    assert res["not_found"] and res["gate"] == "retrieval"


def test_answer_question_requires_a_chat_function():
    with pytest.raises(ValueError):
        rag.answer_question("q", FakeRetriever())


# ---------- evaluation helpers ----------
def test_paper_matches_respects_word_boundary():
    assert common.paper_matches("Li 2022", ["Li"])
    assert not common.paper_matches("Liu 2022", ["Li"])
    assert not common.paper_matches("Libby 2019", ["Li"])
    assert common.paper_matches("Delgado Lista 2022", ["Delgado"])


def test_question_file_is_consistent():
    qs = common.load_questions("evaluation/eval_questions.csv")
    assert len(qs) == 36
    answerable = [q for q in qs if q["answerable"] == "yes"]
    assert len(answerable) == 31 and len(qs) - len(answerable) == 5
    for q in answerable:
        assert q["id"] in eval_answers.KEY                       # every answerable question has a key fact
        for pattern in q["must_match_patterns"].split(" ;; "):
            re.compile(pattern)                                  # every pattern is a valid regex


def test_check_marks_correct_refusal_of_out_of_corpus_question():
    q = {"id": "Q32", "answerable": "no", "expected_papers": ""}
    res = {"not_found": True, "cited": [], "hits": [], "answer": rag.NOT_FOUND_TEXT}
    assert eval_answers.check(q, res)["auto_pass"] is True


def test_check_marks_answer_to_out_of_corpus_question_as_failure():
    q = {"id": "Q33", "answerable": "no", "expected_papers": ""}
    res = {"not_found": False, "cited": [1], "hits": [{"chunk": {"label": "Liu 2022"}}], "answer": "1200 kcal [1]"}
    assert eval_answers.check(q, res)["auto_pass"] is False
