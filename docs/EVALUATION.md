# Evaluation

## Question set

`evaluation/eval_questions.csv` has 36 questions in 6 categories: definitions and diagnosis, mechanisms,
metabolic syndrome, liver, cardiovascular, and diet comparisons (31 answerable), plus 5 questions that the
papers do not cover (out of corpus). Each answerable question has the expected paper(s), a regular expression
that the answer text must match, and a short reference answer. The patterns were checked against the real
chunks so that each one matches only a small set of chunks.

## Retrieval evaluation (`evaluation/eval_retrieval.py`)

A retrieved chunk is **relevant** if it comes from an expected paper **and** its text matches the answer
pattern. This is stricter than "right paper". Metrics at k = 1, 3, 5: hit@k (at least one relevant chunk in
the top k), precision@k, recall@k, plus MRR and the rank of the first relevant chunk.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | Recall@5 | Not found in top 10 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.39 | 0.52 | 0.61 | 0.74 | 0.48 | 0.32 | 8 |
| Dense | 0.26 | 0.45 | 0.58 | 0.77 | 0.38 | 0.30 | 7 |
| Hybrid | 0.32 | 0.48 | 0.71 | 0.84 | 0.46 | 0.37 | 5 |

Per-question rows are in `evaluation/results/retrieval_results.csv`.

- BM25 is best at ranking the right chunk first (exact numbers and terms such as HOMA-IR match well).
- Dense retrieval finds some chunks BM25 misses but ranks the right one first less often.
- Hybrid finds an answer-bearing chunk in the top 5 and top 10 most often, so it is the default.
- Dense similarity scores of answerable questions (mean 0.81, minimum 0.65) and out-of-corpus questions
  (0.67 to 0.79) overlap, so a similarity cutoff cannot reliably detect questions outside the corpus.
  The `--min-dense` gate is therefore off by default.

## Answer evaluation (`evaluation/eval_answers.py`)

Each question goes through hybrid retrieval and Gemini (`gemini-3.1-flash-lite`).

**Automatic checks:** refused or not; citations present; cited an expected paper; key fact present
(a rough pattern check, not a grade). Out-of-corpus questions pass only if refused.

**Manual scores (0 to 2):** accuracy against the reference answer, groundedness (is every claim in the cited
passages), citation correctness. First-pass scores were drafted with Claude's help and then reviewed and
agreed by the author. The scored files are in `evaluation/results/`.

| Passages sent to Gemini | Wrongly refused (of 31) | Mean accuracy | Scored 2 / 1 / 0 | Passed automatic checks | Out-of-corpus refused (of 5) |
|---|---|---|---|---|---|
| 5 | 2 | 1.71 | 25 / 3 / 3 | 25 | 4 |
| 8 (default) | 0 | 1.87 | 27 / 4 / 0 | 30 | 4 |

## Failure analysis

Full table: `docs/failure_analysis.xlsx`.

| Type | Questions | Cause |
|---|---|---|
| Retrieval miss | Q01 | The answer chunk ranked 7th, outside 5 passages; fixed by sending 8 |
| Over-cautious refusal | Q10 | Answer chunk was in the top 5 but Gemini refused; fixed with 8 passages |
| Source misread | Q20, Q21 | A men-only subgroup result reported as overall; "no difference in women" read as "no sex difference" |
| Out-of-corpus not refused | Q33 | A trial's diet detail used as a general answer |
| Retrieval diversity | Q27, Q28 | All top passages from one paper, so Lowe 2020 was not retrieved |
| Background text used | Q29 | No chunk with the trial's own result in the top 10 |
| Noise from extra passages | Q03 | An unrelated cutoff added when 8 passages were sent |
| Citation support | Q12 | Values correct, but the cited passage does not show them as the definition |
| Strict relevance metric | Q25, Q26 | Answers were right; the metric needs exact figures in the chunk |

## Limitations of the evaluation

- 31 answerable questions: differences of a few points are not reliable.
- One run per setting; Gemini's output varies between runs (Q21 may have been fixed by chance, not by 8 passages).
- Manual scoring by one person with drafts from Claude, a model from a different family than Gemini but still an LLM.
- The relevance definition depends on hand-written patterns.

## Possible improvements

Cap the number of passages per paper; re-rank passages; rewrite queries; prompt rules that label subgroup
results and refuse when the passages do not directly answer the question; repeat each question several times.
