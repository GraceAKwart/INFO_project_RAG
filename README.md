# NutritionRAG

A domain-specific retrieval-augmented generation (RAG) system for nutrition and dietetics. It answers
questions about diabetes, metabolic syndrome, fatty liver disease, cardiovascular disease and common
dietary patterns **only from a curated set of 14 peer-reviewed papers**, cites the papers it used, and
replies "not found" when the papers do not support an answer.

Course project for an information retrieval course. Author: **Grace Amaning-Kwarteng**, **Information Retrieval Class, Fall 2026.**.

## Quick start (for reviewers)

The repository already contains the PDFs, the extracted text, the chunks and the embeddings, so the system runs right after installation:

```bash
python -m venv venv && source venv/Scripts/activate     # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python src/retrieval.py search "What HbA1c value defines prediabetes?" --k 2     # search only, no API key
export LLM_API_KEY=your-gemini-key && streamlit run src/app.py                  # cited answers in the browser
```

## What it does

1. **Extracts and cleans** text from 14 research-paper PDFs (headers, footers and reference lists removed).
2. **Chunks** the text into overlapping passages (about 250 words, 40-word overlap, sentence-aware).
3. **Retrieves** passages with three methods that can be compared: BM25 (keywords), dense embeddings
   (meaning) and hybrid (both, fused with Reciprocal Rank Fusion).
4. **Generates** a short, cited answer with Google Gemini (`gemini-3.1-flash-lite`) that may use only the retrieved passages.
5. **Evaluates** retrieval and answers on 36 questions (31 answerable, 5 outside the corpus).

```mermaid
flowchart LR
    A[14 PDFs] --> B[extract_pdfs.py<br/>clean text]
    B --> C[chunk_docs.py<br/>605 chunks]
    C --> D[retrieval.py<br/>BM25 / dense / hybrid]
    Q[Question] --> D
    D -->|top 8 passages| E[rag.py<br/>Gemini answer + citations]
    E --> F[app.py<br/>web interface]
    E --> G[evaluation/]
```

## Repository layout

```
NutritionRAG/
  README.md                this file
  requirements.txt         Python dependencies
  .streamlit/config.toml   colour theme of the web app
  src/                     the system
    extract_pdfs.py          PDFs -> cleaned text (data/extracted/)
    chunk_docs.py            cleaned text -> chunks (data/chunks.jsonl)
    retrieval.py             BM25, dense and hybrid retrieval; builds data/index/
    rag.py                   retrieval + Gemini answer, citations and "not found" rule
    app.py                   Streamlit web interface
  data/                    corpus and derived data (see data/README.md)
  tests/                   unit tests (pytest)
  evaluation/              questions, scoring scripts and results
    common.py                helpers shared by the two scripts below
    eval_questions.csv       36 evaluation questions with expected papers and answers
    eval_retrieval.py        scores the three retrieval methods
    eval_answers.py          runs the full pipeline on every question and checks the answers
    results/                 retrieval scores and scored answers (5 and 8 passages)
  docs/
    API.md                   functions and command-line options
    EVALUATION.md            method, results and failure analysis
    failure_analysis.xlsx    failure analysis table
```

## Installation

Requires Python 3.10 or newer.

```bash
git clone <this-repository-url>
cd NutritionRAG
python -m venv venv
source venv/Scripts/activate        # Windows (Git Bash);  Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Data setup

Put the 14 PDFs in `data/pdfs/` and keep `data/NutritionRAG_Corpus.xlsx` in `data/`
(it lists each paper's ID, short label, citation and type). See `data/README.md`.

## Usage

Always run commands **from the project root** (the folder that contains `src/` and `data/`).

**1. Build the data** (once)

```bash
python src/extract_pdfs.py          # PDFs -> data/extracted/
python src/chunk_docs.py            # -> data/chunks.jsonl  (605 chunks)
python src/retrieval.py build       # -> data/index/embeddings.npy  (downloads the embedding model once)
```

**2. Search only** (no API key needed)

```bash
python src/retrieval.py search "What HbA1c value defines prediabetes?" --method hybrid --k 5
python src/retrieval.py demo        # sample questions through all three methods
```

**3. Ask questions with cited answers** (needs a Gemini API key)

Get a free key at <https://aistudio.google.com/apikey>, then set it in your terminal (never save it in a file):

```bash
export LLM_API_KEY=your-key-here
python src/rag.py "Did time-restricted eating improve weight loss compared with calorie restriction?"
python src/rag.py                    # interactive mode
```

**4. Web interface**

```bash
streamlit run src/app.py             # opens http://localhost:8501
```

The sidebar lets you choose the retrieval method and the number of passages sent to the model.

**5. Evaluation**

```bash
python evaluation/eval_retrieval.py              # retrieval scores (no API key needed)
python evaluation/eval_answers.py                # 36 questions through Gemini, about 12 minutes
python evaluation/eval_answers.py --k 5 --out evaluation/results/answers_k5.csv
```

**6. Tests**

```bash
pip install -r requirements-dev.txt
pytest -q                          # 17 unit tests, no API key or model download needed
```

All options are listed in `docs/API.md`.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `No API key found` | Run `export LLM_API_KEY=your-key` in the same terminal before `rag.py`, `app.py` or `eval_answers.py` |
| `Provider error 503` / `rate limit reached` | Gemini is busy or the free tier limit was hit. The scripts retry automatically; run the command again if it still fails |
| `HTTP 404` from the provider | The model name was retired. Pass `--model <new-name>`; the error message names the replacement |
| `Dense index missing` | Run `python src/retrieval.py build`, or use `--method bm25` |
| `chunks.jsonl not found` | Run the data-building commands in step 1 |
| First search is slow | The embedding model loads once (about a minute); later searches are faster |

## Results (summary)

Retrieval, 31 answerable questions. A passage counts as relevant only if it comes from an expected paper
**and** contains the answer text.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | Recall@5 |
|---|---|---|---|---|---|---|
| BM25 | 0.39 | 0.52 | 0.61 | 0.74 | 0.48 | 0.32 |
| Dense | 0.26 | 0.45 | 0.58 | 0.77 | 0.38 | 0.30 |
| Hybrid | 0.32 | 0.48 | 0.71 | 0.84 | 0.46 | 0.37 |

BM25 ranks the right passage first most often; hybrid finds an answer-bearing passage somewhere in the
top 5 and top 10 most often, so it is the default.

Answer quality (accuracy scored 0 to 2 by hand, with automatic checks):

| Passages sent to Gemini | Wrongly refused (of 31) | Mean accuracy | Out-of-corpus refused (of 5) |
|---|---|---|---|
| 5 | 2 | 1.71 | 4 |
| 8 (default) | 0 | 1.87 | 4 |

The main failures are listed in `docs/EVALUATION.md` and `docs/failure_analysis.xlsx`: answer passages
ranked just outside the top results, Gemini reading a subgroup result as an overall result, retrieval
dominated by one paper, and one out-of-corpus question that was answered instead of refused.

## Limitations

- Only 14 papers; questions outside them should be refused.
- Tables are flattened and figures are images, so facts that appear only in figures are not retrievable.
- The evaluation set is small (31 answerable questions) and scored once by hand, so small differences are not reliable.
- Gemini's answers vary between runs.
- Educational use only. Not medical advice.

## Acknowledgements

Corpus: 14 published papers listed in `data/README.md`. Embeddings: `BAAI/bge-small-en-v1.5`.
Answer model: Google Gemini through the Gemini API.
