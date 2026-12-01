# API and command-line reference

All commands run from the project root. All modules live in `src/`; the evaluation scripts add `src/` to the
Python path, so they can import them.

## Command-line scripts

| Command | What it does | Options |
|---|---|---|
| `python src/extract_pdfs.py` | Cleans every PDF in `data/pdfs/` and writes `data/extracted/*.txt`, `*.json` and `data/extraction_report.csv` | none |
| `python src/chunk_docs.py` | Splits the extracted text into `data/chunks.jsonl` | `--words 250` target words per chunk; `--overlap 40` words shared by neighbouring chunks |
| `python src/retrieval.py build` | Embeds every chunk and saves `data/index/embeddings.npy` | none |
| `python src/retrieval.py search "<query>"` | Prints the top passages | `--method bm25\|dense\|hybrid` (default hybrid); `--k 5` |
| `python src/retrieval.py demo` | Runs 7 sample questions through all three methods | `--k 6`; `--chars 500` characters shown per passage |
| `python src/rag.py "<question>"` | Retrieves passages, asks Gemini, prints a cited answer. With no question it is interactive; with `demo` it runs the sample questions | see below |
| `streamlit run src/app.py` | Starts the web interface | Streamlit's own options |
| `python evaluation/eval_retrieval.py` | Scores BM25, dense and hybrid on the evaluation questions | none |
| `python evaluation/eval_answers.py` | Runs the evaluation questions through the full pipeline and checks the answers | `--model`, `--method`, `--k`, `--limit N`, `--out FILE` |

### Options of `src/rag.py`

| Option | Default | Meaning |
|---|---|---|
| `--method` | `hybrid` | Retrieval method: `bm25`, `dense` or `hybrid` |
| `--k` | `8` | Number of passages given to the model |
| `--backend` | `gemini` | `gemini`, `anthropic`, `openai` (any OpenAI-compatible provider) or `ollama` (local) |
| `--model` | `gemini-3.1-flash-lite` | Model name for the chosen backend |
| `--base-url` | none | Endpoint for `--backend openai` |
| `--min-dense` | `0.0` | Optional gate: if the best dense similarity is below this value, answer "not found" without calling the model (off by default) |
| `--max-words` | `0` | Keep only the first N words of each passage (0 keeps all) |

The API key is read from the environment variable `LLM_API_KEY` (or `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`).
It is never stored in a file.

## Python functions

### `src/extract_pdfs.py`

| Function | Purpose |
|---|---|
| `build_vocab(pdfs)` | Set of every word in the corpus, used to decide whether a hyphen at a line break is real (`low-carbohydrate`) or a split word (`meta-bolic`) |
| `dehyphenate(text, vocab)` | Applies that decision to a text |
| `find_boilerplate(raw_pages)` / `strip_boilerplate(raw, boiler)` | Detect and remove repeated headers/footers and bare page numbers |
| `find_ref_fallback(stripped_pages, search_from)` | Finds where the reference list starts in papers without a "References" heading |
| `basic_clean(text)` / `clean(text, vocab)` | Normalise ligatures and control characters, join lines |
| `count_tables(page)` | Number of tables PyMuPDF detects on a page |

### `src/chunk_docs.py`

| Function | Purpose |
|---|---|
| `split_sentences(text)` | Sentence splitter that does not break after "et al.", "Fig." and similar |
| `cap_long(sentence, max_words=120, piece=100)` | Cuts very long "sentences" (flattened tables) into 100-word windows |
| `chunk_pages(pages, target, overlap)` | Returns `(units, ranges)`: sentence units `(page, text, n_words)` and index ranges that form overlapping chunks |
| `load_corpus_map()` | Reads `NutritionRAG_Corpus.xlsx` and maps file names to paper ID, label, citation and type |
| `pretty_label(short_name)` | `DelgadoLista_2022_...pdf` becomes `Delgado Lista 2022` |

### `src/retrieval.py`

| Name | Purpose |
|---|---|
| `tokenize(text)` | Lowercase tokens that keep decimals (`6.5`) and alphanumerics (`hba1c`) and drop stopwords |
| `load_chunks()` | Reads `data/chunks.jsonl` into a list of dicts |
| `build_dense(chunks)` | Embeds the chunks with `BAAI/bge-small-en-v1.5` and saves `data/index/embeddings.npy` |
| `Retriever()` | Loads the chunks, the BM25 index and (if present) the embeddings |
| `Retriever.has_dense` | `True` when the embedding file exists |
| `Retriever.search(query, method="hybrid", k=5, rrf_k=60)` | Returns the top `k` results (below) |
| `pages(chunk)` | Formats a page range, for example `p.5–6` |

`Retriever.search` returns a list of dicts: `rank` (1-based), `score` (the ranking score of the method used),
`bm25` and `dense` (the individual scores, or `None` when not used) and `chunk` (the chunk dict described in
`data/README.md`). Hybrid ranking uses Reciprocal Rank Fusion: score = 1/(60 + rank in BM25) + 1/(60 + rank in dense).

### `src/rag.py`

| Function | Purpose |
|---|---|
| `build_prompt(question, hits, max_words=0)` | Builds the numbered-source prompt sent to the model |
| `make_hosted_chat(backend, api_key, base_url=None)` | Returns a function `chat(model, system, user)` that calls Gemini, Anthropic or an OpenAI-compatible API |
| `answer_question(question, retriever, method="hybrid", k=8, model=..., min_dense=0.0, chat=None, max_words=0)` | Full pipeline for one question (below) |
| `show_result(res)` | Prints an answer, the papers used and the other passages |
| `ollama_chat(model, system, user, timeout=600)` | Optional local-model backend |

`answer_question` returns a dict with: `question`, `method`, `model`, `hits` (the retrieved results),
`answer` (text with `[n]` citations, or "Not found in the current knowledge base."), `not_found` (bool),
`gate` (`"model"` or `"retrieval"` when refused), `cited` (source numbers cited), `warning` (set when the
answer has no citations), `t_retrieve` and `t_generate` (seconds).

Prompt rules given to the model: answer only from the numbered sources; 2 to 6 short bullets; copy numbers
exactly; end every bullet with its source number(s); reply `NOT_FOUND` if the sources are not enough; say so
when the evidence is limited.

### Example

```python
import os
from rag import answer_question, make_hosted_chat
from retrieval import Retriever

chat = make_hosted_chat("gemini", os.environ["LLM_API_KEY"])
res = answer_question("What HbA1c range defines prediabetes?", Retriever(), "hybrid", 8,
                      "gemini-3.1-flash-lite", chat=chat)
print(res["answer"], res["cited"])
```

### `evaluation/` scripts

| Function | Purpose |
|---|---|
| `eval_retrieval.is_relevant(chunk, papers, pats)` | A chunk is relevant if its paper label matches an expected paper and its text matches every required pattern |
| `eval_answers.check(q, res)` | Automatic checks for one answer: refused, has citations, cited an expected paper, key fact found, overall pass |
