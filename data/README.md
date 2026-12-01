# Data

This folder holds the corpus and everything derived from it. Run all commands from the project root.

## Folder contents

| Path | What it is | Created by | In Git? |
|---|---|---|---|
| `pdfs/` | The 14 source papers (PDF) | You (download once) | Yes (private repo) or see note below |
| `NutritionRAG_Corpus.xlsx` | Metadata for each paper: ID, short name, citation, type, design, conditions, diets, markers, key findings, extraction notes | Hand-built | Yes |
| `extracted/` | Cleaned text per paper (`.txt` and per-page `.json`) | `src/extract_pdfs.py` | No (regenerated) |
| `extraction_report.csv` | Pages kept, whether references were cut, images/tables per paper | `src/extract_pdfs.py` | No |
| `chunks.jsonl` | 605 text chunks with metadata, one JSON object per line | `src/chunk_docs.py` | Optional |
| `index/embeddings.npy` | Embedding of every chunk (605 x 384, float32) | `src/retrieval.py build` | Optional |

The PDFs are published papers. If the repository will be public, remove `data/pdfs/` from Git and keep only the
list below with DOIs.

**File names matter.** `src/chunk_docs.py` links each PDF to its row in `NutritionRAG_Corpus.xlsx` by file name
(either the "Suggested short file name" or the "Original file name" column, ignoring `.pdf` and capitals).

## The corpus: 14 papers

| ID | Label | Type | Topic | Chunks |
|---|---|---|---|---|
| P01 | Babio 2014 | RCT | Mediterranean diets and metabolic syndrome (PREDIMED, 4.8 years) | 19 |
| P02 | Gardner 2022 | RCT | Ketogenic vs Mediterranean diet in prediabetes and type 2 diabetes | 41 |
| P03 | Li 2022 | Review | Insulin resistance: mechanisms and therapy | 67 |
| P04 | Libby 2019 | Review | Atherosclerosis (disease primer) | 56 |
| P05 | Delgado Lista 2022 | RCT | CORDIOPREV: Mediterranean vs low-fat diet, secondary prevention | 38 |
| P06 | Liu 2022 | RCT | Time-restricted eating plus calorie restriction, 12 months | 25 |
| P07 | Lowe 2020 | RCT | Time-restricted eating (TREAT), 12 weeks | 31 |
| P08 | Lu 2024 | Review | Type 2 diabetes: pathogenesis, prevention and therapy | 88 |
| P09 | Myette Cote 2018 | RCT | Low-carbohydrate diet with postmeal walks in type 2 diabetes | 36 |
| P10 | Neeland 2024 | Review | Metabolic syndrome (disease primer) | 69 |
| P11 | Ryan 2013 | RCT | Mediterranean diet, hepatic steatosis and insulin sensitivity | 21 |
| P12 | Salas Salvado 2008 | RCT | Mediterranean diet with nuts and metabolic syndrome (PREDIMED, 1 year) | 35 |
| P13 | Schutte 2022 | RCT | High- vs low-nutrient-quality energy-restricted diets | 49 |
| P14 | Steinberg 2025 | Review | MASLD to MASH progression | 30 |

Full citations (APA 7) are in `NutritionRAG_Corpus.xlsx`, sheet **Corpus**. The sheet **Coverage Map** shows which
papers cover which conditions, dietary patterns and markers; **Summary** has counts and notes. Babio 2014 and
Salas Salvado 2008 analyse the same PREDIMED cohort at different follow-up times.

### `NutritionRAG_Corpus.xlsx` columns (sheet "Corpus")

`ID`, `Suggested short file name`, `Original file name`, `Full citation (APA 7)`, `Year`, `Paper type`,
`Study design / format`, `Population, size and duration`, `Conditions covered`, `Dietary patterns covered`,
`Markers covered (cutoffs where explicit)`, `Key findings / content`, `Best for question area`,
`Extraction notes and cautions`.

## `chunks.jsonl` fields

| Field | Meaning | Example |
|---|---|---|
| `chunk_id` | Paper ID plus chunk number | `P01_c001` |
| `paper_id` | ID from the corpus sheet | `P01` |
| `label` | Short label used in citations | `Babio 2014` |
| `paper_type` | `RCT` or `Review` | `RCT` |
| `citation` | Full APA citation | |
| `source_file` | PDF file name | |
| `page_start`, `page_end` | PDF pages the chunk spans | 1, 2 |
| `n_words` | Words in the chunk | 250 |
| `text` | The passage | |

Chunks are about 250 words with a 40-word overlap and break at sentence ends. Reference lists, running
headers/footers and page numbers are removed before chunking.

## Known limits of the extracted text

- Tables are flattened into run-on text and figures are images, so numbers that appear only in figures are not searchable.
- Some inequality symbols and Greek letters may be altered by PDF extraction.
- Supplementary tables and appendices are not in the PDFs.

## Evaluation data

Stored in `../evaluation/`: `eval_questions.csv` (36 questions: id, category, question, answerable,
expected_papers, must_match_patterns, reference_answer) and the scored results in `evaluation/results/`.
See `../docs/EVALUATION.md`.
