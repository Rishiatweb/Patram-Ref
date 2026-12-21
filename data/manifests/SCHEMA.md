# Data manifests

PDFs and benchmark files are not committed (`data/pdfs/`, `data/benchmarks/` are ignored). The manifests here are committed, so anyone can rebuild exactly the same collection with `python scripts/download_benchmarks.py`, and `python scripts/check_custom_set.py` re-checks the custom set.

## Custom set

17 public Government of India documents (534 pages):

- Union Budget 2026-27: Budget at a Glance, Key Features, Key to Budget Documents, Budget Speech
- Economic Survey 2025-26: the infographics deck and chapters 1, 2, 4, 5, 7, 12 and 14
- MoSPI Periodic Labour Force Survey (PLFS): the July-September 2026 quarterly bulletin and its press note, the October 2026 monthly bulletin, and the March and June 2026 monthly press notes

There are 53 questions:

| Split | Documents | Questions | text | table | chart | multi-page | unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 4 | 11 | 6 | 2 | 1 | 0 | 2 |
| test | 13 | 42 | 17 | 11 | 5 | 3 | 6 |

The split is by document. The dev documents (Key to Budget Documents and Survey chapters 5, 12 and 14) were chosen because they repeat little of the test documents. Key Features repeats many Budget Speech facts, so it is in test with the speech. The Survey infographics summarise every chapter, including the dev ones, so some overlap remains; it does not affect any question.

The collection deliberately contains near-duplicates that make pooled retrieval harder:

- Five PLFS documents report the same indicators for different periods.
- Two PLFS state tables differ only in age group, and their age group appears only in the page image.
- In Budget at a Glance, the Hindi font does not extract, and some numbers are missing from the text layer.

### documents.csv

| Column | Meaning |
| --- | --- |
| `doc_id` | Stable ID, also the PDF file stem |
| `title`, `publisher` | Document title and issuing body |
| `source_url` | Official URL the PDF is downloaded from |
| `licence` | Terms. These are public Government of India documents; we do not redistribute them |
| `split` | `dev` or `test` |
| `local_path` | Path under `data/pdfs/` |
| `pages` | Page count |
| `sha256` | Hash of the file the questions were written against. Fetching fails if the file at `source_url` has changed |

### custom_questions.jsonl

One question per line, with the fields of `patram_ref.records.Question`:

| Field | Meaning |
| --- | --- |
| `qid` | `c…` for test and `d…` for dev. Hindi rows add `-hi` (issue #14) |
| `question` | Question text |
| `answers` | Accepted answers; `[]` when the question is unanswerable |
| `answerable` | `false` when the answer is absent from the whole collection |
| `evidence` | `[{"doc_id", "page_index"}]`, with **0-based PDF page indices** |
| `doc_ids` | Documents in scope for the non-pooled setting. For an unanswerable question, every document of its split |
| `category` | `text`, `table`, `chart`, `multi_page` or `unanswerable` |
| `lang` | `en` or `hi` |
| `pair_id` | Shared by the English and Hindi versions of one question |
| `split` | The split of its documents. Both versions of a pair share it |
| `meta.evidence_mode` | `any`: the listed pages are alternatives, because the same fact appears in several places, and finding one counts. `all`: every listed page is needed (multi-page questions). Benchmarks use `all` |
| `meta.note` | How the answer was checked, e.g. "Checked visually" for chart answers |

### How the questions were checked

- Every answer was read on its page.
- Chart answers, and answers whose page text extracts in a misleading order, were checked on the rendered page.
- `scripts/check_custom_set.py` confirms each answer string occurs in the text layer of an evidence page. For short numbers ("15", "8") this match is loose, so the visual checks are what back the chart answers.
- Unanswerable questions were checked against the full text of all 17 documents. For example, "Chandrayaan" and "FY28" appear nowhere. Sikkim appears only in unrelated Economic Survey tables, never in the PLFS data.
