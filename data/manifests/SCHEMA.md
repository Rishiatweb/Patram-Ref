# Data manifests

Benchmark PDFs and files are not committed (`data/pdfs/`, `data/benchmarks/` are ignored); the only PDFs in the repository are the custom set's, in `data/pdfs/custom/`. The manifests here are committed, so anyone can rebuild exactly the same collection with `python scripts/download_benchmarks.py`, and `python scripts/check_custom_set.py` re-checks the custom set.

## Custom set

17 public Government of India documents (534 pages):

- Union Budget 2026-27: Budget at a Glance, Key Features, Key to Budget Documents, Budget Speech
- Economic Survey 2025-26: the infographics deck and chapters 1, 2, 4, 5, 7, 12 and 14
- MoSPI Periodic Labour Force Survey (PLFS): the July-September 2026 quarterly bulletin and its press note, the October 2026 monthly bulletin, and the March and June 2026 monthly press notes

There are 53 English questions, each with a Hindi version (see [Hindi questions](#hindi-questions)):

| Split | Documents | Questions | text | table | chart | multi-page | unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 4 | 11 | 6 | 2 | 1 | 0 | 2 |
| test | 13 | 42 | 17 | 11 | 5 | 3 | 6 |

The split is by document. The dev documents (Key to Budget Documents and Survey chapters 5, 12 and 14) were chosen because they repeat little of the test documents. Key Features repeats many Budget Speech facts, so it is in test with the speech. The Survey infographics summarise every chapter, including the dev ones, so some overlap remains; it does not affect any question.

The collection deliberately contains near-duplicates that make pooled retrieval harder:

- Five PLFS documents report the same indicators for different periods.
- Two PLFS state tables differ only in age group, and their age group appears only in the page image.
- In Budget at a Glance, the Hindi font does not extract, and some numbers are missing from the text layer.

### Overlap with the model's own examples

The Patram 1.5 model repository ships example images that include pages of *Budget at a Glance 2026-27*: `budget-glance.png` and the two rupee pie charts (`budget-pie-2025-26.png`, `budget-pie-2026-27.png`). The example images are gated, so we could not see which pages they show. Every question with evidence in Budget at a Glance (c001-c008 and c013, English and Hindi) is therefore marked `meta.model_example_overlap: "possible"`. The write-up reports custom-set results with and without these questions.

### documents.csv

| Column | Meaning |
| --- | --- |
| `doc_id` | Stable ID, also the PDF file stem |
| `title`, `publisher` | Document title and issuing body |
| `source_url` | Official URL the PDF is downloaded from |
| `licence` | Terms. These are public Government of India documents, committed unmodified in `data/pdfs/custom/` with their publisher and source URL, because official URLs move and files get replaced. Reuse terms of each site are below |
| `split` | `dev` or `test` |
| `local_path` | Path under `data/pdfs/` |
| `pages` | Page count |
| `sha256` | Hash of the file the questions were written against. The committed copy matches it; fetching from `source_url` fails if the file there has changed |

Reuse terms of the custom set's sources (read from search snapshots on 24 Dec 2026, because the sites block automated access; confirm on the page itself):

| Site | Files | Terms | Policy |
| --- | --- | --- | --- |
| indiabudget.gov.in | 12 | No reproduction, in part or in full, without permission from the Ministry of Finance | [website policies](https://www.indiabudget.gov.in/website-policies.php) |
| mospi.gov.in | 3 | Free reproduction after permission, requested by email | [copyright policy](https://mospi.gov.in/node/118) |
| pib.gov.in | 2 | Free reproduction without prior approval, if accurate and with the source acknowledged | [copyright policy](https://pib.gov.in/Content/102_2_Copyright-Policy.aspx) |

### custom_questions.jsonl

One question per line, with the fields of `patram_ref.records.Question`:

| Field | Meaning |
| --- | --- |
| `qid` | `c…` for test and `d…` for dev. Hindi rows add `-hi` |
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
| `meta.model_example_overlap` | `possible` when the evidence is in a document the model's own examples show (see above) |
| `meta.translation` | Hindi rows only: how the question was translated and whether a Hindi reader has reviewed it |

### How the questions were checked

- Every answer was read on its page.
- Chart answers, and answers whose page text extracts in a misleading order, were checked on the rendered page.
- `scripts/check_custom_set.py` confirms each answer string occurs in the text layer of an evidence page. For short numbers ("15", "8") this match is loose, so the visual checks are what back the chart answers.
- Unanswerable questions were checked against the full text of all 17 documents. For example, "Chandrayaan" and "FY28" appear nowhere. Sikkim appears only in unrelated Economic Survey tables, never in the PLFS data.

## Hindi questions

Every custom question and 100 benchmark questions have a Hindi version. A Hindi question keeps its English pair's answers, evidence, category and split; only the question text and `lang` change. Answers stay in English (`answer.answer_lang: en`), because the documents are in English and the gold answers are English strings.

- **Custom set:** the Hindi row follows its English row in `custom_questions.jsonl`, with qid `<qid>-hi` and the same `pair_id`.
- **Benchmarks:** `hindi_benchmark_questions.jsonl` lists the translated questions by their English qid, with the English text they were translated from (`question_en`). The loader adds the Hindi copy (`<qid>-hi`) and gives both the pair_id `p-<qid>`. It refuses to load if the benchmark's English text no longer matches `question_en`.
- **Benchmark selection** (`scripts/select_hindi_benchmark.py`, seed 13): from each benchmark, 10 dev and 40 test questions. Within a split, categories take turns and documents are spread out, so small MMLongBench-Doc categories (chart, unanswerable) are represented. MP-DocVQA has no categories.
- **E5** sets `data.paired_only: true`, so the English and Hindi variants score exactly the same pairs.

### How they were translated

The Hindi questions are machine drafts written by an LLM (Claude Opus 5.5, recorded in `meta.translation`), not by a native speaker. The drafts follow these conventions:

- Standard Hindi in Devanagari, worded as a Hindi-speaking user would type the question.
- Kept in Latin script, as Indian users commonly write them: document titles as printed on the document (Budget at a Glance, Economic Survey, PLFS Quarterly Bulletin), acronyms (GST, GDP, CWS, FY26), names of people, companies and products, labels quoted from the document, and answer-format instructions such as `YYYY-MM` or `["A","B"]`.
- Established Government of India Hindi terms for budget and labour statistics: बजट अनुमान, संशोधित अनुमान, राजकोषीय घाटा, श्रम बल भागीदारी दर, बेरोज़गारी दर.
- Meaning unchanged, with no added hints. Typos in benchmark questions are not reproduced.

Because acronyms and titles stay in Latin script, the Hindi questions are code-mixed. That is realistic, but it gives lexical retrieval (BM25) some English tokens to match. A fully Devanagari variant is not tested.

All 153 pairs were checked on 28 Dec 2026, after the test runs, by one team member who reads Hindi, starting from an AI model's first pass; no wording was changed. Four rows carry a wording note in `review_comment`.

`meta.translation.human_review` is `pending` until a Hindi reader checks the pair. `scripts/hindi_review_sheet.py export` writes all pairs to a CSV for review, and `apply` writes the verdicts back, keeping the machine draft of any corrected question. The write-up reports how many pairs were human-reviewed.
