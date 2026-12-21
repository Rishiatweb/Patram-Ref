# Data manifests

PDFs and benchmark files are not committed (`data/pdfs/`, `data/benchmarks/` are ignored).
These manifests are committed so anyone can rebuild the exact same collection.

## documents.csv

| column | meaning |
| --- | --- |
| `doc_id` | stable ID, also the PDF file stem |
| `title` | document title |
| `source_url` | public URL the PDF was downloaded from |
| `licence` | licence or terms of use, as stated by the publisher |
| `split` | `dev` or `test` (split by document) |
| `local_path` | path under `data/pdfs/` |

Public documents only. No Aadhaar, PAN, bank or medical records.

## custom_questions.jsonl

One question per line, fields as in `patram_ref.records.Question`:

| field | meaning |
| --- | --- |
| `qid` | unique ID; Hindi rows use the English ID plus `-hi` |
| `question` | question text |
| `answers` | list of accepted answers; `[]` when unanswerable |
| `answerable` | `false` when the answer is absent from the whole collection |
| `evidence` | `[{"doc_id", "page_index", "page_label"}]`; `page_index` is the **0-based PDF index**, `page_label` the printed page label (display only) |
| `doc_ids` | documents in scope for the non-pooled setting |
| `category` | `text`, `table`, `chart`, `multi_page` |
| `lang` | `en` or `hi` |
| `pair_id` | the same value for the English and Hindi versions of one question |
| `split` | must match the split of its documents; both versions of a pair share it |
| `meta` | free-form, e.g. `{"translation": "human" or "machine+spot-check", "author": ...}` |

The `.example` files show the format with made-up placeholder values; they are not data.
