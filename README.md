# Patram-Ref

**Read, then retrieve: answers from across many documents, each with its source page, or a clear "not found". Built on Patram 1.5.**

BharatGen Hackathon 2026, Track 2. Patram 1.5 reads PDF pages into Markdown, HTML or JSON. We chunk and index that output, then Patram answers questions from the retrieved evidence and page images. Each answer cites its source pages, or the system says "not found".

**Status: scaffold.** The pipeline runs end to end in tests with a fake Patram server. It has not been run against the real model yet, and there are no results. The plan is in [docs/experiment-plan.md](docs/experiment-plan.md).

## Pipeline

```text
PDFs → page images (doc_id, 0-based page_index, printed page_label)
     → Patram parse (markdown | html | json; whole_page | element_crop | tile_2x2), cached
     → chunks (fixed | page | element-aware)
     → index (BM25 + bge-m3, reciprocal rank fusion, optional reranker)
     → Patram answer from evidence text + up to 3 page images
     → answer with [doc, page] citations, or "not found"
```

## Layout

| Path | Contents |
| --- | --- |
| `src/patram_ref/` | `ingest`, `patram` (client and prompts), `readers` (Patram / PyMuPDF / Docling), `normalize`, `chunk`, `retrieve`, `answer`, `pipeline`, `runner`, `cli` |
| `src/patram_ref/eval/` | metrics (ANLS, EM, evidence recall@k, abstention, bootstrap), scoring, report, LLM judge |
| `src/patram_ref/benchmarks/` | loaders: `custom`, `mp_docvqa`, `mmlongbench` |
| `configs/base.yaml` | defaults |
| `configs/final.yaml` | the frozen system |
| `configs/experiments/` | E1–E7. Each file lists `variants`, and each variant changes only the keys it names. |
| `data/manifests/` | document lists, sources, licences, splits and questions (committed). See [SCHEMA.md](data/manifests/SCHEMA.md). |
| `data/pdfs/`, `data/benchmarks/`, `data/cache/` | documents, benchmark files and cached model output (not committed) |
| `results/<experiment>/<variant>/` | `predictions.jsonl`, `scores.jsonl`, `summary.json`, `config.json`, `parse_stats.json` |
| `scripts/` | `run_eval.py`, `parse_corpus.py`, `download_benchmarks.py` |
| `app/demo.py` | Gradio demo |
| `docs/` | experiment plan |

## Setup

```bash
pip install -e .[retrieval,benchmarks,dev]   # add [baselines], [translate], [demo] as needed
pytest                                       # runs without a GPU
python scripts/download_benchmarks.py        # custom set PDFs + fixed MMLongBench-Doc and MP-DocVQA subsets
```

The benchmark subsets, their sources and licences are described in [data/manifests/benchmarks.md](data/manifests/benchmarks.md). The custom set has 53 questions over 17 public Government of India documents (Budget 2026-27, Economic Survey 2025-26, PLFS bulletins). Every custom question and 100 benchmark questions also have a Hindi version, machine-drafted and awaiting review by a Hindi reader; see [data/manifests/SCHEMA.md](data/manifests/SCHEMA.md).

### Serve Patram 1.5

You need a GPU with 24 GB or more for BF16. The model is gated: accept its terms on Hugging Face and set `HF_TOKEN`.

```bash
huggingface-cli download bharatgenai/Patram1.5-7B --local-dir Patram1.5-7B
bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh <gpu_id> 8000 ./Patram1.5-7B
```

Then pin the model commit in `configs/base.yaml` (`model.revision`). Every cache key includes it.

## Usage

```bash
# Ask a question over your own PDFs (searches all of them)
patram-ref ask --pdfs path/to/pdfs "What was the total expenditure in 2024-25?"
patram-ref ask --pdfs path/to/pdfs --lang hi "2024-25 में कुल व्यय कितना था?"

# Parse a collection once per format (fills the cache)
python scripts/parse_corpus.py --pdfs data/pdfs/custom --set parse.format=html

# Run an experiment: one table, every variant, bootstrap 95% CIs, paired differences
python scripts/run_eval.py --config configs/experiments/e1_format.yaml
python scripts/run_eval.py --config configs/final.yaml --limit 20                 # quick check
python scripts/run_eval.py --config configs/final.yaml --set retrieve.method=bm25  # one-off override

# Reproduce without a GPU
python scripts/run_eval.py --config configs/final.yaml --offline   # parse and answer caches only
python scripts/run_eval.py --config configs/final.yaml --rescore   # re-score saved predictions
```

## Experiments

| Config | Question |
| --- | --- |
| `e1_format` | Markdown vs HTML vs JSON |
| `e2_chunking` | fixed vs page vs element-aware chunks |
| `e2x_format_x_chunking` | does the best format change with the chunking? |
| `e3_crop` | whole page vs element-region parsing vs 2×2 tiles (table and chart questions) |
| `e4_abstention` | abstention prompt vs forced answer |
| `e5_hindi` | English vs Hindi searched directly vs Hindi translated first |
| `e6_readers` | Patram vs Docling vs PyMuPDF, with identical downstream steps |
| `e7_components` | page images, retriever, reranker, context budget, contents of element chunks |

## Not implemented yet

Each stub is marked `TODO` in the code:

- Docling reader
- IndicTrans2 query translation
- LLM judge
- Gradio demo
- Real tokenizer and measured image-token cost (`tokens.py`, `answer.image_token_estimate`)
- Prompt wording to check on real pages: element prompt, answer prompt, and the shape of Patram's JSON output

## Affiliation

This is an independent BharatGen Hackathon 2026 entry (Track 2) built on the Patram 1.5 open weights. It is not an official BharatGen project.

## Licence

Apache-2.0 for this code. Patram 1.5 is Apache-2.0. Benchmarks and documents keep their own licences; see `data/manifests/`.
