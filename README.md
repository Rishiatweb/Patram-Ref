<p align="center">
  <img src="docs/assets/logo.svg" alt="Patram-Ref logo: a page carrying the BharatGen mark" width="120">
</p>

<h1 align="center">Patram-Ref</h1>

<p align="center">
  <b>Ask a question across many PDFs. Get an answer with its source page, or a clear "not found".</b><br>
  Built on Patram 1.5. Ask in English or Hindi.
</p>

<p align="center">
  <a href="https://github.com/Rishiatweb/Patram-Ref/actions/workflows/ci.yml"><img src="https://github.com/Rishiatweb/Patram-Ref/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#reproduce-our-results">Reproduce our results</a> ·
  <a href="docs/experiment-plan.md">Experiment plan</a>
</p>

Patram-Ref answers questions over a collection of PDFs such as budgets, surveys and scanned reports. Patram 1.5 reads every page, a search step finds the passages that matter, and Patram answers from them and from the page images. Each answer names the pages it came from. If the documents don't contain the answer, the system is built to say so instead of guessing.

It is our entry for the BharatGen Hackathon 2026, Track 2, "Read, then retrieve".

![The demo page answering "What was the unemployment rate in rural areas in July-September 2026?" with 4.3% and its source, page 6 of the quarterly press note](docs/assets/demo.png)

## What we found

- **Answering is the weak step, not search.** On long documents (MMLongBench-Doc), all the evidence reached the model for 83% of answerable questions, but the answer score on those was only 0.24 out of 1.
- **Patram reads scans better than Docling when the model sees only text:** 0.64 against 0.51 on MP-DocVQA (exploratory). Once page images are added, the two do not differ significantly.
- **Translating Hindi questions to English first helps on our Government of India set:** 0.69, against 0.45 when searching in Hindi directly. The same questions in English score 0.75.
- **"Not found" is not solved.** The system wrongly answered 60% of the unanswerable MMLongBench-Doc questions, and none of the 6 in our own set.

The numbers behind each point are in [Results](#results).

## Quick start

You need Python 3.10 or newer and access to Patram 1.5: either [BharatGen's hosted API](#bharatgens-hosted-api-no-gpu) or [your own GPU server](#gpu-setup-serve-patram-15). To check our results without either, go to [Reproduce our results](#reproduce-our-results).

```bash
git clone https://github.com/Rishiatweb/Patram-Ref && cd Patram-Ref
pip install -e .[demo,retrieval]
cp .env.example .env        # then set PATRAM_API_URL and PATRAM_API_KEY
python app/demo.py          # opens on http://127.0.0.1:7860
```

Upload PDFs (up to 100 pages in total), press **Read documents**, and ask. Or use the command line, which searches every PDF in a folder:

```bash
patram-ref ask --pdfs path/to/pdfs --set model.endpoint=bharatgen-api "What was the total expenditure in 2024-25?"
patram-ref ask --pdfs path/to/pdfs --set model.endpoint=bharatgen-api --lang hi "2024-25 में कुल व्यय कितना था?"
```

## How it works

```text
PDFs → page images (doc_id, 0-based page_index, printed page_label)
     → Patram parse (markdown | html | json; whole_page | element_crop | tile_2x2), cached
     → chunks (fixed | page | element-aware)
     → index (BM25 + bge-m3, reciprocal rank fusion)
     → Patram answer from evidence text + up to 3 page images
     → answer with [doc, page] citations, or "not found"
```

1. **Read.** Patram turns each page image into Markdown, HTML or JSON. The final system uses Markdown.
2. **Search.** The text is cut into chunks and searched by keyword (BM25) and by meaning (bge-m3), and the two rankings are merged.
3. **Answer.** Patram gets the best passages and up to three page images, and replies with an answer and its pages, or "not found".

## Results

The final system was frozen on development data and then run once on each test set. The plan is in [docs/experiment-plan.md](docs/experiment-plan.md).

Scores are ANLS (0 to 1) on the test sets, with 95% bootstrap confidence intervals. All answers come from Patram 1.5. "False answers" is the share of unanswerable questions that got an answer.

| Test set | Questions | ANLS | Evidence recall@5 | Citation recall | False answers |
| --- | --- | --- | --- | --- | --- |
| MMLongBench-Doc subset | 514 | 0.265 (0.228–0.303) | 0.660 | 0.500 | 60% |
| MP-DocVQA subset | 250 | 0.714 (0.659–0.767) | 0.892 | 0.857 | – |
| Custom (Government of India) | 42 | 0.754 (0.628–0.866) | 0.917 | 0.786 | 0 of 6 |

### Patram against other readers

Experiment E6. Only the document reader changes; chunking, retrieval and answering stay the same.

| Evidence given to the model | Reader | MMLongBench-Doc | MP-DocVQA | Custom |
| --- | --- | --- | --- | --- |
| Text and up to 3 page images (final system) | Patram | 0.265 | 0.714 | 0.754 |
| | Docling | 0.272 | 0.713 | 0.729 |
| | Docling, table padding removed | 0.256 | 0.722 | 0.647 |
| | PyMuPDF | 0.298 | 0.015 | 0.629 |
| Text only | Patram | 0.328 | 0.637 | 0.640 |
| | Docling | 0.287 | 0.514 | 0.701 |
| | Docling, table padding removed | 0.283 | 0.523 | 0.555 |
| | PyMuPDF | 0.293 | 0.015 | 0.609 |

- With page images, Patram and Docling do not differ significantly on any set. PyMuPDF fails on MP-DocVQA because those pages are scans.
- With text only, Patram beats Docling by 0.04 on MMLongBench-Doc (p = 0.03) and 0.12 on MP-DocVQA (p < 0.001). The custom set shows no significant difference. These runs were added after seeing the first Patram and PyMuPDF test scores, so treat them as exploratory.

### What limits the score

On MMLongBench-Doc, all the evidence is in the prompt for 83% of answerable questions, but ANLS on those is only 0.24. Answering, not retrieval, is the weak step. Less context helps there: a 2k text budget instead of 8k adds 0.062 (p = 0.003), and 16k loses 0.038 (p = 0.02). The final system keeps 8k, because changing it after seeing test scores would tune it on the test set.

<details>
<summary>Failure types: why each wrong answer is wrong</summary>

`scripts/failure_analysis.py` labels every wrong answer (ANLS below 0.5) by rule; the labels are in `results/failures/`. On MMLongBench-Doc, 367 of 514 answers are wrong: 74 answer an unanswerable question, 176 are wrong although all the evidence was in the prompt, 49 say "not found" although it was, 49 lack some or all of the evidence, and 11 never reach an answer. The other 8 come from a benchmark error: one PDF is not the document its 10 questions are about. Without those 10 questions the score is 0.267, and no conclusion changes; see [benchmarks.md](data/manifests/benchmarks.md).

</details>

### Hindi questions

Experiment E5. The same questions in English, in Hindi searched directly, and in Hindi translated to English first with IndicTrans2:

| Test set | Pairs | English | Hindi, direct | Hindi, translated first |
| --- | --- | --- | --- | --- |
| Custom | 42 | 0.754 | 0.453 | 0.686 |
| MP-DocVQA | 40 | 0.744 | 0.727 | 0.694 |
| MMLongBench-Doc | 40 | 0.147 | 0.197 | 0.199 |

On the custom set, direct Hindi loses 0.301 against English (p < 0.001), and translating first wins most of it back. No other difference from English is significant. These runs search only the documents with paired questions, so the English scores differ from the first table. Query latency is not reported for the translated runs: the translations were timed on a busy laptop CPU.

### Judged scores on the custom set

ANLS marks "Exempt" wrong when the reference is "exempt from income tax", and gives partial credit to wrong numbers. The [judge](#judging-free-form-answers-custom-set) scores each answer as right or wrong, and each cited page as supporting the answer or not:

| Custom set, 42 questions | ANLS | Judged correct | Cited pages that support the answer |
| --- | --- | --- | --- |
| Patram (final system) | 0.754 | 0.714 (0.571–0.833) | 0.659 |
| Docling | 0.729 | 0.714 (0.571–0.857) | 0.607 |
| Docling, table padding removed | 0.647 | 0.643 (0.500–0.786) | 0.561 |
| PyMuPDF | 0.629 | 0.690 (0.548–0.833) | 0.633 |
| Hindi, direct | 0.453 | 0.476 (0.333–0.643) | 0.464 |
| Hindi, translated first | 0.686 | 0.643 (0.500–0.786) | 0.640 |

The judge agrees with ANLS on the readers (no significant difference from Patram) and on direct Hindi (0.238 below English, p = 0.003). Translating first gains 0.167 over direct Hindi, but on this score that is not significant (p = 0.08). Less context helps here too: a 4k text budget is judged correct on 0.810 against 0.714 for the final system's 8k (p = 0.03). Fixed rules decide most answers: the judge model decided 5 of the final system's 42, but every citation verdict is the model's. On 50 checked labels, the judge matched all 30 answer labels and 17 of 20 citation labels (Cohen's kappa 0.57), so read citation support as approximate; see [how the labels were made](#judging-free-form-answers-custom-set).

p-values are paired and not corrected for the number of comparisons. Per-question predictions and scores are in `results/`.

## Reproduce our results

No GPU, API key or model download is needed. The [release](https://github.com/Rishiatweb/Patram-Ref/releases/tag/caches-2026-12-28) holds the cached Patram and Docling output, the judge's verdicts (9.5 MB) and the search vectors (152 MB).

```bash
pip install -e .[retrieval,benchmarks,dev]
python scripts/download_benchmarks.py                     # ~800 MB, hash-checked
gh release download caches-2026-12-28 --repo Rishiatweb/Patram-Ref --dir dist   # or download the 4 files into dist/
python scripts/cache_archive.py unpack dist/patram-cache-02bef1fe.tar.gz
python scripts/cache_archive.py unpack dist/patram-embeddings.tar.gz

python scripts/reproduce.py final_      # rebuild the final system's results and compare with results/
python scripts/reproduce.py             # the same for every committed result set

# One experiment's full table, with confidence intervals and paired differences (rewrites results/final_custom)
python scripts/run_eval.py --config configs/final.yaml --set name=final_custom --set data.benchmark=custom \
  --set model.endpoint=bharatgen-api --offline
```

<details>
<summary>How each part is fixed: model, packages, data, caches, judge</summary>

| What | How it is fixed |
| --- | --- |
| Model | Commit and weight SHA-256 hashes in `data/manifests/model.json`; `model.revision` in `configs/base.yaml`. Runs that call the model refuse an unpinned revision. Every cache key includes the revision. |
| Model server | The model's own vLLM patch and launcher. Image digest and patch hashes in `results/env/server.json`. Greedy decoding, checked by the smoke test. |
| Python packages | `requirements/gpu-linux-py312.txt`, a full lockfile built by `requirements/compile.sh` with the model card's torch and transformers versions (`requirements/constraints.txt`). CI fails if it is out of date. |
| Data | Manifests with dataset revisions, seeds, splits, question IDs and file hashes in `data/manifests/`. Downloads are hash-checked. |
| Configuration | One YAML file per experiment; each variant changes only the keys it names. The full resolved config and its hash are saved with every run. |
| Each run | `results/<experiment>/<variant>/run.json`: git commit and uncommitted changes, packages, GPU and driver, vLLM version, model revision and manifest hashes. `configs/final.yaml` refuses to run from uncommitted code. |
| Re-running | Parse and answer caches; `--offline` rebuilds every table from caches without a GPU, and `--rescore` re-scores saved predictions. `scripts/cache_archive.py pack` writes the caches for the pinned revision to one deterministic archive with its SHA-256; `unpack` checks the hash before extracting. `pack --embeddings` writes the search vectors to a second archive. With both unpacked, `--offline` loads no model, so it runs on a laptop CPU. |
| Parsing | Concurrent requests with retries on transient errors; failed pages are never cached and are retried on the next run. Outputs that hit the token limit are flagged as truncated. Greedy outputs can differ slightly between vLLM batch compositions, so experiments read the cache rather than re-parsing. |
| Cleaning before chunking | `normalize.clean_raw`, the same for every reader: code fences are removed, HTML loses its CSS, and image descriptions become text. A page cut off at the token limit also loses a repeated tail (at least 10 exact repeats of up to 400 characters), and still counts as truncated. Cached raw output is never changed. |
| Docling (E6) | Version pinned in `configs/base.yaml` (`parse.docling`) and `requirements/constraints.txt`; a different installed version refuses to parse. Version and options (OCR on, RapidOCR, TableFormer accurate) are the cache key, and the Docling cache is in the archive. |
| Query translation | IndicTrans2 pinned in `configs/base.yaml` (`translate`), beam search as on its model card. Translations are committed in `data/translations/`, keyed by model, revision, decoding and text, so E5 reproduces without the model. Each keeps its measured latency, which counts in query cost. |
| Judge | Model and revision pinned in `configs/base.yaml` (`judge`); the number rule and rubric are in code (`PROMPT_VERSION`). Verdicts cached by model, prompt and inputs, and included in the cache archive. |
| Secrets | `HF_TOKEN`, `PATRAM_API_KEY` and the API URL from the environment or `.env` only; `.env` is ignored by git, and `run.json` records the URL by variable name. |
| Model endpoint | `model.endpoint` (`local` or `bharatgen-api`) is recorded in `run.json`. API outputs are cached under `<revision>+bharatgen-api`, apart from our own server's, because the API's weights cannot be checked against the pinned revision. |

</details>

## Setup

```bash
pip install -e .[retrieval,benchmarks,dev]   # add [baselines], [translate], [demo] as needed
pytest                                       # runs without a GPU
python scripts/download_benchmarks.py        # fixed MMLongBench-Doc and MP-DocVQA subsets (~800 MB, hash-checked)
```

The benchmark subsets, their sources and licences are described in [data/manifests/benchmarks.md](data/manifests/benchmarks.md). The custom set has 53 questions over 17 public Government of India documents (Budget 2026-27, Economic Survey 2025-26, PLFS bulletins); the PDFs (40 MB) are committed in `data/pdfs/custom/`, with publisher and source URL in `data/manifests/documents.csv`. Every custom question and 100 benchmark questions also have a Hindi version, machine-drafted; a team member who reads Hindi checked all 153 and changed none; see [data/manifests/SCHEMA.md](data/manifests/SCHEMA.md).

### BharatGen's hosted API (no GPU)

BharatGen gives hackathon teams an OpenAI-compatible API for Patram 1.5. Put its base URL and your key in `.env` (ignored by git; see `.env.example`), then choose the endpoint on any command:

```bash
# .env
PATRAM_API_URL=https://<your-endpoint>/v1
PATRAM_API_KEY=...

python scripts/smoke_patram.py --endpoint bharatgen-api            # same five checks as for a local server
python scripts/bulk_parse.py --endpoint bharatgen-api --job e1      # parse through the API
python scripts/run_eval.py --config configs/experiments/e1_format.yaml --set model.endpoint=bharatgen-api
```

The URL and key are read from the environment or `.env` and never written to a config, cache key, log or `run.json` (which records the URL as `$PATRAM_API_URL`). The API serves `patram1.5-7B`, but we cannot check its weights against the pinned revision, so its outputs are cached separately under `<revision>+bharatgen-api`; the cache archive includes both. On 24 Dec the API passed the smoke test (all three formats, identical output on repeat, 2,824 image tokens per page at 144 DPI, the table answer 4.63) and parsed about 1,850 to 3,600 pages an hour at concurrency 8. It reports a limit of 100 requests per team member; rate-limit errors (429) are retried with backoff.

### GPU setup: serve Patram 1.5

<details>
<summary>Linux GPU with 24 GB or more</summary>

Patram 1.5 in BF16 needs a Linux GPU with 24 GB or more (L4, A10, RTX 3090/4090, A100), Docker with the NVIDIA container toolkit, and a Hugging Face token with the model's access terms accepted.

```bash
git clone https://github.com/Rishiatweb/Patram-Ref && cd Patram-Ref
uv venv --python 3.12 && source .venv/bin/activate
uv pip sync requirements/gpu-linux-py312.txt && uv pip install -e . --no-deps
export HF_TOKEN=...                                 # never commit it; see .env.example
python scripts/download_benchmarks.py
bash scripts/gpu/setup_server.sh 0 8000             # GPU id, port
```

`setup_server.sh` is safe to re-run. It:

1. checks the GPU memory, the Docker NVIDIA runtime and the token
2. downloads the commit pinned in [data/manifests/model.json](data/manifests/model.json) and verifies every weight file against its SHA-256
3. starts the model's own `vllm_patch/launch_vllm.sh` (Docker, served as `patram`)
4. records the container image digest and patch hashes in `results/env/server.json`
5. runs `scripts/smoke_patram.py`, which checks all three parse formats, that greedy decoding is deterministic, the image tokens per page and one answer, and writes `results/env/smoke.json`

Set `answer.image_token_estimate` in `configs/base.yaml` to the measured image tokens per page.

</details>

<details>
<summary>Kaggle, 2x T4 (free)</summary>

Kaggle notebooks give two 16 GB T4s, no Docker and sessions of up to 12 hours. `scripts/gpu/kaggle_serve.py` runs the model's own `launch_vllm.sh` with a stand-in `docker` that only records the `docker run` command, then reproduces it without a container: the same vLLM version (from the image tag), the same patch files copied to where they were mounted, the same server flags. Three things change, and each is recorded under `deviations` in `results/env/server.json`:

- `--tensor-parallel-size 2`: the BF16 weights do not fit one 16 GB card
- `--dtype float16`: T4 has no BF16. The smoke test's determinism and answer checks run on FP16 output; compare a few pages with a BF16 server when one is available
- `--max-model-len 16384`: room for the KV cache; a page needs about 2.5k image tokens plus at most 8k output tokens

Notebook settings: Accelerator **GPU T4 x2**, Internet **on**, and a secret named `HF_TOKEN` (Add-ons > Secrets) from an account that has accepted the model's terms. Then:

```bash
!git clone https://github.com/Rishiatweb/Patram-Ref && cd Patram-Ref && pip install -q -e ".[benchmarks]"
%cd Patram-Ref
!python scripts/gpu/kaggle_serve.py                  # download, verify, serve, smoke test (~15-25 min)
!python scripts/download_benchmarks.py
!python scripts/bulk_parse.py --job e1 --max-docs 2  # canary
!python scripts/bulk_parse.py --job e1
!python scripts/cache_archive.py pack                # dist/patram-cache-*.tar.gz: save it from the Output tab
```

When a session ends, the server and anything outside `/kaggle/working` are gone. In a new session, unpack the archive (`python scripts/cache_archive.py unpack <archive>`) and re-run the same cells: every step skips what is already done, and `bulk_parse.py` parses only the pages not in the cache.

</details>

<details>
<summary>Docling on Kaggle CPU notebooks</summary>

Docling runs on CPU, at about 200 pages an hour on a laptop. Both jobs, 4,314 pages, run on Kaggle CPU notebooks, which run alongside the GPU notebook without using its GPU hours. A 16 GB laptop running other work swaps on the large scanned MP-DocVQA files, so E1 runs there too. `--set` splits the jobs across notebooks:

| Notebook | `--job` | `--set` | Pages |
| --- | --- | --- | --- |
| A | `e1`, then `markdown` | E1's three sets, then `custom/test` and `mmlongbench/dev` | 406, then 421 + 692 |
| B | `markdown` | `mmlongbench/test` | 2,795 (two runs) |

Notebook settings: Accelerator **None**, Internet **on**. No Hugging Face token is needed. Run it with **Save Version > Save & Run All**: the run continues in the background, and `/kaggle/working` is kept as the notebook's output. `--max-hours 10` starts no new document after 10 hours and writes the report, leaving time for the archive before Kaggle's 12-hour limit (`timeout` is a backstop):

```bash
!git clone https://github.com/Rishiatweb/Patram-Ref
%cd Patram-Ref
!pip install -q -e ".[benchmarks]" "docling==2.159.1"
!python scripts/download_benchmarks.py --only custom --only mmlongbench
# Resuming? Add the previous run's output as an input, then unpack its archive:
# !python scripts/cache_archive.py unpack /kaggle/input/<previous-output>/Patram-Ref/dist/patram-cache-<rev>.tar.gz
!timeout 11.5h python scripts/bulk_parse.py --reader docling --job markdown --set mmlongbench/test --max-hours 10
!python scripts/cache_archive.py pack
```

For notebook A, download all three benchmarks (drop the `--only` flags) and replace the parse line with the one below. E1 comes first because the E1 results are needed first; both jobs share one 10-hour budget:

```bash
!timeout 11.5h python scripts/bulk_parse.py --reader docling --job e1 --job markdown \
    --set mp_docvqa/dev --set custom/dev --set mp_docvqa/test --set custom/test --set mmlongbench/dev --max-hours 10
```

Each run writes one report per job, named by that job's sets (`results/parse/<job>/docling/report-<sets>.json`), with `docs_left` above 0 if the budget ran out: run the notebook again from that output.

To bring the results back, download each notebook's `dist/` archive and report, run `python scripts/cache_archive.py unpack <archive>` for each archive, and commit the reports. Then `python scripts/bulk_parse.py --reader docling --dry-run` should show nothing left to do.

</details>

## Running experiments

| Config | Question |
| --- | --- |
| `e1_format` | Markdown vs HTML vs JSON |
| `e2_chunking` | fixed vs page vs element-aware chunks |
| `e2x_format_x_chunking` | does the best format change with the chunking? |
| `e3_crop` | whole page vs element-region parsing (table and chart questions) |
| `e4_abstention` | abstention prompt vs forced answer |
| `e5_hindi` | English vs Hindi searched directly vs Hindi translated first |
| `e6_readers` | Patram vs Docling vs PyMuPDF, with identical downstream steps |
| `e7_components` | page images, retriever, context budget |

```bash
# Bulk-parse the evaluation corpus (configs/parse_plan.yaml), resumable
python scripts/bulk_parse.py --dry-run          # pages, cached, to do, time estimate
python scripts/bulk_parse.py --job e1 --max-docs 2   # canary first
python scripts/bulk_parse.py --job e1           # E1: Markdown, HTML and JSON on its sets
python scripts/bulk_parse.py --job markdown     # everything else in Markdown
python scripts/bulk_parse.py --reader docling   # Docling (E6) on the same sets, CPU is fine

# Parse any folder of PDFs (fills the same cache)
python scripts/parse_corpus.py --pdfs path/to/pdfs --set parse.format=html

# Translate every Hindi question with IndicTrans2 (E5), into the committed cache
python scripts/translate_queries.py            # needs HF_TOKEN with the model's terms accepted
python scripts/translate_queries.py --check    # offline: every Hindi question translated?

# Run an experiment: one table, every variant, bootstrap 95% CIs, paired differences
python scripts/run_eval.py --config configs/experiments/e1_format.yaml
python scripts/run_eval.py --config configs/final.yaml --limit 20                 # quick check
python scripts/run_eval.py --config configs/final.yaml --set retrieve.method=bm25  # one-off override
```

Without your own Patram server, add `--set model.endpoint=bharatgen-api` to `patram-ref`, `parse_corpus.py` and `run_eval.py`, and `--endpoint bharatgen-api` to `bulk_parse.py`. The demo picks the API by itself when `PATRAM_API_KEY` is set.

## Judging free-form answers (custom set)

Benchmarks keep their own metrics (ANLS for MP-DocVQA, the published protocol for MMLongBench-Doc). Custom-set answers are judged by `src/patram_ref/eval/judge.py`, in three steps:

1. **Exact:** the normalized answer equals a gold alternative, numbers included: correct.
2. **Number rule:** if no gold alternative's numbers all appear in the answer, it is incorrect, with no model call. Numbers are read with scale words (lakh, crore, lakh crore, million, billion), Indian digit grouping, Devanagari digits and number words. An answer may round the gold number only if it keeps three significant figures: "53.47 lakh crore" passes for "₹53,47,315 crore"; "8%" fails for "8.05%".
3. **Judge model:** Qwen2.5-7B-Instruct in Qwen's own 4-bit build (`Qwen2.5-7B-Instruct-GGUF`, `q4_k_m`; Apache-2.0, a different model family from Patram's decoder), pinned in `configs/base.yaml`, greedy decoding, a fixed rubric (units and scale, direction words, every part of a multi-part question, no hedging).

The same model checks whether each cited page supports the answer (`citation_support`), reading the page as Patram parsed it in Markdown, or its PDF text layer if no parse is cached, so every reader is checked against the same text. Hindi questions are judged with their English pair's text. Every verdict is cached, so `--offline` reproduces judged scores.

The 4-bit build runs on a 6 GB GPU with [llama.cpp](https://github.com/ggml-org/llama.cpp) (build 10679 used here). We first planned the full FP16 weights on Kaggle; the committed verdicts come from the 4-bit build, and the two may differ on some answers. Predictions are already saved, so only the judge has to run:

```bash
hf download Qwen/Qwen2.5-7B-Instruct-GGUF --revision bb5d59e06d9551d752d08b292a50eb208b07ab1f \
  --include "*q4_k_m*" --local-dir models/judge
llama-server -m models/judge/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  --alias judge --port 8001 --ctx-size 8192 --parallel 1
python scripts/run_eval.py --config configs/final.yaml --set name=final_custom --set data.benchmark=custom \
  --set model.endpoint=bharatgen-api --rescore       # adds judge_correct, citation_support
```

**Checking the judge.** 50 items (30 answers and 20 cited pages, a seeded draw from four of the English runs) were labelled. An AI model (Claude Opus 5.6) drafted every label with a note on borderline cases, and one team member checked them all and changed none. The checker saw the drafts, and the drafting model had already seen a few of the judge's verdicts, so this is weaker evidence than independent human labels.

| Items | Judge matches the label | Cohen's kappa |
| --- | --- | --- |
| Answers | 30 of 30 (fixed rules decided 22, the judge model 8) | 1.00 |
| Cited pages | 17 of 20 (all decided by the judge model) | 0.57 |

In the three mismatches, the judge accepted two pages whose figures contradict the answer or belong to another column, and rejected one page whose chart supports it. Labels are in `data/manifests/judge_labels.csv`, results in `results/judge/agreement.json`.

To repeat this: `python scripts/judge_agreement.py sample --run results/<experiment>/<variant> --n 50` writes `data/manifests/judge_labels.csv` without the judge's verdicts; a person fills the `label` column; `python scripts/judge_agreement.py report` gives agreement, Cohen's kappa and every disagreement in `results/judge/agreement.json`.

## Repository layout

<details>
<summary>Folders and files</summary>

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
| `results/<experiment>/<variant>/` | `predictions.jsonl`, `scores.jsonl`, `summary.json`, `config.json`, `parse_stats.json`, `run.json` (provenance) |
| `results/env/` | GPU server record and smoke-test report |
| `results/parse/<job>/<format>/report.json` | bulk-parse report: failures, truncated outputs, invalid JSON, latency, throughput, provenance |
| `requirements/` | lockfile for the GPU machine and how to rebuild it |
| `scripts/` | `run_eval.py`, `reproduce.py`, `parse_corpus.py`, `download_benchmarks.py`, `smoke_patram.py`, `model_manifest.py`, `gpu/setup_server.sh`, `gpu/kaggle_serve.py`, custom-set and Hindi tools |
| `app/demo.py` | Gradio demo |
| `docs/` | experiment plan |

</details>

## Known gaps

- Text budgets count four characters as one token, not Patram's own tokens. Image pages are budgeted at 2,500 tokens; we later measured 2,824. Both were kept, so all results stay comparable.
- Not run, for lack of time: the reranker, 2×2 page tiles and Docling's own chunker.
- The labels used to check the judge were drafted by an AI model and checked by one person, not labelled independently.

## Affiliation

This is an independent BharatGen Hackathon 2026 entry (Track 2) built on the Patram 1.5 open weights. It is not an official BharatGen project. The logo combines a page icon with BharatGen's mark to show what the project is built on; the mark belongs to BharatGen.

## Licence

Apache-2.0 for this code. Patram 1.5 is Apache-2.0. Benchmarks and documents keep their own licences; see `data/manifests/`.
