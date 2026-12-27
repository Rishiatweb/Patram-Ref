# Experiment and implementation plan

Status: plan as of 21 December 2026, written before any results. Measured results are in the [README](../README.md#results).

The hackathon runs until 28 December 2026. Confirm the exact closing time on the HackerEarth event page.

## Main research question

Which combination of Patram output format, parsing granularity and chunking produces the most reliable cited answers over many English documents, including for questions asked in Hindi?

### Lead hypothesis

We test this hypothesis first. The write-up reports the result whether it holds or not.

> Patram output with table- and chart-aware chunks gives higher answer accuracy and evidence recall on table and chart questions than fixed-size chunks and a Docling reader, at a matched context budget. Patram's abstention lowers false answers on unanswerable questions without a large rise in false abstentions.

The other comparisons support or qualify this claim. Do not assume that HTML, JSON, cropping or structured chunks will win. Sentences like "X improved Y by Z" are templates until measured numbers replace them.

## Fixed decisions

Revisit these only if a blocker appears during setup.

| Component | Decision | Reason |
| --- | --- | --- |
| Document reader | **Patram 1.5** (`bharatgenai/Patram1.5-7B`), BF16, served with the repo's vLLM patch. Transformers as a fallback. Greedy decoding. Revision pinned. | The track requires it, and vLLM makes bulk page parsing practical. |
| Answer model | **Patram 1.5**, given the retrieved parsed evidence plus up to 3 page images, within the 32,768-token limit. | Counts towards "Use of Patram" (20 points) and uses its built-in abstention. |
| Retriever | Hybrid of **BM25** and **bge-m3** dense vectors, merged with reciprocal rank fusion. | bge-m3 is multilingual, so Hindi queries can search English text directly. |
| Comparison readers | **Docling** with the same chunking, retrieval and answering steps (main comparison). **PyMuPDF** plain text (lower bound). ColQwen page-image retrieval is optional. | The track requires at least one other approach. Matching the downstream steps isolates the effect of the reader. |
| Query translation | **IndicTrans2** (open model), Hindi to English, tested as its own configuration. | Translation adds a component and a cost, so it is reported separately. |
| Answer scoring | The benchmark's own metric (ANLS for MP-DocVQA, its published protocol for MMLongBench-Doc). An open instruction model, fixed and declared, judges free-form answers on the custom set. | Where we change a benchmark's protocol (for example, an open judge instead of a closed one), we declare the change. We check the judge against 50 hand-labelled items. |

## Evaluation data

### Public benchmarks

Check the licence, answer format, evidence annotations and scoring protocol of each before use.

| Benchmark | Use | Subset |
| --- | --- | --- |
| **MP-DocVQA** (validation split; test answers are hidden) | Multi-page QA with answer-page labels, used to score page citations. Used for the format comparison. | About 250 questions, sampled with a fixed seed and grouped by document. |
| **MMLongBench-Doc** | Long PDFs (about 47 pages), evidence pages, cross-page questions, about 20% unanswerable. Used for abstention and table/chart results. | About 250 questions, stratified by evidence type (text, table, chart, layout) and by answerability. |

We disclose subset sizes, the seeds and how the subsets were selected.

**Across many documents:** MP-DocVQA normally restricts retrieval to one document. We also run it in a **pooled setting**, where every question searches the whole collection of documents in the subset. That setting is our own variant and is labelled as such. Results under the standard setting are reported as well.

### Custom set: public Indian reports

- **Documents:** 15–25 public government and RBI reports (annual reports, budget documents, statistical bulletins) that contain text, tables and charts. Use only public documents and record the source URL and licence of each. No personal records.
- **Questions:** about 60 hand-written questions, covering text, table, chart, multi-page and unanswerable cases.
- **Labels:** each question records the expected answer, document ID, PDF page index, printed page label (kept separate), supporting evidence, category and answerability.
- **Hindi pairs:** every custom question and about 100 benchmark questions get a Hindi version. If someone on the team reads Hindi, they check each pair. Otherwise we machine-translate, spot-check, and declare that in the write-up.

### Splits and leakage

- **Development data:** about 25% of the custom documents and a separate sample of about 50 benchmark questions. All configuration choices are made on this data only.
- **Test data:** everything else. Run it once, after the configuration is frozen.
- Split by document. A Hindi question stays in the same split as its English pair.
- Never train or tune on benchmark test data.

## Pipeline

```text
PDF collection
  → page images with stable (doc_id, page_index, page_label)
  → Patram parsing (Markdown / HTML / JSON), raw output cached
  → evidence records: normalized text, with the raw format and source reference kept
  → chunker (fixed | page | element-aware)
  → index (BM25 + bge-m3)
  → hybrid retrieval, top-k within a fixed token budget
  → Patram answer from evidence text + page images → answer with [doc, page] citations, or "not found"
```

- **Raw output:** keep each format's raw Markdown, HTML or JSON. Normalizing must not flatten every format into the same plain text before the comparison.
- **Citations:** taken from the IDs of the retrieved evidence, never from page numbers the model writes freely.
- **Provenance:** every run records the model revision, prompts, configuration, parsing failures, timings, token counts and outputs per example.

## Experiments

Each experiment changes one factor and holds the rest fixed: documents, questions, retriever, answer model and **context budget in tokens** (not just the number of chunks).

| # | Question | Configurations | Data | Measures |
| --- | --- | --- | --- | --- |
| **E1** | Markdown, HTML or JSON? | Whole-page parsing in each format. Fixed-size chunks. | MP-DocVQA subset + custom development set | Parsing success rate, evidence recall@k, answer score, tokens per page, parsing latency |
| **E2** | Which chunking strategy? | Fixed-size vs page-level vs element-aware (tables and charts as their own chunks, carrying title, column headers, units, legend and caption) | Both benchmarks + custom | Evidence recall@k, complete-evidence success, answer score, by category |
| **E2x** | Does the best format depend on chunking? | 2 × 2: the top two formats × fixed vs element-aware | Development subset | Whether the ranking changes |
| **E3** | Whole page or cropped? | Whole-page parsing vs Patram's element prompts on table/chart regions ("give me the table as Markdown"). If needed, a fixed 2×2 tile split. Crops never use gold evidence. | Table and chart pages only | Table/chart answer score, lost context (captions, units, footnotes), extra calls and latency |
| **E4** | Citations and "not found" | Patram abstention prompt vs a prompt that forces an answer | MMLongBench-Doc + custom unanswerable questions | Abstention precision and recall, false answers, false abstentions on answerable questions, citation support |
| **E5** | Hindi questions | English query vs Hindi query searched directly (bge-m3) vs Hindi query translated with IndicTrans2 | Paired English/Hindi questions | Paired gap in retrieval and answers, translation cost |
| **E6** | Another reader | Docling and PyMuPDF with matched downstream steps. Docling's native chunking reported as a separate full-pipeline comparison. | Test sets | Same as E2 |

**Order:** E1 and E2 run on development data, and their winners carry forward. E3 to E5 use the carried-forward configuration. The configuration is then frozen, and the frozen system, the E6 baselines and the E7 component ablations run once on the test data.

### E7: Component ablations

E1–E6 answer the questions the track asks. E7 checks our own design choices by removing or swapping one part of the frozen system at a time. Except for E7a, these reuse the cached parsing output, so they need no new Patram parsing.

| # | Component | Variants (★ = frozen-system default) | Data | Measures |
| --- | --- | --- | --- | --- |
| **E7a** | What Patram sees when answering | Evidence text only vs text + retrieved page images ★ | Both benchmarks + custom, split by category | Answer score (tables and charts especially), abstention, latency, context tokens |
| **E7b** | Retriever | BM25 only vs bge-m3 only vs hybrid ★ | All sets, English and Hindi queries | Evidence recall@k, answer score, paired English–Hindi gap |
| **E7c** | Reranker | None ★ vs bge-reranker-v2-m3 over the top 50 | All sets | Evidence recall@k, answer score, query latency |
| **E7d** | Context budget | Several token budgets (for example 2k / 4k / 8k / 16k), with top-k filled up to each budget | Development + test | Accuracy against tokens and latency (a cost curve) |
| **E7e** | What element-aware chunks keep | Full (title, headers, units, legend, caption) ★ vs no header or unit carry-over vs no title or caption | Table and chart questions | Evidence recall@k, answer score on tables and charts |

**Rules:**

- **One change at a time:** each E7 variant changes only its own component. Everything else stays at the frozen configuration.
- **Defaults come from development data:** the ★ defaults are chosen there. E7 runs on test data only to report the effect of each component, never to change the frozen system after the fact.
- **Reranker:** if E7c shows a clear gain on development data before the freeze, the frozen system may adopt the reranker. Record that decision.
- **E7a cost:** it is the only ablation that adds Patram calls, because page images make the context longer at answer time. It shows whether rereading the page images adds value beyond the parsed text.

**Optional, only if E1–E7 finish early:**
- ColQwen page-image retrieval.
- A bounded second retrieval round for multi-page questions.

## Metrics and statistics

- **Retrieval:** evidence-page recall@k (k stated), and complete-evidence success for questions that need more than one page.
- **Answers:** the benchmark metric, plus error analysis by category (text, table, chart, multi-page). Numbers and units are normalized by a declared rule.
- **Citations:** whether the cited page supports the answer (checked by the judge, with a hand-checked sample), and whether all required pages are cited.
- **Abstention:**
  - "Not found" on a truly unanswerable question counts as correct.
  - "Not found" because retrieval missed the page is a failure on an answerable question, reported separately as a retrieval miss.
  - False answers and false abstentions are both reported.
- **Cost:**
  - Parsing: seconds per page and output tokens.
  - Querying: latency, model calls, context tokens.
  - Index size.
- **Uncertainty:** 95% bootstrap confidence intervals. Paired tests (paired bootstrap or McNemar) when comparing configurations on the same questions. No broad claims from the small development set.

### Failure taxonomy

Every wrong answer is labelled with one of:

- parsing error
- format-validation failure
- retrieval miss
- incomplete evidence
- answer-generation error
- wrong abstention
- citation unsupported

## Compute budget

These figures are estimates. Measure real throughput on day 1 and rescale the subsets.

- **Target hardware:** one GPU with 24 GB or more (L4, A10, 3090/4090 or A100). A 16 GB card needs an int8 community build, which must be declared.
- **Pages:** about 1,000–1,500 (MP-DocVQA subset) + about 2,500–3,000 (MMLongBench-Doc subset) + about 800 (custom).
- **To cut cost:**
  - Parse all three formats only for the E1 data (MP-DocVQA subset + custom development set).
  - Parse MMLongBench-Doc in the winning format only.
  - Run E3 crop parsing on table and chart pages only.
- **Caching:** cache all parsing output so that retrieval and answering experiments never re-run the parser.

## Repository and commands

The repository root is this workspace. See the [README](../README.md) for the full layout.

```text
src/patram_ref/          ingest, patram (client/prompts), readers, normalize, chunk, retrieve, answer, pipeline, runner, cli
src/patram_ref/eval/     metrics, scoring, report, judge
src/patram_ref/benchmarks/  custom, mp_docvqa, mmlongbench loaders
configs/                 base.yaml, final.yaml, experiments/e1…e7 (variants override only what they test)
data/manifests/          document lists, URLs, licences, splits, question files
data/pdfs/custom/        the custom set's 17 Government of India PDFs (reuse terms in data/manifests/SCHEMA.md); no benchmark PDFs
scripts/                 run_eval, parse_corpus, download_benchmarks
results/                 per-example JSONL + summaries per experiment and variant (committed)
```

- `python scripts/run_eval.py --config configs/final.yaml` runs the evaluation and prints the comparison table, with bootstrap confidence intervals and paired differences, as the rules require.
- `patram-ref ask --pdfs <dir> "question"` and a small Gradio app let judges try their own documents.
- Both parsing output and answer calls are cached, keyed on the exact request and the model revision.
- `--offline` reruns everything from those caches without a GPU or a Patram server.
- `--rescore` recomputes the metrics from saved predictions.
- Caches are published where licences allow.

## Schedule

| Date | Work | Exit criterion |
| --- | --- | --- |
| **21–22 Dec** | GPU and model access; vLLM running; parse one text page and one table page; ingestion and caching; download benchmarks and check licences; choose the custom documents | Patram parses pages on our GPU; throughput measured; subsets sized |
| **22–23 Dec** | Bulk parsing (E1 data in 3 formats); BM25 + bge-m3 index; Patram answering with citations; scoring scripts; write the custom questions | First end-to-end query across several PDFs, with citations and a "not found" case |
| **24 Dec** | E1, E2, E2x on development data; Docling and PyMuPDF baselines parsed | Format and chunking chosen |
| **25 Dec** | E3, E4; Hindi translations and E5 | Configuration frozen |
| **26 Dec** | Test-set runs (frozen system + E6 baselines + E7 component ablations); confidence intervals; failure analysis; demo app | Final tables produced by a single command |
| **27 Dec** | Write-up (2 pages), video (3 min), README, reproducibility check from a clean clone | Submission complete |
| **28 Dec** | Buffer; submit before the deadline | Submitted |

**Cut order if behind schedule:** optional extensions → E7d and E7e → E3 tile split → E7c → the pooled MP-DocVQA setting → shrink the MMLongBench-Doc subset. Never cut the public benchmark, the Docling comparison, abstention, Hindi, E7a, E7b or the single eval command.

## Submission artifacts

- **Public repository:** setup instructions, pinned dependencies and the model revision.
- **One evaluation command** that prints the comparison table. Per-example results committed.
- **Data:** manifests, split definitions, configurations and the custom question set, where licences allow.
- **Results by category:** text, table, chart, multi-page, answerability and question language. Representative failures and limitations.
- **Demo:** the `ask` CLI and the Gradio demo.
- **Video and write-up:** a video of up to 3 minutes and a write-up of up to 2 pages, built around the measured headline finding.

## Open blockers

1. **GPU access.** Nothing can run until this is confirmed.
2. **Team size and roles.**
3. **Exact closing time** from the HackerEarth event page.
4. **Hindi reviewer:** whether someone on the team can check the Hindi questions.
5. **Licences:** benchmark licences, and whether parsed output can be republished.

No paid compute, external publication or repository upload has been done.
