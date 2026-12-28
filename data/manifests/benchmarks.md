# Benchmark sources and licences

Subsets are fixed by `mmlongbench_subset.json` and `mp_docvqa_subset.json` in this folder: dataset, pinned revision, seed, parameters, document split, file hashes and question IDs. `python scripts/download_benchmarks.py` fetches exactly those files. Benchmark documents and images are not committed.

| Benchmark | Source used | Licence | Split used |
| --- | --- | --- | --- |
| MMLongBench-Doc | [yubo2333/MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc) at revision in manifest | Project repository [mayubo2333/MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) is Apache-2.0; the dataset card states no licence; the PDFs are public documents under their publishers' terms | all 1,091 questions, split dev/test by document |
| MP-DocVQA | [lmms-lab-encoder/MP-DocVQA](https://huggingface.co/datasets/lmms-lab-encoder/MP-DocVQA) (ungated mirror of the [RRC release](https://rrc.cvc.uab.es/?ch=17)) at revision in manifest | MIT, per the authors' dataset card ([rubentito/mp-docvqa](https://huggingface.co/datasets/rubentito/mp-docvqa)); page images come from the UCSF Industry Documents Library via DocVQA | validation (test answers are hidden), split dev/test by document |

The [cache release](https://github.com/Rishiatweb/Patram-Ref/releases/tag/caches-2026-12-28) contains text that the readers extracted from these documents, for research and to reproduce our results. It contains no PDFs or page images. To have a document's text removed, open an issue.

## Selection

Seed 13 for both. Every question on a selected document is kept, since its pages are parsed anyway.

**MMLongBench-Doc:** documents are shuffled and assigned to dev, then test, until each page budget (700 dev, 2,800 test) is reached.

| Split | Documents | Pages | Questions | Unanswerable |
| --- | --- | --- | --- | --- |
| dev | 15 | 692 | 131 | 24 |
| test | 63 | 2,795 | 514 | 123 |

Category counts per split, and for the full dataset, are in the manifest's `stats`. Categories map `evidence_sources`: one source gives that source's category, several give `mixed`, and none gives `unlabelled`.

`evidence_pages` are 1-based page numbers and are converted to 0-based indices. On 150 single-page questions, the answer string appeared on page `p-1` in 53 cases and on page `p` in 16.

**Excluded: `mi_phone`** (9 questions). The file served by the Hub does not match its recorded LFS SHA-256. Its contents are a different document (a university housing brochure, not the phone manual the questions ask about). A second file, `dr-vorapptchapter1emissionsources-…`, has wrong size metadata on the Hub, but its SHA-256 matches, so it was kept.

**Wrong document, found after the test runs:** that second file is not the document its questions are about. The questions (`mmlb-0846` to `mmlb-0855`, 8 answerable and 2 unanswerable) are about vehicle emissions; the PDF is a 196-slide deck on digital marketing. The hash check could not show this, because the Hub's own file is the wrong one. The reported scores keep all 514 questions, as frozen. Without these 10, the final system scores 0.267 instead of 0.265, and no comparison in the README changes its conclusion. We compared the wording of every other MMLongBench-Doc and MP-DocVQA document in our subsets with its questions, read the ones with the least overlap, and found no other mismatch.

**MP-DocVQA:** the text columns of all 29 validation shards are read without images. Documents come from 4 randomly chosen shards (3, 10, 18, 19), to bound the download, and are assigned to dev, then test, until each question budget (50 dev, 250 test) is reached.

| Split | Documents | Pages | Questions |
| --- | --- | --- | --- |
| dev | 11 | 64 | 50 |
| test | 50 | 229 | 250 |

Page images are written into one PDF per document, sized so that rendering at 144 DPI (`parse.dpi`) reproduces the original pixels. These PDFs have no text layer, so the PyMuPDF text baseline is meaningful only on born-digital documents. MP-DocVQA has no question-type labels here (`category: unlabelled`), and every question is answerable.

`answer_page_idx` is a 0-based index into `page_ids`. This was checked visually on one document: `sncw0217`, index 2, shows the answer "$175,000".

## Pooled setting

With `data.pooled: true`, each question searches every document of its split (dev or test), never documents from the other split.
