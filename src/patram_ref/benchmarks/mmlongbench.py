"""MMLongBench-Doc (https://huggingface.co/datasets/yubo2333/MMLongBench-Doc).

1,091 questions over 135 long PDFs (about 47 pages each), about 20% unanswerable
(answer "Not answerable"). Fields: doc_id (PDF file name), doc_type, question, answer,
evidence_pages (string list, 1-based page numbers), evidence_sources (string list:
Chart, Table, Pure-text (Plain-text), Generalized-text (Layout), Figure), answer_format.

Subset: documents are shuffled with a fixed seed and assigned to dev, then test, until
each split's page budget is reached; every question on a selected document is kept, since
its pages are parsed anyway. Splits are therefore by document.

Scoring deviation: the official protocol extracts answers with a closed model; we score
with our declared rules and open judge instead (stated in the write-up).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from ..records import PageRef, Question
from .common import HashMismatchError, dataset_revision, hf_download, lfs_hashes, sha256_file, distribution, load_manifest, select_docs_by_budget, write_manifest

NAME = "mmlongbench"
DATASET = "yubo2333/MMLongBench-Doc"
PARQUET = "data/train-00000-of-00001.parquet"

SOURCE_MAP = {
    "chart": "chart",
    "table": "table",
    "pure-text (plain-text)": "text",
    "generalized-text (layout)": "layout",
    "figure": "figure",
}


def root(cfg: dict[str, Any] | None = None) -> Path:
    base = (cfg or {}).get("paths", {}).get("benchmarks", "data/benchmarks")
    return Path(base) / NAME


def _parse_list(s: str | None) -> list:
    if not s or not s.strip():
        return []
    try:
        v = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return [s]
    return list(v) if isinstance(v, (list, tuple)) else [v]


def qid_for(index: int) -> str:
    return f"mmlb-{index:04d}"


def row_to_question(index: int, row: dict[str, Any], split: str) -> Question:
    doc_id = Path(row["doc_id"]).stem
    answer = (row["answer"] or "").strip()
    answerable = answer.lower() != "not answerable"
    # evidence_pages are 1-based page numbers; we use 0-based PDF indices.
    pages = sorted({int(p) - 1 for p in _parse_list(row["evidence_pages"]) if str(p).strip().lstrip("-").isdigit()})
    sources = [SOURCE_MAP.get(str(s).strip().lower(), "other") for s in _parse_list(row["evidence_sources"])]
    if not answerable:
        category = "unanswerable"
    elif len(set(sources)) == 1:
        category = sources[0]
    else:
        category = "mixed" if sources else "unlabelled"
    return Question(
        qid=qid_for(index),
        question=row["question"].strip(),
        answers=[answer] if answerable else [],
        answerable=answerable,
        evidence=[PageRef(doc_id, p) for p in pages if p >= 0] if answerable else [],
        doc_ids=[doc_id],
        category=category,
        lang="en",
        split=split,
        source=NAME,
        meta={
            "answer_format": row.get("answer_format"),
            "doc_type": row.get("doc_type"),
            "evidence_sources": sources,
            "multi_page": len(pages) > 1,
        },
    )


def _read_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _download(filename: str, revision: str, dest: Path) -> Path:
    return hf_download(DATASET, filename, revision, dest)


def select(seed: int = 13, dev_pages: int = 700, test_pages: int = 2800, dest: Path | None = None) -> Path:
    """Download everything once, choose the subset, write the manifest."""
    import fitz
    from tqdm import tqdm

    dest = dest or root()
    revision = dataset_revision(DATASET)
    rows = _read_rows(_download(PARQUET, revision, dest))
    files = sorted({r["doc_id"] for r in rows})
    stems = [Path(f).stem for f in files]
    if len(set(stems)) != len(stems):
        raise ValueError("document file stems are not unique")
    expected = lfs_hashes(DATASET, [f"documents/{f}" for f in files], revision)
    docs: dict[str, dict[str, Any]] = {}
    excluded: dict[str, str] = {}
    for f in tqdm(files, desc="MMLongBench PDFs"):
        try:
            path = _download(f"documents/{f}", revision, dest)
        except HashMismatchError as e:
            excluded[Path(f).stem] = str(e)
            continue
        digest = sha256_file(path)
        if expected.get(f"documents/{f}") and digest != expected[f"documents/{f}"]:
            excluded[Path(f).stem] = "file does not match its recorded SHA-256"
            path.unlink()
            continue
        with fitz.open(path) as d:
            docs[Path(f).stem] = {"file": f, "pages": d.page_count, "sha256": digest,
                                  "questions": sum(r["doc_id"] == f for r in rows)}
    chosen = select_docs_by_budget(docs, seed, {"dev": dev_pages, "test": test_pages}, key="pages")

    questions = [row_to_question(i, r, chosen[Path(r["doc_id"]).stem])
                 for i, r in enumerate(rows) if Path(r["doc_id"]).stem in chosen]
    all_questions = [row_to_question(i, r, "all") for i, r in enumerate(rows)]
    stats = {
        split: {
            "documents": sum(s == split for s in chosen.values()),
            "pages": sum(docs[d]["pages"] for d, s in chosen.items() if s == split),
            "questions": sum(q.split == split for q in questions),
            "category": distribution(q.category for q in questions if q.split == split),
        }
        for split in ("dev", "test")
    }
    stats["full_dataset_category"] = distribution(q.category for q in all_questions)
    return write_manifest(NAME, {
        "dataset": DATASET,
        "revision": revision,
        "seed": seed,
        "params": {"dev_pages": dev_pages, "test_pages": test_pages, "unit": "pages"},
        "excluded_docs": excluded,
        "stats": stats,
        "docs": {d: {**docs[d], "split": s} for d, s in sorted(chosen.items())},
        "question_ids": [q.qid for q in questions],
    })


def fetch(dest: Path | None = None) -> None:
    """Download only the files the committed manifest needs, at its pinned revision."""
    from tqdm import tqdm

    dest = dest or root()
    m = load_manifest(NAME)
    _download(PARQUET, m["revision"], dest)
    for doc, info in tqdm(m["docs"].items(), desc="MMLongBench PDFs"):
        path = _download(f"documents/{info['file']}", m["revision"], dest)
        if sha256_file(path) != info["sha256"]:
            raise HashMismatchError(f"{doc}: downloaded PDF does not match the manifest SHA-256")


def load(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    m = load_manifest(NAME)
    base = root(cfg)
    parquet = base / PARQUET
    if not parquet.exists():
        raise FileNotFoundError(f"{parquet} missing: run scripts/download_benchmarks.py --only {NAME}")
    rows = _read_rows(parquet)
    wanted = set(m["question_ids"])
    questions = [
        row_to_question(i, r, m["docs"][Path(r["doc_id"]).stem]["split"])
        for i, r in enumerate(rows) if qid_for(i) in wanted
    ]
    if len(questions) != len(wanted):
        raise ValueError("local MMLongBench-Doc data does not match the manifest revision")
    docs = {d: base / "documents" / info["file"] for d, info in m["docs"].items()}
    return questions, docs
