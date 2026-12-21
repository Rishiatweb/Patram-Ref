"""Custom set: public Government of India documents (Union Budget 2026-27, Economic Survey
2025-26, MoSPI PLFS bulletins). See data/manifests/SCHEMA.md.

Files:
  data/manifests/documents.csv           doc_id, title, publisher, source_url, licence, split,
                                         local_path, pages, sha256
  data/manifests/custom_questions.jsonl  one Question per line (English and Hindi rows)

PDFs are not committed; ``fetch`` downloads each from its source URL and checks its SHA-256.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from ..records import Question

MANIFESTS = Path("data/manifests")
DOCS_CSV = MANIFESTS / "documents.csv"
QUESTIONS = MANIFESTS / "custom_questions.jsonl"


def read_documents() -> list[dict[str, str]]:
    with DOCS_CSV.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch(pdf_root: Path = Path("data/pdfs")) -> list[str]:
    """Download every document, verifying its SHA-256. Returns the doc_ids that failed (a
    changed file is not saved: report it so the questions can be re-checked)."""
    import requests

    failed = []
    for row in read_documents():
        out = pdf_root / row["local_path"]
        if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == row["sha256"]:
            continue
        try:
            r = requests.get(row["source_url"], timeout=180)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"FAILED {row['doc_id']}: {e}")
            failed.append(row["doc_id"])
            continue
        if hashlib.sha256(r.content).hexdigest() != row["sha256"]:
            print(
                f"FAILED {row['doc_id']}: the file at {row['source_url']} has changed since the set "
                "was built (SHA-256 differs); not saved"
            )
            failed.append(row["doc_id"])
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.content)
        print("fetched", row["doc_id"])
    return failed


def load(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    if not DOCS_CSV.exists() or not QUESTIONS.exists():
        raise FileNotFoundError(f"custom set needs {DOCS_CSV} and {QUESTIONS}")
    pdf_root = Path(cfg["paths"]["pdfs"])
    docs = {row["doc_id"]: pdf_root / row["local_path"] for row in read_documents()}
    questions = []
    with QUESTIONS.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                d.setdefault("source", "custom")
                questions.append(Question.from_dict(d))
    return questions, docs
