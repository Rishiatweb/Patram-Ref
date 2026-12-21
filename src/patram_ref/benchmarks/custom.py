"""Custom set: public Indian government / RBI reports.

Files (see data/manifests/SCHEMA.md):
  data/manifests/documents.csv           doc_id,title,source_url,licence,split,local_path
  data/manifests/custom_questions.jsonl  one Question per line (English and Hindi rows)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..records import Question

MANIFESTS = Path("data/manifests")


def load(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    docs_csv = MANIFESTS / "documents.csv"
    q_jsonl = MANIFESTS / "custom_questions.jsonl"
    if not docs_csv.exists() or not q_jsonl.exists():
        raise FileNotFoundError(f"custom set needs {docs_csv} and {q_jsonl} (see *.example files)")
    pdf_root = Path(cfg["paths"]["pdfs"])
    with docs_csv.open(encoding="utf-8") as f:
        docs = {row["doc_id"]: pdf_root / row["local_path"] for row in csv.DictReader(f)}
    questions = []
    with q_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                d.setdefault("source", "custom")
                questions.append(Question.from_dict(d))
    return questions, docs
