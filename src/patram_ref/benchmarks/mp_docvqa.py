"""MP-DocVQA (validation split; test answers are hidden on the RRC server).

TODO(day 1-2):
- download images/OCR + qas from the official source (https://rrc.cvc.uab.es/?ch=17);
  check the licence and record it in data/manifests/benchmarks.md
- MP-DocVQA ships page *images*, not PDFs: wrap each document's page images into one PDF
  per doc under data/benchmarks/mp_docvqa/pdfs/<doc_id>.pdf (keeps one ingestion path)
- map answer_page_idx -> Question.evidence (0-based page index), doc_id -> doc_ids
- sample ~250 questions with a fixed seed, grouped by document; dev/test split by document
- category from question_types where available
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..records import Question


def load(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    raise NotImplementedError("MP-DocVQA loader not implemented yet")
