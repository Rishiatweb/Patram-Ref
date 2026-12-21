"""MMLongBench-Doc (https://huggingface.co/datasets/yubo2333/MMLongBench-Doc).

TODO(day 1-2):
- check the licence; download PDFs and samples
- evidence_pages are 1-based in the source data -> convert to 0-based page_index
- answer "Not answerable" -> answerable=False, answers=[]
- evidence_sources (Pure-text, Table, Chart, Layout, Figure) -> category
- stratified ~250-question subset by evidence source and answerability, fixed seed;
  dev/test split by document
- its official scoring uses a closed model to extract answers; we score with our declared
  open judge / rules and state the deviation
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..records import Question


def load(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    raise NotImplementedError("MMLongBench-Doc loader not implemented yet")
