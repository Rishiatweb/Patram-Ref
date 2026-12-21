"""Benchmark loaders. Each returns (questions, {doc_id: pdf_path})."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from ..records import Question
from . import custom, mmlongbench, mp_docvqa

LOADERS = {
    "custom": custom.load,
    "mp_docvqa": mp_docvqa.load,
    "mmlongbench": mmlongbench.load,
}


def load_benchmark(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    dcfg = cfg["data"]
    questions, docs = LOADERS[dcfg["benchmark"]](cfg)
    questions = [q for q in questions if q.split == dcfg.get("split", q.split)]
    if dcfg.get("query_lang"):
        questions = [q for q in questions if q.lang == dcfg["query_lang"]]
    if dcfg.get("categories"):
        questions = [q for q in questions if q.category in dcfg["categories"]]
    if dcfg.get("limit"):
        rng = random.Random(int(dcfg.get("seed", 0)))
        questions = sorted(rng.sample(questions, min(int(dcfg["limit"]), len(questions))), key=lambda q: q.qid)
    # Only parse documents that are in scope; the pooled setting searches all of them.
    needed = {d for q in questions for d in q.doc_ids}
    if not dcfg.get("pooled"):
        docs = {d: p for d, p in docs.items() if d in needed}
    missing = needed - set(docs)
    if missing:
        raise FileNotFoundError(f"{len(missing)} documents missing, e.g. {sorted(missing)[:3]}")
    return questions, docs
