"""Benchmark loaders. Each returns (questions, {doc_id: pdf_path})."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from ..records import Question
from . import custom, mmlongbench, mp_docvqa
from .hindi import add_hindi

LOADERS = {
    "custom": custom.load,
    "mp_docvqa": mp_docvqa.load,
    "mmlongbench": mmlongbench.load,
}


def load_benchmark(cfg: dict[str, Any]) -> tuple[list[Question], dict[str, Path]]:
    dcfg = cfg["data"]
    questions, docs = LOADERS[dcfg["benchmark"]](cfg)
    if dcfg["benchmark"] != "custom":  # the custom set keeps its Hindi rows in its own file
        questions = add_hindi(questions, dcfg["benchmark"])
    questions = [q for q in questions if q.split == dcfg.get("split", q.split)]
    split_docs = {d for q in questions for d in q.doc_ids}  # pooled scope: the whole split
    if dcfg.get("paired_only"):  # only questions that have both an English and a Hindi version
        hindi = {q.pair_id for q in questions if q.lang == "hi"}
        questions = [q for q in questions if q.pair_id in hindi]
    if dcfg.get("query_lang"):
        questions = [q for q in questions if q.lang == dcfg["query_lang"]]
    if dcfg.get("categories"):
        questions = [q for q in questions if q.category in dcfg["categories"]]
    if dcfg.get("limit"):
        rng = random.Random(int(dcfg.get("seed", 0)))
        questions = sorted(rng.sample(questions, min(int(dcfg["limit"]), len(questions))), key=lambda q: q.qid)
    # Only parse documents in scope. The pooled setting searches every document of the
    # split (never documents from another split), even after category/language/limit filters.
    needed = {d for q in questions for d in q.doc_ids}
    scope = split_docs if dcfg.get("pooled") else needed
    docs = {d: p for d, p in docs.items() if d in scope}
    missing = needed - set(docs)
    if missing:
        raise FileNotFoundError(f"{len(missing)} documents missing, e.g. {sorted(missing)[:3]}")
    return questions, docs
