"""Hindi versions of benchmark questions (issue #14).

data/manifests/hindi_benchmark_questions.jsonl holds one row per translated benchmark
question: ``qid`` of the English question, ``source`` (benchmark), ``split``, ``category``,
``question_en`` (the English text it was translated from), ``question`` (Hindi) and
``meta.translation``. ``add_hindi`` gives each translated English question the pair_id
``p-<qid>`` and adds a Hindi copy ``<qid>-hi`` with the same answers, evidence and split.
The custom set keeps its Hindi rows in custom_questions.jsonl instead.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ..records import Question

HINDI_BENCHMARK = Path("data/manifests/hindi_benchmark_questions.jsonl")


def read_rows(path: Path = HINDI_BENCHMARK) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def add_hindi(questions: list[Question], source: str, path: Path = HINDI_BENCHMARK) -> list[Question]:
    rows = {r["qid"]: r for r in read_rows(path) if r["source"] == source and r.get("question")}
    out: list[Question] = []
    for q in questions:
        r = rows.pop(q.qid, None)
        if r is None:
            out.append(q)
            continue
        if r["question_en"] != q.question or r["split"] != q.split:
            raise ValueError(f"{q.qid}: the Hindi file was made from a different version of this question")
        pair = f"p-{q.qid}"
        out.append(replace(q, pair_id=pair))
        out.append(replace(
            q, qid=f"{q.qid}-hi", question=r["question"], lang="hi", pair_id=pair,
            meta={**q.meta, "translation": r.get("meta", {}).get("translation")},
        ))
    if rows:
        raise ValueError(f"{len(rows)} Hindi rows match no {source} question, e.g. {sorted(rows)[:3]}")
    return out
