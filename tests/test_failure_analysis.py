import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "failure_analysis", Path(__file__).resolve().parents[1] / "scripts" / "failure_analysis.py")
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

GOLD = {("d", 0), ("d", 1)}
TEXT = {("d", 0): "Revenue was 1,234 crore.", ("d", 1): "See chart."}


def _label(gold="1234", raw="WORK: x\nANSWER: 9", doc="d", pages=(0, 1), **score):
    s = {"anls": 0.0, "answerable": True, "abstained": False, "evidence_in_context": set(pages) == {0, 1}, "gold": [gold], **score}
    chunks = [{"chunk_id": f"c{i}", "refs": [{"doc_id": "d", "page_index": i}]} for i in (0, 1, 2)]
    p = {"raw_output": raw, "retrieved": chunks, "meta": {"packed": [f"c{i}" for i in pages]}}
    return fa.label(s, p, GOLD, TEXT, [doc])


@pytest.mark.parametrize("kwargs, expected", [
    ({"anls": 0.5}, None),
    ({"answerable": False, "evidence_in_context": None}, "answered_unanswerable"),
    ({"pages": (2,)}, "retrieval_miss"),
    ({"pages": (0, 2)}, "incomplete_evidence"),
    ({"raw": "WORK: a, b, a, b"}, "unfinished"),
    ({"abstained": True}, "wrong_abstention"),
    ({}, "answer_error_value_in_text"),
    ({"gold": "123"}, "answer_error_value_not_in_text"),  # whole values only
    ({"doc": next(iter(fa.WRONG_DOCUMENTS))}, "benchmark_error"),
])
def test_label(kwargs, expected):
    assert _label(**kwargs) == expected
