"""End-to-end wiring check with a fake Patram server (no GPU): PDF -> parse -> chunk ->
BM25 -> answer -> citations -> score. Also checks the answer cache makes runs repeatable."""

from pathlib import Path

import fitz

from patram_ref.config import deep_merge, load_config
from patram_ref.eval.score import score_one
from patram_ref.patram import PatramClient
from patram_ref.pipeline import System
from patram_ref.records import PageRef, Question

ROOT = Path(__file__).resolve().parents[1]


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    for text in ["Introduction to the annual report.", "Total expenditure in 2024-25 was 1234 crore.", "Board members list."]:
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)


def _fake_chat(self, images, text, max_tokens=None):
    if text.startswith("Parse this document"):
        # Pages are parsed in order, so the call count tells us which page this is.
        _fake_chat.n += 1
        page_texts = ["# Intro\n\nIntroduction to the annual report.",
                      "# Finance\n\nTotal expenditure in 2024-25 was 1234 crore.",
                      "# Board\n\nBoard members list."]
        return {"text": page_texts[(_fake_chat.n - 1) % 3], "usage": {"completion_tokens": 10}, "latency_s": 0.01}
    _fake_chat.answers += 1
    if "expenditure" in text and "1234" in text:
        return {"text": "ANSWER: 1234 crore\nSOURCES: S1", "usage": {}, "latency_s": 0.01}
    return {"text": "ANSWER: NOT FOUND\nSOURCES:", "usage": {}, "latency_s": 0.01}


def test_end_to_end_with_fake_patram(tmp_path, monkeypatch):
    _fake_chat.n = 0
    _fake_chat.answers = 0
    monkeypatch.setattr(PatramClient, "chat", _fake_chat)
    pdf = tmp_path / "report.pdf"
    _make_pdf(pdf)
    cfg = deep_merge(load_config(ROOT / "configs/base.yaml"), {
        "retrieve": {"method": "bm25"},
        "chunk": {"strategy": "element"},
        "parse": {"concurrency": 1},  # the fake maps calls to pages by call order
        "paths": {"cache": str(tmp_path / "cache"), "results": str(tmp_path / "results")},
    })
    system = System(cfg, {"report": pdf})
    assert system.parse_stats["pages"] == 3 and system.parse_stats["parse_failures"] == 0

    q = Question("q1", "What was the total expenditure in 2024-25?", ["1234 crore"], True,
                 [PageRef("report", 1)], ["report"], category="table")
    pred = system.answer(q)
    assert pred.answer == "1234 crore"
    assert [c.key for c in pred.citations] == [("report", 1)]
    row = score_one(q, pred, cfg)
    assert row["em"] == 1.0 and row["recall@1"] == 1.0 and row["outcome"] == "answered"

    # Second system from caches only: no parsing calls, no answer calls, same prediction.
    calls_before = (_fake_chat.n, _fake_chat.answers)
    offline = System(cfg, {"report": pdf}, offline=True)
    again = offline.answer(q)
    assert (_fake_chat.n, _fake_chat.answers) == calls_before
    assert again.answer == pred.answer and again.model_calls == 0
