"""Offline tests for benchmark parsing and subset selection (no downloads)."""

import io

import fitz
from PIL import Image

from patram_ref import benchmarks
from patram_ref.benchmarks import mmlongbench, mp_docvqa
from patram_ref.benchmarks.common import select_docs_by_budget
from patram_ref.config import deep_merge, load_config
from patram_ref.records import PageRef, Question


def test_mmlongbench_pages_are_converted_to_zero_based():
    row = {"doc_id": "report.pdf", "question": "Q?", "answer": "8", "evidence_pages": "[2, 22, 23]",
           "evidence_sources": "['Pure-text (Plain-text)']", "answer_format": "Int", "doc_type": "x"}
    q = mmlongbench.row_to_question(7, row, "dev")
    assert q.qid == "mmlb-0007" and q.doc_ids == ["report"]
    assert [e.page_index for e in q.evidence] == [1, 21, 22]
    assert q.category == "text" and q.meta["multi_page"] and q.answerable


def test_mmlongbench_unanswerable_and_mixed():
    row = {"doc_id": "r.pdf", "question": "Q?", "answer": "Not answerable", "evidence_pages": "[]",
           "evidence_sources": "[]", "answer_format": "None"}
    q = mmlongbench.row_to_question(0, row, "test")
    assert not q.answerable and q.answers == [] and q.evidence == [] and q.category == "unanswerable"
    row2 = {**row, "answer": "x", "evidence_pages": "[1]", "evidence_sources": "['Chart', 'Table']"}
    assert mmlongbench.row_to_question(1, row2, "test").category == "mixed"


def test_mp_docvqa_row():
    row = {"questionId": "123", "question": " Total? ", "doc_id": "abcd0001",
           "page_ids": "['abcd0001_p0', 'abcd0001_p1', 'abcd0001_p2']",
           "answers": "['$175,000', '175,000']", "answer_page_idx": "2"}
    q = mp_docvqa.row_to_question(row, "test")
    assert q.qid == "mpdocvqa-123" and q.question == "Total?"
    assert q.answers == ["$175,000", "175,000"]
    assert q.evidence == [PageRef("abcd0001", 2)] and q.meta["n_pages"] == 3


def test_budget_selection_is_disjoint_bounded_and_deterministic():
    docs = {f"d{i}": {"pages": (i % 7) + 1} for i in range(60)}
    a = select_docs_by_budget(docs, 13, {"dev": 20, "test": 80}, "pages")
    assert a == select_docs_by_budget(docs, 13, {"dev": 20, "test": 80}, "pages")
    assert a != select_docs_by_budget(docs, 14, {"dev": 20, "test": 80}, "pages")
    for split, budget in (("dev", 20), ("test", 80)):
        used = sum(docs[d]["pages"] for d, s in a.items() if s == split)
        assert 0 < used <= budget
    # A document too big for dev stays available to test.
    big = {"huge": {"pages": 50}, **{f"s{i}": {"pages": 1} for i in range(5)}}
    out = select_docs_by_budget(big, 0, {"dev": 5, "test": 50}, "pages")
    assert out.get("huge") == "test"


def test_images_to_pdf_keeps_pixels_at_src_dpi(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, format="PNG")
    out = tmp_path / "doc.pdf"
    mp_docvqa._images_to_pdf([{"bytes": buf.getvalue()}, {"bytes": buf.getvalue()}], out)
    with fitz.open(out) as d:
        assert d.page_count == 2
        pix = d[0].get_pixmap(dpi=mp_docvqa.SRC_DPI)
        assert (pix.width, pix.height) == (400, 300)


def test_pooled_scope_is_the_split(monkeypatch, tmp_path):
    def q(qid, doc, split):
        return Question(qid, "?", ["a"], True, [PageRef(doc, 0)], [doc], split=split)

    qs = [q("1", "a", "dev"), q("2", "b", "test"), q("3", "c", "test")]
    docs = {d: tmp_path / f"{d}.pdf" for d in "abc"}
    monkeypatch.setitem(benchmarks.LOADERS, "fake", lambda cfg: (qs, docs))
    base = load_config("configs/base.yaml")
    _, scoped = benchmarks.load_benchmark(deep_merge(base, {"data": {"benchmark": "fake", "split": "test", "limit": 1}}))
    _, pooled = benchmarks.load_benchmark(deep_merge(base, {"data": {"benchmark": "fake", "split": "test", "limit": 1, "pooled": True}}))
    assert len(scoped) == 1 and set(pooled) == {"b", "c"}
