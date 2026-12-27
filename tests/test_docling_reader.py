"""Docling reader: caching, cache key, failures. Docling itself is faked unless
PATRAM_TEST_DOCLING=1 (then one test runs the real converter on a generated PDF)."""

import os
from pathlib import Path

import fitz
import pytest

from patram_ref import readers
from patram_ref.config import deep_merge, load_config
from patram_ref.readers import MissingCacheError, docling_cache, parse_corpus, parse_stats, parse_with_docling

ROOT = Path(__file__).resolve().parents[1]


def _pdf(path: Path, texts: list[str]) -> Path:
    doc = fitz.open()
    for t in texts:
        doc.new_page(width=400, height=400).insert_text((40, 60), t, fontsize=14)
    doc.save(path)
    return path


def _cfg(tmp_path, **docling):
    return deep_merge(load_config(ROOT / "configs/base.yaml"), {
        "parse": {"reader": "docling", "format": "markdown", "docling": docling},
        "paths": {"cache": str(tmp_path / "cache")},
    })


class FakeDocling:
    """Stands in for _docling_converter/_docling_pages; counts conversions per document."""

    def __init__(self, monkeypatch, fail_docs=(), missing_pages=()):
        self.calls, self.fail_docs, self.missing = [], set(fail_docs), set(missing_pages)
        monkeypatch.setattr(readers, "_docling_converter", lambda opts: "converter")
        monkeypatch.setattr(readers, "_docling_pages", self.pages)

    def pages(self, converter, pdf, n):
        self.calls.append(Path(pdf).stem)
        if Path(pdf).stem in self.fail_docs:
            raise RuntimeError("layout model crashed")
        return [(None, "docling: page not converted") if (Path(pdf).stem, i) in self.missing
                else (f"## {Path(pdf).stem} page {i + 1}", None) for i in range(n)]


@pytest.fixture
def docs(tmp_path):
    return {"a": _pdf(tmp_path / "a.pdf", ["one", "two"]), "b": _pdf(tmp_path / "b.pdf", ["three"])}


def test_parses_caches_and_reads_back(tmp_path, monkeypatch, docs):
    fake = FakeDocling(monkeypatch)
    cfg = _cfg(tmp_path)
    pages = parse_with_docling(docs, cfg)
    assert [(p.ref.doc_id, p.ref.page_index, p.raw) for p in pages] == [
        ("a", 0, "## a page 1"), ("a", 1, "## a page 2"), ("b", 0, "## b page 1")]
    assert all(p.reader == "docling" and p.format == "markdown" and p.ok for p in pages)
    assert pages[0].model_revision == "docling-2.159.1"
    # Second run, and the offline path, read the cache: no conversions.
    again = parse_corpus(docs, cfg, client=None, from_cache=True)
    assert [p.raw for p in again] == [p.raw for p in pages] and fake.calls == ["a", "b"]
    stats = parse_stats(pages)
    assert stats["mean_output_tokens"] is None and stats["parse_failures"] == 0


def test_options_are_part_of_the_cache_key(tmp_path, monkeypatch, docs):
    FakeDocling(monkeypatch)
    parse_with_docling(docs, _cfg(tmp_path))
    with pytest.raises(MissingCacheError):
        parse_with_docling(docs, _cfg(tmp_path, table_mode="fast"), from_cache=True)
    with pytest.raises(MissingCacheError):
        parse_with_docling(docs, _cfg(tmp_path, version="9.9.9"), from_cache=True)
    _, key = docling_cache(_cfg(tmp_path))
    assert key == "docling|ocr=True|ocr_engine=rapidocr|tables=accurate"


def test_unpinned_version_refused(tmp_path, docs):
    with pytest.raises(ValueError, match="not pinned"):
        parse_with_docling(docs, _cfg(tmp_path, version=None))


def test_failures_are_not_cached_and_retried(tmp_path, monkeypatch, docs):
    fake = FakeDocling(monkeypatch, fail_docs={"b"}, missing_pages={("a", 1)})
    cfg = _cfg(tmp_path)
    pages = parse_with_docling(docs, cfg)
    assert [p.ok for p in pages] == [True, False, False]
    assert "layout model crashed" in pages[2].error and "not converted" in pages[1].error
    fake.fail_docs, fake.missing = set(), set()
    pages = parse_with_docling(docs, cfg)
    assert all(p.ok for p in pages)
    assert fake.calls == ["a", "b", "a", "b"]  # both documents had a missing page


@pytest.mark.skipif(os.environ.get("PATRAM_TEST_DOCLING") != "1",
                    reason="set PATRAM_TEST_DOCLING=1 to run real Docling (downloads its models)")
def test_real_docling(tmp_path):
    pdf = _pdf(tmp_path / "real.pdf", ["Total receipts 4.63 lakh crore", ""])
    pages = parse_with_docling({"real": pdf}, _cfg(tmp_path))
    assert [p.ok for p in pages] == [True, True]
    assert "4.63" in pages[0].raw and pages[1].raw.strip() == ""


def test_compact_tables_drops_padding_and_keeps_content():
    from patram_ref.readers import compact_tables

    md = "Some  text -----\n| Year   |   GDP |\n|--------|------:|\n| 2024   |  -8.2 |\n| a----b |       |"
    assert compact_tables(md) == "Some  text -----\n| Year | GDP |\n|---|---:|\n| 2024 | -8.2 |\n| a----b | |"
