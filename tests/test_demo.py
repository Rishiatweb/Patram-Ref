"""Demo logic with a fake Patram: uploads, answers, not found, Hindi. No Gradio needed."""

import argparse
import importlib.util
import sys
from pathlib import Path

import fitz
import pytest

from patram_ref.config import deep_merge, load_config
from patram_ref.patram import PatramClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo", ROOT / "app" / "demo.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["demo"] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cfg(tmp_path):
    return deep_merge(load_config(ROOT / "configs" / "final.yaml"), {
        "retrieve": {"method": "bm25"}, "parse": {"concurrency": 1, "dpi": 72},
        "paths": {"cache": str(tmp_path / "cache")}})


@pytest.fixture
def patram(monkeypatch):
    seen = {"pages": 0, "prompts": []}

    def chat(self, images, text, max_tokens=None):
        out = {"usage": {}, "latency_s": 0.01, "finish_reason": "stop"}
        if text.startswith("Parse this document"):
            seen["pages"] += 1
            body = "Total expenditure was 1234 crore." if images[0].size[0] == 300 else "Board members list."
            return {**out, "text": body}
        seen["prompts"].append(text)
        if "NOSOURCE" in text:
            return {**out, "text": "ANSWER: maybe\nSOURCES:"}
        if "LOOP" in text:
            return {**out, "text": "WORK: Croatia, Slovenia, Croatia, Slovenia,", "finish_reason": "length"}
        found = "expenditure" in text.split("Question:")[1]
        return {**out, "text": "ANSWER: 1234 crore\nSOURCES: S1" if found else "ANSWER: NOT FOUND\nSOURCES:"}

    monkeypatch.setattr(PatramClient, "chat", chat)
    return seen


def _pdf(path, widths=(300, 400), **save):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for w in widths:
        doc.new_page(width=w, height=400)
    doc.save(path, **save)
    return str(path)


def test_answer_shows_cited_page_and_evidence(demo, cfg, patram, tmp_path):
    seen = []
    lib = demo.load_library([_pdf(tmp_path / "My report.pdf")], cfg, 10, lambda d, t: seen.append((d, t)))
    assert seen == [(1, 2), (2, 2)] and not lib.failed
    a = demo.ask(lib, "What was the total expenditure?")
    assert a.found and a.text == "1234 crore" and a.note == ""
    assert [c for _, c in a.pages] == ["My report.pdf, page 1"] and "1234 crore" in a.evidence


def test_not_found_and_answer_without_source(demo, cfg, patram, tmp_path):
    lib = demo.load_library([_pdf(tmp_path / "r.pdf")], cfg, 10)
    a = demo.ask(lib, "Who is the auditor?")
    assert not a.found and a.text == demo.NOT_FOUND and a.pages == []
    assert "no source" in demo.ask(lib, "NOSOURCE?").note


def test_unfinished_answer_is_not_shown_as_an_answer(demo, cfg, patram, tmp_path):
    lib = demo.load_library([_pdf(tmp_path / "r.pdf")], cfg, 10)
    a = demo.ask(lib, "LOOP?")
    assert not a.found and a.text == demo.UNFINISHED and "Croatia" not in a.text and a.pages == []


def test_same_name_different_file_is_parsed_again(demo, cfg, patram, tmp_path):
    a = _pdf(tmp_path / "a" / "report.pdf")
    b = _pdf(tmp_path / "b" / "report.pdf", widths=(400,))
    lib = demo.load_library([a, b], cfg, 10)
    assert len(lib.names) == 2 and patram["pages"] == 3
    demo.load_library([a], cfg, 10)
    assert patram["pages"] == 3  # the same file comes from the cache


def test_hindi_question_and_answer_language(demo, cfg, patram, tmp_path):
    lib = demo.load_library([_pdf(tmp_path / "r.pdf")], cfg, 10)
    a = demo.ask(lib, "कुल व्यय कितना था?", "hi")
    assert "Hindi question" in a.note and "in Hindi" in patram["prompts"][-1]
    demo.ask(lib, "What was the total expenditure?", "en")
    assert "in English" in patram["prompts"][-1]


def test_problem_uploads_are_refused_before_any_call(demo, cfg, patram, tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    locked = _pdf(tmp_path / "locked.pdf", encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    for files, limit, msg in (([], 10, "at least one"), ([str(broken)], 10, "could not be opened"),
                              ([locked], 10, "password"), ([_pdf(tmp_path / "r.pdf")], 1, "limit is 1")):
        with pytest.raises(demo.UserError, match=msg):
            demo.load_library(files, cfg, limit)
    assert patram["pages"] == 0
    with pytest.raises(demo.UserError, match="Read your documents"):
        demo.ask(None, "x")


def test_page_builds(demo, cfg):
    pytest.importorskip("gradio")
    assert demo.build_ui(cfg, 10) is not None


def test_uploads_stay_out_of_the_published_cache(demo, monkeypatch):
    monkeypatch.setattr(demo, "env_value", lambda name: None)
    args = {"config": str(ROOT / "configs" / "final.yaml"), "endpoint": None, "retriever": "bm25"}
    cache = Path(demo.make_config(argparse.Namespace(**args, set=None))["paths"]["cache"])
    published = [ROOT / "data" / "cache" / top for top in ("patram", "answers", "docling", "judge")]
    assert cache == ROOT / "data" / "cache" / "demo" and not any(cache.is_relative_to(p) for p in published)
    assert demo.make_config(argparse.Namespace(**args, set=["paths.cache=x"]))["paths"]["cache"] == "x"
