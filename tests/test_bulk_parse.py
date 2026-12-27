"""Concurrent parsing: order, caching of failures, truncation, client retries."""

import json
import sys
import threading
from pathlib import Path

import fitz
import pytest
import requests

from patram_ref.config import deep_merge, load_config
from patram_ref.patram import PatramClient
from patram_ref.readers import parse_stats, parse_with_patram

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = [300, 320, 340, 360, 380, 400, 420, 440, 460, 480]  # page width identifies the page


def _pdf(path: Path) -> Path:
    doc = fitz.open()
    for w in WIDTHS:
        doc.new_page(width=w, height=400)
    doc.save(path)
    return path


def _use(monkeypatch, fake):
    monkeypatch.setattr(PatramClient, "chat", lambda self, *a, **k: fake(self, *a, **k))


def _cfg(tmp_path, **parse):
    return deep_merge(load_config(ROOT / "configs/base.yaml"), {
        "parse": {"concurrency": 4, "dpi": 72, **parse}, "paths": {"cache": str(tmp_path / "cache")},
    })


class Fake:
    def __init__(self, fail_pages=(), long_pages=()):
        self.fail_pages, self.long_pages = set(fail_pages), set(long_pages)
        self.calls, self.lock = 0, threading.Lock()

    def __call__(self, client, images, text, max_tokens=None):
        with self.lock:
            self.calls += 1
        page = WIDTHS.index(images[0].size[0])
        if page in self.fail_pages:
            raise requests.HTTPError("400 Client Error")
        return {"text": f"page {page}", "usage": {"completion_tokens": 5, "prompt_tokens": 900},
                "finish_reason": "length" if page in self.long_pages else "stop", "latency_s": 0.01, "attempts": 1}


def test_concurrent_parse_keeps_order_and_caches(tmp_path, monkeypatch):
    fake = Fake(long_pages={7})
    _use(monkeypatch, fake)
    cfg = _cfg(tmp_path)
    docs = {"d": _pdf(tmp_path / "d.pdf")}
    pages = parse_with_patram(docs, cfg, PatramClient(cfg["model"]))
    assert [p.raw for p in pages] == [f"page {i}" for i in range(10)]
    assert [p.ref.page_index for p in pages] == list(range(10))
    stats = parse_stats(pages)
    assert stats["parse_failures"] == 0 and stats["truncated"] == 1 and stats["mean_prompt_tokens"] == 900
    calls = fake.calls
    again = parse_with_patram(docs, cfg, PatramClient(cfg["model"]))
    assert fake.calls == calls and [p.raw for p in again] == [p.raw for p in pages]


def test_failures_are_reported_not_cached(tmp_path, monkeypatch):
    _use(monkeypatch, Fake(fail_pages={2, 5}))
    cfg = _cfg(tmp_path)
    docs = {"d": _pdf(tmp_path / "d.pdf")}
    seen = []
    pages = parse_with_patram(docs, cfg, PatramClient(cfg["model"]), on_page=seen.append)
    assert [p.ref.page_index for p in pages if not p.ok] == [2, 5] and len(seen) == 10
    fake = Fake()
    _use(monkeypatch, fake)
    pages = parse_with_patram(docs, cfg, PatramClient(cfg["model"]))
    assert all(p.ok for p in pages) and fake.calls == 2  # only the two failed pages


def test_render_failure_fails_one_page_only(tmp_path, monkeypatch):
    from patram_ref import readers

    real = readers.render_page

    def render(pdf, i, dpi):
        if i == 6:
            raise MemoryError
        return real(pdf, i, dpi)

    monkeypatch.setattr(readers, "render_page", render)
    _use(monkeypatch, Fake())
    cfg = _cfg(tmp_path)
    pages = parse_with_patram({"d": _pdf(tmp_path / "d.pdf")}, cfg, PatramClient(cfg["model"]))
    assert [p.ref.page_index for p in pages if not p.ok] == [6]
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 9


def test_client_retries_transient_errors(monkeypatch):
    attempts = []

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}

    def post(*a, **k):
        attempts.append(1)
        if len(attempts) < 3:
            raise requests.ConnectionError("server restarting")
        return Resp()

    monkeypatch.setattr(requests, "post", post)
    client = PatramClient({"id": "m", "server_url": "http://x/v1", "retries": 3, "retry_backoff_s": 0})
    r = client.chat([], "hi")
    assert r["text"] == "ok" and r["attempts"] == 3

    attempts.clear()
    client = PatramClient({"id": "m", "server_url": "http://x/v1", "retries": 1, "retry_backoff_s": 0})
    with pytest.raises(requests.ConnectionError):
        client.chat([], "hi")
    assert len(attempts) == 2


def _load_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("bulk_parse", ROOT / "scripts" / "bulk_parse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bulk_parse_script_writes_reports(tmp_path, monkeypatch):
    bp = _load_script()
    pdf = _pdf(tmp_path / "d.pdf")
    monkeypatch.setattr(bp, "OUT", tmp_path / "parse")
    monkeypatch.setattr(bp, "job_docs", lambda cfg, job, max_docs, only=None: ({"d": pdf}, {"d": "custom/dev"}))
    monkeypatch.setattr(bp, "server_info", lambda m: {"models": [m["served_name"]]})
    monkeypatch.setattr(bp, "collect", lambda cfg: {"stub": True})
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        f"extends: {(ROOT / 'configs' / 'base.yaml').as_posix()}\n"
        f"parse: {{dpi: 72, concurrency: 3}}\n"
        f"paths: {{cache: '{(tmp_path / 'cache').as_posix()}'}}\n"
        "jobs:\n  - {name: e1, sets: [], formats: [markdown, json]}\n", encoding="utf-8")

    _use(monkeypatch, Fake(fail_pages={4}))
    monkeypatch.setattr(sys, "argv", ["bulk_parse.py", "--plan", str(plan)])
    assert bp.main() == 2  # one page failed
    rep = json.loads((tmp_path / "parse" / "e1" / "json" / "report.json").read_text(encoding="utf-8"))
    assert rep["stats"]["parse_failures"] == 1 and rep["failed"][0]["page_index"] == 4
    assert rep["stats"]["json_invalid"] == 9 and rep["by_set"]["custom/dev"]["pages"] == 10

    _use(monkeypatch, Fake())
    assert bp.main() == 0  # the re-run parses only the failed page
    rep = json.loads((tmp_path / "parse" / "e1" / "markdown" / "report.json").read_text(encoding="utf-8"))
    assert rep["pages_cached_before"] == 9 and rep["pages_parsed_now"] == 1


def test_set_filter_and_report_name(tmp_path, monkeypatch):
    bp = _load_script()
    sets = {"custom/test": {"c": Path("c.pdf")}, "mmlongbench/test": {"m1": Path("m1.pdf"), "m2": Path("m2.pdf")}}
    monkeypatch.setattr(bp, "set_docs", lambda cfg, s: sets[f"{s['benchmark']}/{s['split']}"])
    job = {"sets": [{"benchmark": "custom", "split": "test"}, {"benchmark": "mmlongbench", "split": "test"}]}
    docs, set_of = bp.job_docs({}, job, None, ["mmlongbench/test"])
    assert sorted(docs) == ["m1", "m2"] and set(set_of.values()) == {"mmlongbench/test"}
    assert sorted(bp.job_docs({}, job, 1)[0]) == ["c", "m1"]

    pdf = _pdf(tmp_path / "d.pdf")
    monkeypatch.setattr(bp, "OUT", tmp_path / "parse")
    monkeypatch.setattr(bp, "job_docs", lambda cfg, job, max_docs, only=None: ({"d": pdf}, {"d": "custom/test"}))
    monkeypatch.setattr(bp, "server_info", lambda m: {"models": [m["served_name"]]})
    monkeypatch.setattr(bp, "collect", lambda cfg: {"stub": True})
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        f"extends: {(ROOT / 'configs' / 'base.yaml').as_posix()}\n"
        f"parse: {{dpi: 72, concurrency: 2}}\n"
        f"paths: {{cache: '{(tmp_path / 'cache').as_posix()}'}}\n"
        "jobs:\n  - {name: markdown, sets: [{benchmark: custom, split: test}], formats: [markdown]}\n",
        encoding="utf-8")
    _use(monkeypatch, Fake())
    monkeypatch.setattr(sys, "argv", ["bulk_parse.py", "--plan", str(plan), "--set", "custom/test"])
    assert bp.main() == 0
    assert (tmp_path / "parse" / "markdown" / "markdown" / "report-custom-test.json").exists()
    monkeypatch.setattr(sys, "argv", ["bulk_parse.py", "--plan", str(plan), "--set", "custom/dev"])
    with pytest.raises(SystemExit, match="unknown set"):
        bp.main()


def test_one_command_runs_several_jobs_with_each_report_named_by_its_own_sets(tmp_path, monkeypatch):
    bp = _load_script()
    pdf = _pdf(tmp_path / "d.pdf")
    monkeypatch.setattr(bp, "OUT", tmp_path / "parse")
    monkeypatch.setattr(bp, "set_docs", lambda cfg, s: {f"{s['benchmark']}-{s['split']}": pdf})
    monkeypatch.setattr(bp, "server_info", lambda m: {"models": [m["served_name"]]})
    monkeypatch.setattr(bp, "collect", lambda cfg: {"stub": True})
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        f"extends: {(ROOT / 'configs' / 'base.yaml').as_posix()}\n"
        f"parse: {{dpi: 72, concurrency: 2}}\n"
        f"paths: {{cache: '{(tmp_path / 'cache').as_posix()}'}}\n"
        "jobs:\n"
        "  - {name: e1, sets: [{benchmark: custom, split: dev}], formats: [markdown]}\n"
        "  - {name: markdown, sets: [{benchmark: custom, split: test}, {benchmark: mmlongbench, split: test}],"
        " formats: [markdown]}\n",
        encoding="utf-8")
    _use(monkeypatch, Fake())
    monkeypatch.setattr(sys, "argv", ["bulk_parse.py", "--plan", str(plan), "--job", "e1", "--job", "markdown",
                                      "--set", "custom/dev", "--set", "custom/test", "--max-hours", "1"])
    assert bp.main() == 0
    e1 = json.loads((tmp_path / "parse" / "e1" / "markdown" / "report-custom-dev.json").read_text(encoding="utf-8"))
    md = json.loads((tmp_path / "parse" / "markdown" / "markdown" / "report-custom-test.json").read_text(encoding="utf-8"))
    assert e1["sets"] == ["custom/dev"] and md["sets"] == ["custom/test"]
    assert md["docs_done"] == 1 and md["docs_left"] == 0


def test_max_hours_stops_between_documents_and_reports(tmp_path, monkeypatch):
    bp = _load_script()
    pdfs = {"a": _pdf(tmp_path / "a.pdf"), "b": _pdf(tmp_path / "b.pdf")}
    clock = [0.0]
    real_parse = bp.parse_with_patram

    calls = []

    def parse_then_jump(docs, cfg, client):  # the first document "takes" two hours
        out = real_parse(docs, cfg, client)
        calls.append(list(docs))
        if len(calls) == 1:
            clock[0] += 7200
        return out

    monkeypatch.setattr(bp.time, "time", lambda: clock[0])
    monkeypatch.setattr(bp, "parse_with_patram", parse_then_jump)
    monkeypatch.setattr(bp, "OUT", tmp_path / "parse")
    monkeypatch.setattr(bp, "job_docs", lambda cfg, job, max_docs, only=None: (pdfs, {"a": "custom/dev", "b": "custom/dev"}))
    monkeypatch.setattr(bp, "server_info", lambda m: {"models": [m["served_name"]]})
    monkeypatch.setattr(bp, "collect", lambda cfg: {"stub": True})
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        f"extends: {(ROOT / 'configs' / 'base.yaml').as_posix()}\n"
        f"parse: {{dpi: 72, concurrency: 2}}\n"
        f"paths: {{cache: '{(tmp_path / 'cache').as_posix()}'}}\n"
        "jobs:\n  - {name: e1, sets: [], formats: [markdown]}\n", encoding="utf-8")
    _use(monkeypatch, Fake())
    monkeypatch.setattr(sys, "argv", ["bulk_parse.py", "--plan", str(plan), "--max-hours", "1"])
    assert bp.main() == 3  # documents left
    rep = json.loads((tmp_path / "parse" / "e1" / "markdown" / "report.json").read_text(encoding="utf-8"))
    assert rep["docs_done"] == 1 and rep["docs_left"] == 1 and rep["stats"]["pages"] == 10
    assert rep["pages_parsed_now"] == 10 and rep["pages_per_hour"] == 5.0

    assert bp.main() == 0  # the next session finishes: a is cached, b is parsed
    rep = json.loads((tmp_path / "parse" / "e1" / "markdown" / "report.json").read_text(encoding="utf-8"))
    assert rep["docs_left"] == 0 and rep["pages_cached_before"] == 10 and rep["pages_parsed_now"] == 10
    assert calls == [["a"], ["a"], ["b"]]


def test_cache_archive_is_deterministic_and_checked(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("cache_archive", ROOT / "scripts" / "cache_archive.py")
    ca = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ca)
    cache, dist = tmp_path / "cache", tmp_path / "dist"
    monkeypatch.setattr(ca, "CACHE", cache)
    monkeypatch.setattr(ca, "DIST", dist)
    monkeypatch.setattr(ca, "revision", lambda: "abcdef1234")
    for i in range(3):
        f = cache / "patram" / "abcdef1234" / "markdown" / f"{i}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"page": i}), encoding="utf-8")
    vector = cache / "embeddings" / "queries" / "q.npy"
    vector.parent.mkdir(parents=True)
    vector.write_bytes(b"vector")
    ca.pack()
    ca.pack_embeddings()
    archive = dist / "patram-cache-abcdef12.tar.gz"
    first = archive.read_bytes()
    ca.pack()
    assert archive.read_bytes() == first  # same cache, same bytes

    import shutil
    shutil.rmtree(cache)
    ca.unpack(archive)
    assert json.loads((cache / "patram/abcdef1234/markdown/2.json").read_text(encoding="utf-8")) == {"page": 2}
    assert not vector.exists()  # search vectors are in their own archive
    ca.unpack(dist / "patram-embeddings.tar.gz")
    assert vector.read_bytes() == b"vector"

    archive.write_bytes(first[:-10] + b"0" * 10)
    with pytest.raises(SystemExit, match="SHA-256"):
        ca.unpack(archive)
