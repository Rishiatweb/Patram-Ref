"""Query translation: committed cache, offline use, cost record. The model is faked."""

import importlib.util
import json
from pathlib import Path

import pytest

from patram_ref import translate as T
from patram_ref.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")


@pytest.fixture
def fake(monkeypatch):
    seen = []

    def generate(self, texts, src_lang):
        seen.append(list(texts))
        return [f"EN({t})" for t in texts]

    monkeypatch.setattr(T.Translator, "_generate", generate)
    monkeypatch.setattr(T.Translator, "_load", lambda self: None)
    T._TRANSLATORS.clear()
    return seen


def test_translations_are_stored_and_reused_offline(tmp_path, fake):
    tr = T.Translator(CFG["translate"], tmp_path)
    out = tr.translate_batch(["क", "ख", "क"], "hi")
    assert [o["text"] for o in out] == ["EN(क)", "EN(ख)", "EN(क)"]
    assert fake == [["क", "ख"]]  # one model call, each distinct text once
    assert tr.path.name == "indictrans2-indic-en-1B@ac3daf0e.jsonl"
    lines = [json.loads(x) for x in tr.path.read_text(encoding="utf-8").splitlines()]
    assert [x["src"] for x in lines] == ["क", "ख"] and all(x["num_beams"] == 5 for x in lines)

    off = T.Translator(CFG["translate"], tmp_path, offline=True)
    r = off.translate("ख", "hi")
    assert r["text"] == "EN(ख)" and r["cached"] and r["latency_s"] >= 0
    with pytest.raises(T.MissingTranslationError, match="translate_queries.py"):
        off.translate("ग", "hi")


def test_decoding_settings_are_part_of_the_key(tmp_path, fake):
    T.Translator(CFG["translate"], tmp_path).translate("क", "hi")
    greedy = T.Translator({**CFG["translate"], "num_beams": 1}, tmp_path, offline=True)
    assert greedy.get("क", "hi") is None


def test_unpinned_revision_refused(tmp_path):
    with pytest.raises(ValueError, match="not pinned"):
        T.Translator({**CFG["translate"], "revision": None}, tmp_path)


def test_translate_query(tmp_path, fake):
    cfg = {**CFG, "paths": {**CFG["paths"], "translations": str(tmp_path)}}
    assert T.translate_query("What?", "en", "indictrans2", cfg) == ("What?", {})
    assert T.translate_query("क्या?", "hi", None, cfg) == ("क्या?", {})
    text, cost = T.translate_query("क्या?", "hi", "indictrans2", cfg)
    assert text == "EN(क्या?)" and cost["translation"] == "indictrans2" and cost["translation_cached"] is False
    text, cost = T.translate_query("क्या?", "hi", "indictrans2", cfg, offline=True)
    assert text == "EN(क्या?)" and cost["translation_cached"] is True
    with pytest.raises(ValueError, match="unknown"):
        T.translate_query("क्या?", "hi", "google", cfg)


def test_script_covers_every_hindi_question():
    spec = importlib.util.spec_from_file_location("translate_queries", ROOT / "scripts" / "translate_queries.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    qs = mod.hindi_questions()
    assert len(qs) == 153 and len({q["qid"] for q in qs}) == 153
    assert all(q["hi"] and q["en"] and q["hi"] != q["en"] for q in qs)


def test_load_time_is_not_counted_in_query_latency(tmp_path, fake, monkeypatch):
    import time

    monkeypatch.setattr(T.Translator, "_load", lambda self: time.sleep(0.3))
    tr = T.Translator(CFG["translate"], tmp_path)
    assert tr.translate_batch(["क"], "hi")[0]["latency_s"] < 0.2
