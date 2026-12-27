import pytest

from patram_ref.answer import answer_question, build_prompt
from patram_ref.cache import AnswerCache
from patram_ref.patram import is_unfinished, parse_answer
from patram_ref.records import Chunk, PageRef, RetrievedChunk
from patram_ref.retrieve import BM25Index, Retriever, pack_budget, rrf


def test_rrf_prefers_items_ranked_high_in_both():
    fused = rrf([[1, 2, 3], [2, 1, 4]], k=60)
    assert {fused[0][0], fused[1][0]} == {1, 2}
    assert fused[-1][0] in (3, 4)


def test_bm25_finds_matching_text():
    idx = BM25Index(["revenue by segment table", "outlook for next year", "board of directors"])
    s = idx.scores("segment revenue")
    assert s.argmax() == 0


def test_pack_budget_skips_oversize_and_keeps_order():
    def rc(i, n):
        return RetrievedChunk(Chunk(f"c{i}", "x" * n, [PageRef("d", i)]), 1.0, i)

    packed = pack_budget([rc(0, 40), rc(1, 4000), rc(2, 40)], budget_tokens=30)
    assert [p.chunk.chunk_id for p in packed] == ["c0", "c2"]


def test_parse_answer_formats():
    assert parse_answer("ANSWER: ₹ 5 crore\nSOURCES: S2, S1, S2") == ("₹ 5 crore", [2, 1])
    assert parse_answer("ANSWER: NOT FOUND\nSOURCES:") == (None, [])
    assert parse_answer("ANSWER: Not found.\nSOURCES: S1") == (None, [])


def test_reasoning_prompt_keeps_the_answer_format():
    ref = PageRef("d", 0)
    packed = [RetrievedChunk(Chunk("c", "Ten units.", [ref]), 1.0, 0)]
    prompt = build_prompt("How many?", packed, [], {"reasoning": True})
    assert "WORK:" in prompt and "NOT FOUND" in prompt and "WORK:" not in build_prompt("How many?", packed, [], {})
    assert parse_answer("WORK: 3 + 4 = 7\nthe table lists both\nANSWER: 7\nSOURCES: S1, S2") == ("7", [1, 2])
    assert parse_answer("WORK: no such row\nANSWER: NOT FOUND\nSOURCES: S1") == (None, [])
    with pytest.raises(ValueError, match="forced"):
        build_prompt("How many?", packed, [], {"reasoning": True, "abstain": False})


def test_search_with_no_text_finds_nothing():
    r = Retriever([], {"method": "hybrid", "dense_model": "unused"})
    assert r.search("total?") == [] and r.search("total?", doc_ids=["d"]) == []


def test_unfinished_answers_are_recognised():
    assert is_unfinished("WORK: Croatia, Slovenia, Croatia,")
    assert not is_unfinished("WORK: 3 + 4\nANSWER: 7\nSOURCES: S1")
    assert not is_unfinished("WORK: no such row\nANSWER: NOT FOUND\nSOURCES:")
    assert not is_unfinished("7")  # the prompt without steps


class _Client:
    revision, max_new_tokens = "r", 8192

    def __init__(self):
        self.limits = []

    def chat(self, images, prompt, max_tokens=None):
        self.limits.append(max_tokens)
        return {"text": f"ANSWER: {max_tokens}\nSOURCES: S1", "usage": {}, "latency_s": 0.0}


def _ask(client, cache, limit):
    cfg = {"use_page_images": False, "context_budget_tokens": 100, "max_answer_tokens": limit}
    rc = [RetrievedChunk(Chunk("c", "Ten units.", [PageRef("d", 0)]), 1.0, 0)]
    return answer_question("q", "How many?", rc, client, cfg, lambda ref: None, cache).answer


def test_cached_answers_are_kept_apart_by_answer_limit(tmp_path):
    client, cache = _Client(), AnswerCache(tmp_path, "r")
    assert [_ask(client, cache, n) for n in (512, 1024, 512, 1024)] == ["512", "1024", "512", "1024"]
    assert client.limits == [512, 1024]


def test_cached_answers_without_a_recorded_limit_are_still_used(tmp_path):
    import json

    client, cache = _Client(), AnswerCache(tmp_path, "r")
    _ask(client, cache, 512)
    f = next(tmp_path.rglob("*.json"))
    f.write_text(json.dumps({"text": "ANSWER: old\nSOURCES:", "usage": {}, "latency_s": 0.0}), encoding="utf-8")
    assert _ask(client, cache, 1024) == "old" and client.limits == [512]


def test_cached_vectors_need_no_model(tmp_path, monkeypatch):
    from patram_ref import retrieve

    calls = []

    class Model:
        def encode(self, texts, **kwargs):
            calls.append(texts)
            return {"dense_vecs": [[1.0, 0.0] if "tax" in t else [0.0, 1.0] for t in texts]}

    chunks = [Chunk(f"c{i}", t, [PageRef("d", i)]) for i, t in enumerate(["board members", "tax receipts"])]
    cfg = {"method": "dense", "dense_model": "m"}
    monkeypatch.setattr(retrieve, "_embedder", lambda name: Model())
    first = [r.chunk.chunk_id for r in Retriever(chunks, cfg, tmp_path).search("tax?")]
    assert first == ["c1", "c0"] and len(calls) == 2

    def no_model(name):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(retrieve, "_embedder", no_model)
    assert [r.chunk.chunk_id for r in Retriever(chunks, cfg, tmp_path).search("tax?")] == first
    with pytest.raises(AssertionError, match="loaded"):
        Retriever(chunks, cfg, tmp_path).search("another question")


def test_own_documents_stay_out_of_the_published_cache():
    import argparse

    from patram_ref import cli

    args = argparse.Namespace(config=cli.DEFAULT_CONFIG, set=None)
    assert cli._cfg(args)["paths"]["cache"] == "data/cache/own"
    args.set = ["paths.cache=x"]
    assert cli._cfg(args)["paths"]["cache"] == "x"
