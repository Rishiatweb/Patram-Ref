import pytest

from patram_ref.answer import build_prompt
from patram_ref.patram import parse_answer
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
