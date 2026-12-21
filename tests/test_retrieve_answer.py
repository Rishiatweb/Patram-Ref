from patram_ref.patram import parse_answer
from patram_ref.records import Chunk, PageRef, RetrievedChunk
from patram_ref.retrieve import BM25Index, pack_budget, rrf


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
