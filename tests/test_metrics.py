from patram_ref.eval import metrics as M


def test_anls_exact_and_threshold():
    assert M.anls("Paris", ["paris"]) == 1.0
    assert M.anls("Pari", ["paris"]) > 0.5
    assert M.anls("London", ["paris"]) == 0.0
    assert M.anls(None, ["paris"]) == 0.0


def test_exact_match_normalizes():
    assert M.exact_match("1,234 Crore.", ["1234 crore"]) == 1.0
    assert M.exact_match("1235 crore", ["1234 crore"]) == 0.0


def test_evidence_recall_and_complete():
    pages = [("a", 3), ("a", 1), ("b", 0)]
    gold = [("a", 1), ("b", 0)]
    assert M.evidence_recall_at_k(pages, gold, 1) == 0.0
    assert M.evidence_recall_at_k(pages, gold, 2) == 0.5
    assert M.complete_evidence_at_k(pages, gold, 2) == 0.0
    assert M.complete_evidence_at_k(pages, gold, 3) == 1.0
    assert M.evidence_recall_at_k(pages, [], 3) is None


def test_ranked_pages_dedupes_in_order():
    retrieved = [
        {"refs": [{"doc_id": "a", "page_index": 2}]},
        {"refs": [{"doc_id": "a", "page_index": 2}]},
        {"refs": [{"doc_id": "b", "page_index": 0}]},
    ]
    assert M.ranked_pages(retrieved) == [("a", 2), ("b", 0)]


def test_abstention_outcomes_separate_retrieval_miss():
    assert M.abstention_outcome(False, True, None) == "correct_abstain"
    assert M.abstention_outcome(False, False, None) == "false_answer"
    assert M.abstention_outcome(True, True, False) == "retrieval_miss"
    assert M.abstention_outcome(True, True, True) == "false_abstain"
    assert M.abstention_outcome(True, False, True) == "answered"
    s = M.abstention_summary(["correct_abstain", "false_answer", "retrieval_miss", "answered"])
    assert s["abstain_precision"] == 0.5
    assert s["abstain_recall"] == 0.5
    assert s["false_answer_rate"] == 0.5


def test_bootstrap_is_deterministic_and_brackets_mean():
    vals = [0, 1, 1, 0, 1, 1, 1, 0]
    m, lo, hi = M.bootstrap_ci(vals, n=500, seed=1)
    assert lo <= m <= hi
    assert M.bootstrap_ci(vals, n=500, seed=1) == (m, lo, hi)


def test_paired_bootstrap_detects_clear_gain():
    a = [0.0] * 50
    b = [1.0] * 40 + [0.0] * 10
    r = M.paired_bootstrap(a, b, n=500, seed=0)
    assert r["diff"] == 0.8 and r["lo"] > 0 and r["p"] < 0.01


def test_any_mode_treats_gold_pages_as_alternatives():
    pages = [("b", 7), ("a", 1)]
    gold = [("a", 1), ("c", 2)]
    assert M.evidence_recall_at_k(pages, gold, 2) == 0.5
    assert M.evidence_recall_at_k(pages, gold, 2, mode="any") == 1.0
    assert M.evidence_recall_at_k(pages, gold, 1, mode="any") == 0.0
    assert M.complete_evidence_at_k(pages, gold, 2, mode="any") == 1.0
    assert M.citation_page_scores([("a", 1)], gold, mode="any")["citation_recall"] == 1.0
    assert M.citation_page_scores([("a", 1)], gold)["citation_recall"] == 0.5
