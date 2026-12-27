from patram_ref.eval.report import paired_table


def _rows(suffix, scores):
    return [{"qid": f"q{i}{suffix}", "pair_id": f"p-q{i}", "anls": s} for i, s in enumerate(scores)]


def test_paired_table_matches_translated_questions_by_pair_id():
    table = paired_table({"english": _rows("", [1.0, 1.0]), "hindi": _rows("-hi", [0.5, 0.0])}, "english")
    assert "-0.750" in table and "n=2" in table


def test_paired_table_matches_by_question_id_first():
    rows = [{"qid": "a", "pair_id": None, "anls": 1.0}, {"qid": "b", "pair_id": None, "anls": 0.0}]
    table = paired_table({"x": rows, "y": list(reversed(rows))}, "x")
    assert "+0.000" in table and "n=2" in table
