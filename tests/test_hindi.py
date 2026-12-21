import json

import pytest

from patram_ref.benchmarks.hindi import add_hindi
from patram_ref.records import PageRef, Question


def _q(qid, text="What is the total?", split="test"):
    return Question(qid=qid, question=text, answers=["42"], answerable=True,
                    evidence=[PageRef("doc", 3)], doc_ids=["doc"], category="table",
                    split=split, source="mmlongbench")


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _row(qid, en="What is the total?", hi="कुल कितना है?", split="test", source="mmlongbench"):
    return {"qid": qid, "source": source, "split": split, "category": "table", "question_en": en,
            "question": hi, "meta": {"translation": {"method": "llm"}}}


def test_adds_hindi_copy_with_shared_pair(tmp_path):
    f = tmp_path / "hi.jsonl"
    _write(f, [_row("mmlb-1"), _row("mpdocvqa-9", source="mp_docvqa")])
    out = add_hindi([_q("mmlb-1"), _q("mmlb-2")], "mmlongbench", f)
    assert [q.qid for q in out] == ["mmlb-1", "mmlb-1-hi", "mmlb-2"]
    en, hi, other = out
    assert en.pair_id == hi.pair_id == "p-mmlb-1" and other.pair_id is None
    assert hi.lang == "hi" and hi.question == "कुल कितना है?"
    assert (hi.answers, hi.evidence, hi.split, hi.category) == (en.answers, en.evidence, en.split, en.category)
    assert hi.meta["translation"] == {"method": "llm"} and "translation" not in en.meta


def test_changed_english_text_is_an_error(tmp_path):
    f = tmp_path / "hi.jsonl"
    _write(f, [_row("mmlb-1", en="An older wording?")])
    with pytest.raises(ValueError, match="different version"):
        add_hindi([_q("mmlb-1")], "mmlongbench", f)


def test_row_without_question_is_an_error(tmp_path):
    f = tmp_path / "hi.jsonl"
    _write(f, [_row("mmlb-7")])
    with pytest.raises(ValueError, match="match no"):
        add_hindi([_q("mmlb-1")], "mmlongbench", f)


def test_untranslated_rows_and_missing_file_are_ignored(tmp_path):
    f = tmp_path / "hi.jsonl"
    _write(f, [_row("mmlb-1", hi="")])
    assert [q.qid for q in add_hindi([_q("mmlb-1")], "mmlongbench", f)] == ["mmlb-1"]
    assert [q.qid for q in add_hindi([_q("mmlb-1")], "mmlongbench", tmp_path / "none.jsonl")] == ["mmlb-1"]
