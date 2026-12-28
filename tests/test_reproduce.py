import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_result_sets_filter(tmp_path):
    for name in ("final_custom/final", "e5_hindi/english"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "scores.jsonl").write_text("{}", encoding="utf-8")
    m = _mod()
    assert len(m.result_sets(tmp_path, [])) == 2
    assert [d.name for d in m.result_sets(tmp_path, ["final_"])] == ["final"]


def test_differences():
    m = _mod()
    base = {"qid": "a", "answer": "1", "anls": 1.0}
    assert m.differences([base], {"a": dict(base)}) == []
    assert m.differences([{**base, "anls": 0.5}], {"a": base}) == ["a"]
    assert m.differences([base], {"a": base, "b": base}) == ["b"]  # a missing question is a difference
    judged = {**base, "judge_method": "llm", "judge_correct": 1.0}
    assert m.differences([base], {"a": judged}) == ["a"]  # judged scores are compared when committed
