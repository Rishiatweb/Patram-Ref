"""Judge: the number rule, model verdict caching, scoring rows, agreement report."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from patram_ref.config import deep_merge, load_config
from patram_ref.eval import judge as J
from patram_ref.records import PageRef, Prediction, Question

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("pred, golds, expected", [
    # exact after normalization
    ("₹53,47,315 crore", ["₹53,47,315 crore", "5347315"], "correct"),
    ("4.3%", ["4.3%", "4.3 per cent"], "correct"),
    ("43", ["4.3%"], "incorrect"),                        # normalizer drops the point; numbers do not match
    # number rule: scale words, Indian grouping, rounding, precision
    ("Rs 53.47 lakh crore", ["₹53,47,315 crore"], None),  # 4 significant figures: a rounding, to the model
    ("₹53 lakh crore", ["₹53,47,315 crore"], "incorrect"),  # too coarse
    ("₹5,34,731 crore", ["₹53,47,315 crore"], "incorrect"),  # wrong number
    ("₹74,000 crore", ["₹0.74 lakh crore"], None),
    ("8%", ["8.05 per cent", "8.05%"], "incorrect"),
    ("8.05 percent", ["8.05 per cent"], None),
    ("1,215 million tonnes", ["1215.0 million tonnes"], None),
    ("USD 701.4 bn", ["USD 701.4 billion"], None),
    ("It is ५", ["five", "5"], None),                     # Devanagari digit
    ("five hubs", ["5"], None),                           # number word
    ("It fell by 1.0 percentage point", ["-1.0 percentage point"], None),  # sign left to the model
    ("Copper", ["Copper, 32%", "Copper"], "correct"),
    ("Copper, at 30%", ["Copper, 32%"], "incorrect"),
    ("Infrastructure Risk Guarantee Fund (IRGF)", ["Infrastructure Risk Guarantee Fund"], None),
    ("₹53,47,315 crore and 24 paise", ["₹53,47,315 crore; 24 paise"], None),
    # written forms: "Rs." and "Rs" right before the digits, hyphenated and plural scales, "cr"
    ("Rs.53.47 lakh-crore", ["₹53,47,315 crore"], None),
    ("Rs53,47,315 cr", ["₹53,47,315 crore"], None),
    ("₹53,47,315 crores in FY27", ["₹53,47,315 crore"], None),
    ("₹2,18,613 crore credits", ["₹2,18,613 crore"], None),
    ("₹53,47,315 crore", ["₹53,47,315 crore; 24 paise"], "incorrect"),  # second part missing
])
def test_rule(pred, golds, expected):
    assert J.rule_verdict(pred, golds)[0] == expected


class FakeClient:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def chat(self, images, text, max_tokens=None):
        assert images == []
        self.prompts.append(text)
        return {"text": self.replies.pop(0), "usage": {}, "latency_s": 0.0}


def _cfg(tmp_path):
    return deep_merge(load_config(ROOT / "configs/base.yaml"), {"paths": {"cache": str(tmp_path / "cache")}})


def test_model_verdicts_are_cached_and_offline_reads_them(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeClient(['{"verdict": "correct", "reason": "same value"}'])
    j = J.Judge(cfg, client=fake)
    a = j.answer("Total?", ["₹53,47,315 crore"], "Rs 53.47 lakh crore")
    assert a == {"verdict": "correct", "method": "llm", "reason": "same value"} and j.calls == 1
    assert "Rs 53.47 lakh crore" in fake.prompts[0] and "₹53,47,315 crore" in fake.prompts[0]
    off = J.Judge(cfg, offline=True)
    assert off.answer("Total?", ["₹53,47,315 crore"], "Rs 53.47 lakh crore")["verdict"] == "correct"
    with pytest.raises(J.MissingJudgeError):
        off.answer("Other?", ["₹53,47,315 crore"], "Rs 53.47 lakh crore")
    # Rules and abstentions never call the model.
    assert off.answer("Total?", ["5347315"], "5347315")["method"] == "rule:exact"
    assert off.answer("Total?", ["5347315"], None)["method"] == "rule:abstained"


def test_unparseable_reply_is_not_cached(tmp_path):
    cfg = _cfg(tmp_path)
    j = J.Judge(cfg, client=FakeClient(["I think it is right", '```json\n{"verdict": "incorrect"}\n```']))
    assert j.answer("Q?", ["4.63%"], "4.63 per cent (2024-25)")["verdict"] is None
    assert j.answer("Q?", ["4.63%"], "4.63 per cent (2024-25)")["verdict"] == "incorrect"
    assert j.calls == 2


def test_unpinned_judge_refused(tmp_path):
    cfg = deep_merge(_cfg(tmp_path), {"judge": {"revision": None}})
    with pytest.raises(ValueError, match="not pinned"):
        J.Judge(cfg)


def _q(qid, lang="en", answerable=True, pair="p1"):
    return Question(qid, "प्रश्न" if lang == "hi" else "What was inflation?", ["4.63%"] if answerable else [],
                    answerable, [PageRef("doc", 0)], ["doc"], "table", lang, pair, "dev", "custom")


def test_judge_rows(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(J, "cited_page_text", lambda ref, docs, cfg: ("Inflation was 4.63 per cent.", "pdf-text"))
    qs = [_q("a"), _q("a-hi", "hi"), _q("u", answerable=False, pair=None), _q("x", pair=None),
          Question("m1", "Q", ["x"], True, [], ["d"], "text", "en", None, "dev", "mp_docvqa")]
    preds = [Prediction("a", "4.63 percent in 2024-25", [PageRef("doc", 0)], []),
             Prediction("a-hi", "4.63 percent in 2024-25", [PageRef("doc", 0)], []),
             Prediction("u", None, [], []), Prediction("x", None, [], []), Prediction("m1", "x", [], [])]
    rows = [{"qid": q.qid} for q in qs]
    fake = FakeClient(['{"verdict": "correct", "reason": "r"}', '{"verdict": "supported", "reason": "r"}'])
    j = J.judge_rows(rows, qs, preds, {}, cfg, judge=J.Judge(cfg, client=fake))
    assert rows[0]["judge_correct"] == 1.0 and rows[0]["judge_method"] == "llm"
    assert rows[0]["citation_support"] == 1.0
    # The Hindi row is judged with its English pair's text: same prompts, served from the cache.
    assert rows[1]["judge_correct"] == 1.0 and rows[1]["citation_support"] == 1.0 and j.calls == 2
    assert rows[2] == {"qid": "u", "judge_correct": 1.0, "judge_method": "rule:unanswerable"}
    assert rows[3]["judge_correct"] == 0.0 and rows[3]["judge_method"] == "rule:abstained"
    assert rows[4] == {"qid": "m1"}  # benchmarks keep their own metric


def _agreement():
    spec = importlib.util.spec_from_file_location("judge_agreement", ROOT / "scripts" / "judge_agreement.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_agreement_report(tmp_path):
    ja = _agreement()
    run = tmp_path / "run"
    run.mkdir()
    scores = [{"qid": f"q{i}", "judge_correct": float(i % 2), "judge_method": "llm", "answerable": True,
               "abstained": False, "lang": "en", "category": "table", "gold": ["1"], "answer": "1"} for i in range(4)]
    (run / "scores.jsonl").write_text("\n".join(json.dumps(s) for s in scores), encoding="utf-8")
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ja.FIELDS)
        w.writeheader()
        human = ["incorrect", "correct", "incorrect", "incorrect"]  # disagrees on q3 only
        for i, h in enumerate(human):
            w.writerow({"item_id": f"j{i}", "kind": "answer", "run": str(run), "qid": f"q{i}", "label": h})
        w.writerow({"item_id": "j9", "kind": "answer", "run": str(run), "qid": "q0", "label": ""})
    out = tmp_path / "agreement.json"
    ja.report(labels, out)
    r = json.loads(out.read_text(encoding="utf-8"))
    o = r["answer"]["overall"]
    assert o["n"] == 4 and o["agreement"] == 0.75 and r["unlabelled"] == 1
    assert abs(o["kappa"] - 0.5) < 1e-9
    assert [d["qid"] for d in r["answer"]["disagreements"]] == ["q3"]


def test_offline_without_cached_verdicts_skips_judging(tmp_path, monkeypatch):
    from patram_ref import runner

    cfg = _cfg(tmp_path)
    qs, preds = [_q("x", pair=None)], [Prediction("x", "4.63 per cent in 2024-25", [], [])]  # needs the model
    rows = [{"qid": "x"}]
    runner._judge(rows, qs, preds, {}, cfg, offline=True, vname="v", out_dir=tmp_path)
    assert rows == [{"qid": "x"}] and not (tmp_path / "judge.json").exists()

    # Only rules needed (no model call): judged offline, and the judge is recorded.
    preds = [Prediction("x", "4.63%", [], [])]
    runner._judge(rows, qs, preds, {}, cfg, offline=True, vname="v", out_dir=tmp_path)
    assert rows[0]["judge_method"] == "rule:exact"
    rec = json.loads((tmp_path / "judge.json").read_text(encoding="utf-8"))
    assert rec["revision"] == cfg["judge"]["revision"] and rec["model_calls"] == 0


def test_sample_draws_shared_answers_once_and_survives_excel(tmp_path):
    ja = _agreement()
    runs = []
    for name, second in (("a", "2"), ("b", "₹3")):  # q0 has the same answer in both runs
        run = tmp_path / name
        run.mkdir()
        scores = [{"qid": f"q{i}", "pair_id": None, "judge_correct": 1.0, "judge_method": "llm", "answerable": True,
                   "abstained": False, "lang": "en", "category": "table", "gold": ["1"], "answer": a}
                  for i, a in enumerate(["1", second])]
        (run / "scores.jsonl").write_text("\n".join(json.dumps(s) for s in scores), encoding="utf-8")
        runs.append(run)
    labels = tmp_path / "labels.csv"
    ja.sample(runs, 10, 0, 13, labels)
    assert labels.read_bytes().startswith(b"\xef\xbb\xbf")  # Excel shows ₹ and Hindi only with the mark
    rows = list(csv.DictReader(labels.open(encoding="utf-8-sig")))
    assert sorted((r["qid"], r["prediction"]) for r in rows) == [("q0", "1"), ("q1", "2"), ("q1", "₹3")]
    assert not any(r["label"] for r in rows) and not any("judge" in k for k in rows[0])

    with labels.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ja.FIELDS)
        w.writeheader()
        w.writerows({**r, "label": " Correct "} for r in rows)
    out = tmp_path / "agreement.json"
    ja.report(labels, out)
    assert json.loads(out.read_text(encoding="utf-8"))["answer"]["overall"]["agreement"] == 1.0
