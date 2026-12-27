"""Label every wrong answer of the final system with one failure type, and count them.

    python scripts/failure_analysis.py        # reads results/final_*, writes results/failures/

The labels follow the plan's failure taxonomy and are assigned by rule, not by a person. They
need the Patram parse cache. An answer counts as wrong when its ANLS is below 0.5; ANLS also
marks some right answers as wrong, e.g. a list in another order.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patram_ref.benchmarks import load_benchmark  # noqa: E402
from patram_ref.eval.metrics import normalize_answer  # noqa: E402
from patram_ref.patram import is_unfinished  # noqa: E402
from patram_ref.readers import parse_corpus  # noqa: E402

# The dataset serves another document under this name, so its questions cannot be answered
# (data/manifests/benchmarks.md).
WRONG_DOCUMENTS = {"dr-vorapptchapter1emissionsources-121120210508-phpapp02_95"}

LABELS = {
    "benchmark_error": "the benchmark's PDF is not the document the question is about",
    "answered_unanswerable": "answered although the documents do not hold the answer",
    "retrieval_miss": "no evidence page reached the prompt",
    "incomplete_evidence": "only some of the needed pages reached the prompt",
    "unfinished": "all evidence in the prompt, but the model never reached its answer line",
    "wrong_abstention": "all evidence in the prompt, but the model said not found",
    "answer_error_value_in_text": "all evidence in the prompt; the reference answer is in Patram's text of those pages",
    "answer_error_value_not_in_text": "all evidence in the prompt; the reference answer is not in that text as written "
                                      "(it must be counted, calculated or read from a figure, or was misread)",
}


def label(score: dict, prediction: dict, gold_pages: set, page_text: dict, doc_ids: list) -> str | None:
    """The failure type, or None for a right answer."""
    if score["anls"] >= 0.5:
        return None
    if WRONG_DOCUMENTS & set(doc_ids):
        return "benchmark_error"
    if not score["answerable"]:
        return "answered_unanswerable"
    if score["evidence_in_context"] is False:
        packed = set(prediction["meta"]["packed"])
        seen = {(r["doc_id"], r["page_index"]) for c in prediction["retrieved"] if c["chunk_id"] in packed for r in c["refs"]}
        return "incomplete_evidence" if seen & gold_pages else "retrieval_miss"
    if is_unfinished(prediction["raw_output"]):
        return "unfinished"
    if score["abstained"]:
        return "wrong_abstention"
    text = f" {normalize_answer(' '.join(page_text.get(p, '') for p in sorted(gold_pages)))} "
    found = any(g and f" {g} " in text for g in map(normalize_answer, score["gold"]))
    return "answer_error_value_in_text" if found else "answer_error_value_not_in_text"


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    out = ROOT / "results" / "failures"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"labels": LABELS, "sets": {}}
    for d in sorted((ROOT / "results").glob("final_*/final")):
        name = d.parent.name.removeprefix("final_")
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]
        questions, docs = load_benchmark(cfg)
        by_id = {q.qid: q for q in questions}
        pages = {p.ref.key: p.raw for p in parse_corpus(docs, cfg, None, from_cache=True)}
        predictions = {p["qid"]: p for p in _lines(d / "predictions.jsonl")}
        rows, counts, by_category = [], Counter(), defaultdict(Counter)
        for s in _lines(d / "scores.jsonl"):
            kind = label(s, predictions[s["qid"]], {r.key for r in by_id[s["qid"]].evidence}, pages,
                         by_id[s["qid"]].doc_ids or [])
            counts[kind or "right"] += 1
            by_category[s["category"]][kind or "right"] += 1
            if kind:
                rows.append({"qid": s["qid"], "category": s["category"], "label": kind, "anls": s["anls"],
                             "gold": s["gold"], "answer": (s["answer"] or "NOT FOUND")[:200]})
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        # Right answers that cite no evidence page: not wrong, but the source given does not support them.
        uncited = sum(s["answerable"] and s["anls"] >= 0.5 and s.get("citation_recall") == 0 for s in _lines(d / "scores.jsonl"))
        summary["sets"][name] = {"questions": sum(counts.values()), "counts": dict(counts.most_common()),
                                 "right_but_no_evidence_page_cited": uncited,
                                 "by_category": {k: dict(v.most_common()) for k, v in sorted(by_category.items())}}
        print(name, sum(counts.values()), dict(counts.most_common()), "| right, no evidence page cited:", uncited)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
