"""Per-example scoring and aggregation by category and language."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..records import Prediction, Question
from . import metrics as M


def score_one(q: Question, p: Prediction, cfg: dict[str, Any]) -> dict[str, Any]:
    ks = cfg["eval"].get("recall_k", [1, 3, 5, 10])
    gold = [r.key for r in q.evidence]
    pages = M.ranked_pages(p.retrieved)
    packed = set(p.meta.get("packed", []))
    context_pages = M.ranked_pages([r for r in p.retrieved if r["chunk_id"] in packed]) if packed else []
    # "all": every gold page is needed (multi-page questions, benchmarks). "any": the gold
    # pages are alternatives holding the same fact (custom set, see data/manifests/SCHEMA.md).
    mode = q.meta.get("evidence_mode", "all")
    if not gold:
        evidence_in_context = None
    elif mode == "any":
        evidence_in_context = bool(set(gold) & set(context_pages))
    else:
        evidence_in_context = set(gold) <= set(context_pages)

    row: dict[str, Any] = {
        "qid": q.qid, "category": q.category, "lang": q.lang, "pair_id": q.pair_id,
        "answerable": q.answerable, "abstained": p.abstained, "answer": p.answer, "gold": q.answers,
        "outcome": M.abstention_outcome(q.answerable, p.abstained, evidence_in_context),
        "evidence_in_context": evidence_in_context,
        "context_tokens": p.context_tokens, "latency_s": p.latency_s, "model_calls": p.model_calls,
    }
    # Accuracy counts an unanswerable question as correct only when the system abstains.
    if q.answerable:
        row["anls"] = M.anls(p.answer, q.answers)
        row["em"] = M.exact_match(p.answer, q.answers)
    else:
        row["anls"] = row["em"] = float(p.abstained)
    for k in ks:
        row[f"recall@{k}"] = M.evidence_recall_at_k(pages, gold, k, mode)
        row[f"complete@{k}"] = M.complete_evidence_at_k(pages, gold, k, mode)
    if q.answerable and not p.abstained:
        row.update(M.citation_page_scores([c.key for c in p.citations], gold, mode))
    return row


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def aggregate(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    n_boot = int(cfg["eval"].get("bootstrap_samples", 2000))
    seed = int(cfg["data"].get("seed", 0))
    ks = cfg["eval"].get("recall_k", [1, 3, 5, 10])

    def block(rs: list[dict]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(rs)}
        for key in ["anls", "em"] + [f"recall@{k}" for k in ks] + [f"complete@{k}" for k in ks] + [
            "citation_precision", "citation_recall", "judge_correct", "citation_support",
            "context_tokens", "latency_s"
        ]:
            vals = [r[key] for r in rs if r.get(key) is not None]
            if vals:
                mean, lo, hi = M.bootstrap_ci(vals, n_boot, seed)
                out[key] = {"mean": mean, "lo": lo, "hi": hi, "n": len(vals)}
        out["abstention"] = M.abstention_summary([r["outcome"] for r in rs])
        return out

    summary = {"overall": block(rows), "by_category": {}, "by_lang": {}}
    groups: dict[str, dict[str, list]] = {"by_category": defaultdict(list), "by_lang": defaultdict(list)}
    for r in rows:
        groups["by_category"][r["category"]].append(r)
        groups["by_lang"][r["lang"]].append(r)
    for g, d in groups.items():
        summary[g] = {k: block(v) for k, v in sorted(d.items())}
    return summary
