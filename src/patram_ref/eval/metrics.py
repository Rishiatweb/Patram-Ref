"""Metrics: answers (ANLS, exact match), retrieval (evidence recall@k, complete evidence),
citations, abstention, and bootstrap uncertainty."""

from __future__ import annotations

import re
import string
from typing import Iterable, Sequence

import numpy as np

# ---------- answers ----------

_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    """Lowercase, drop punctuation and thousands separators, collapse spaces.
    TODO(day 2): declare unit handling (e.g. "₹ 5 crore" vs "5 crore") per benchmark."""
    s = s.lower().replace(",", "")
    s = s.translate(_PUNCT)
    return " ".join(s.split())


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str | None, golds: Sequence[str], tau: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity for one question (DocVQA definition)."""
    if pred is None or not golds:
        return 0.0
    p = " ".join(pred.lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(g.lower().split())
        denom = max(len(p), len(g)) or 1
        nl = levenshtein(p, g) / denom
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def exact_match(pred: str | None, golds: Sequence[str]) -> float:
    if pred is None:
        return 0.0
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


# ---------- retrieval ----------

def ranked_pages(retrieved: list[dict]) -> list[tuple[str, int]]:
    """Unique pages in rank order from Prediction.retrieved."""
    seen: dict[tuple[str, int], None] = {}
    for r in retrieved:
        for ref in r["refs"]:
            seen.setdefault((ref["doc_id"], int(ref["page_index"])), None)
    return list(seen)


def evidence_recall_at_k(
    pages: list[tuple[str, int]], gold: Iterable[tuple[str, int]], k: int, mode: str = "all"
) -> float | None:
    """Share of gold pages in the top k. With ``mode="any"`` the gold pages are alternatives
    (the same fact repeated in several places), so finding any one counts as 1."""
    gold = set(gold)
    if not gold:
        return None
    hit = gold & set(pages[:k])
    if mode == "any":
        return float(bool(hit))
    return len(hit) / len(gold)


def complete_evidence_at_k(
    pages: list[tuple[str, int]], gold: Iterable[tuple[str, int]], k: int, mode: str = "all"
) -> float | None:
    gold = set(gold)
    if not gold:
        return None
    if mode == "any":
        return float(bool(gold & set(pages[:k])))
    return float(gold <= set(pages[:k]))


def citation_page_scores(
    cited: Iterable[tuple[str, int]], gold: Iterable[tuple[str, int]], mode: str = "all"
) -> dict[str, float | None]:
    """Page-level proxy. Whether a cited page truly *supports* the answer is judged separately
    (eval/judge.py + a hand-checked sample). With ``mode="any"``, citing one of the
    alternative gold pages gives full recall."""
    cited, gold = set(cited), set(gold)
    if not gold:
        return {"citation_precision": None, "citation_recall": None}
    hit = cited & gold
    return {
        "citation_precision": len(hit) / len(cited) if cited else 0.0,
        "citation_recall": float(bool(hit)) if mode == "any" else len(hit) / len(gold),
    }


# ---------- abstention ----------

def abstention_outcome(answerable: bool, abstained: bool, evidence_retrieved: bool | None) -> str:
    """Classify one question.

    correct_abstain  unanswerable, said not found
    false_answer     unanswerable, gave an answer
    answered         answerable, gave an answer (scored for accuracy elsewhere)
    retrieval_miss   answerable, said not found, gold evidence not in the answer context
    false_abstain    answerable, said not found although gold evidence was in context
    """
    if not answerable:
        return "correct_abstain" if abstained else "false_answer"
    if not abstained:
        return "answered"
    if evidence_retrieved is False:
        return "retrieval_miss"
    return "false_abstain"


def abstention_summary(outcomes: list[str]) -> dict[str, float | int | None]:
    c = {k: outcomes.count(k) for k in ("correct_abstain", "false_answer", "answered", "retrieval_miss", "false_abstain")}
    said_nf = c["correct_abstain"] + c["retrieval_miss"] + c["false_abstain"]
    unans = c["correct_abstain"] + c["false_answer"]
    ans = c["answered"] + c["retrieval_miss"] + c["false_abstain"]
    p = c["correct_abstain"] / said_nf if said_nf else None
    r = c["correct_abstain"] / unans if unans else None
    return {
        **c,
        "abstain_precision": p,
        "abstain_recall": r,
        "abstain_f1": (2 * p * r / (p + r)) if p and r else (0.0 if p is not None and r is not None else None),
        "false_answer_rate": c["false_answer"] / unans if unans else None,
        "false_abstain_rate": (c["false_abstain"] + c["retrieval_miss"]) / ans if ans else None,
    }


# ---------- uncertainty ----------

def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Difference mean(b - a) over the same questions, with CI and a two-sided p-value."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired bootstrap needs scores for the same questions")
    if a_arr.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    d = b_arr - a_arr
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, (n, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(min(p, 1.0))}
