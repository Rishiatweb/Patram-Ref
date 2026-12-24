"""Judge for free-form answers and citation support (custom set).

Answers are judged in three steps; the first that decides wins (``method`` records which):

1. ``rule:exact``  - the normalized prediction equals a gold answer, numbers included: correct.
2. ``rule:number`` - the declared number rule (below) rejects every gold alternative:
   incorrect. A wrong number is never left to the model's leniency.
3. ``llm``         - the judge model, greedy decoding, the fixed rubric in ANSWER_PROMPT.

Number rule. Numbers are read with their scale words (thousand, lakh, crore, lakh crore,
million, billion, trillion), Indian digit grouping (53,47,315), Devanagari digits and the
number words one to twenty. A gold alternative passes when every number in it appears in the
prediction with the same value, signs ignored (direction is the rubric's business). The
prediction must be at least as precise as the gold number, or have three or more significant
figures: "53.47 lakh crore" passes for "₹53,47,315 crore"; "8%" fails for "8.05%". Units other
than scale (per cent, paise, tonnes, USD) are checked by the rubric, not the rule.

Citation support asks whether one cited page's text supports the answer (CITATION_PROMPT).

The judge model is pinned (``judge.id`` and ``judge.revision`` in configs/base.yaml) and served
like Patram through an OpenAI-compatible endpoint. Every verdict is cached under
``data/cache/judge/answers/<revision>/``, keyed by model, prompt and inputs, so ``--offline`` reproduces
the judged scores without a server. Agreement with 50 hand labels is measured by
scripts/judge_agreement.py. The judge is never used to tune the system on test data.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from ..cache import AnswerCache
from .metrics import normalize_answer

PROMPT_VERSION = "v1"

ANSWER_PROMPT = """You grade answers to questions about Indian government documents.

Question: {question}
Gold answer (alternatives, any one is enough): {gold}
Predicted answer: {pred}

The prediction is CORRECT if it gives the same fact as a gold alternative. Rules:
- Wording, order and extra correct detail do not matter.
- Numbers have already been checked to match a gold number. Check the unit and scale:
  "crore" and "lakh crore", "per cent" and "percentage points", "paise" and "rupees" differ.
- Direction words matter: "fell" is not "rose".
- Every part of a multi-part question must be answered.
- Giving several different answers, or hedging between them, is INCORRECT.

Reply with JSON only: {{"verdict": "correct" or "incorrect", "reason": "<one sentence>"}}"""

CITATION_PROMPT = """You check whether a page supports an answer.

Question: {question}
Answer: {answer}
Page text (parsed from the cited page; tables may be in Markdown or HTML):
<<<
{page}
>>>

Is the answer stated on this page, or directly computable from it? Background or related
facts that do not give the answer are not support.

Reply with JSON only: {{"verdict": "supported" or "not_supported", "reason": "<one sentence>"}}"""

PAGE_CHARS = 8000  # cited page text sent to the judge; longer pages are cut

# ---------------------------------------------------------------- the number rule

_DEVANAGARI = str.maketrans("०१२३४५६७८९", "0123456789")
_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_ORDINALS = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split())}
# Scale words, longest first. "lakh crore" before "lakh" and "crore".
_SCALES = [(r"lakh[\s-]*crores?", 10 ** 12), (r"trillion", 10 ** 12), (r"billion|bn", 10 ** 9),
           (r"crores?|cr", 10 ** 7), (r"million|mn", 10 ** 6), (r"lakhs?|lacs?", 10 ** 5), (r"thousand", 10 ** 3)]
# A number may follow letters or a dot ("Rs.53", "FY26"), never another digit or a decimal point.
_NUM = re.compile(r"(?<!\d)(?<!\d\.)(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:st|nd|rd|th)?"
                  r"(?:\s*(" + "|".join(f"(?:{p})" for p, _ in _SCALES) + r")\b)?", re.I)


def _scale(word: str) -> int:
    return next(v for p, v in _SCALES if re.fullmatch(p, word, re.I))


@dataclass(frozen=True)
class Num:
    value: Decimal  # absolute value, scale applied
    step: Decimal   # value of one unit in the last written digit, scale applied
    sig: int        # significant figures as written


def numbers(text: str) -> list[Num]:
    """Every number in ``text``, with its scale word applied."""
    t = text.translate(_DEVANAGARI).lower()
    for w, n in {**_WORDS, **_ORDINALS}.items():
        t = re.sub(rf"\b{w}\b", str(n), t)
    out = []
    for m in _NUM.finditer(t):
        digits = m.group(1).replace(",", "")
        scale = _scale(m.group(2)) if m.group(2) else 1
        try:
            d = Decimal(digits)
        except InvalidOperation:
            continue
        exp = d.as_tuple().exponent
        sig = len(digits.replace(".", "").lstrip("0")) or 1
        out.append(Num(abs(d) * scale, Decimal(1).scaleb(exp) * scale, sig))
    return out


def _same(p: Num, g: Num) -> bool:
    if p.step > g.step and p.sig < 3:
        return False  # coarser than the gold number, and too few figures to count as a rounding
    return abs(p.value - g.value) <= max(p.step, g.step) / 2


def numbers_match(pred: str, gold: str) -> bool:
    """True if every number in ``gold`` appears in ``pred`` (see the module docstring)."""
    pn = numbers(pred)
    return all(any(_same(p, g) for p in pn) for g in numbers(gold))


def rule_verdict(pred: str, golds: list[str]) -> tuple[str | None, str]:
    """('correct' | 'incorrect' | None, reason). None: the rule cannot decide."""
    p = normalize_answer(pred)
    # normalize_answer drops the decimal point ("4.3" -> "43"), so numbers are checked as well.
    if any(p == normalize_answer(g) and numbers_match(pred, g) for g in golds):
        return "correct", "rule:exact"
    if not any(numbers_match(pred, g) for g in golds):
        return "incorrect", "rule:number"
    return None, ""


# ---------------------------------------------------------------- the model judge


class MissingJudgeError(RuntimeError):
    pass


def _parse_verdict(text: str, allowed: tuple[str, ...]) -> tuple[str | None, str]:
    """Verdict and reason from the judge's reply; (None, text) if it is not in the form asked."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "")).strip().lower()
            if v in allowed:
                return v, str(d.get("reason", ""))
        except json.JSONDecodeError:
            pass
    return None, text.strip()[:300]


class Judge:
    """Judges answers and citations, with every model verdict cached.

    ``offline=True`` reads the cache only: a verdict that is not cached raises
    MissingJudgeError instead of calling the server."""

    def __init__(self, cfg: dict[str, Any], offline: bool = False, client: Any = None):
        j = cfg["judge"]
        if not j.get("revision"):
            raise ValueError("judge.revision is not pinned")
        self.model_id, self.revision, self.offline = j["id"], j["revision"], offline
        self.cache = AnswerCache(Path(cfg["paths"]["cache"]) / "judge", self.revision)
        self._client = client
        self._cfg = j
        self.calls = 0

    @property
    def client(self):
        if self._client is None:
            from ..patram import PatramClient  # an OpenAI-compatible chat client; no images here

            self._client = PatramClient({**self._cfg, "max_new_tokens": self._cfg.get("max_new_tokens", 200)})
        return self._client

    def _ask(self, kind: str, prompt: str, allowed: tuple[str, ...]) -> dict[str, Any]:
        key = [kind, PROMPT_VERSION, self.model_id, self.revision, prompt]
        hit = self.cache.get(key)
        if hit is None:
            if self.offline:
                h = hashlib.sha256(prompt.encode()).hexdigest()[:10]
                raise MissingJudgeError(f"no cached {kind} verdict (prompt {h}); run with the judge server")
            r = self.client.chat([], prompt)
            self.calls += 1
            verdict, reason = _parse_verdict(r["text"], allowed)
            hit = {"verdict": verdict, "reason": reason, "raw": r["text"]}
            if verdict is not None:  # an unparseable reply is not cached, so a re-run asks again
                self.cache.put(key, hit)
        return hit

    def answer(self, question: str, golds: list[str], pred: str | None) -> dict[str, Any]:
        """{'verdict': 'correct'|'incorrect'|None, 'method', 'reason'}. None: unparseable reply."""
        if pred is None:
            return {"verdict": "incorrect", "method": "rule:abstained", "reason": "said not found"}
        verdict, method = rule_verdict(pred, golds)
        if verdict:
            return {"verdict": verdict, "method": method, "reason": ""}
        prompt = ANSWER_PROMPT.format(question=question, gold=" | ".join(golds), pred=pred)
        r = self._ask("answer", prompt, ("correct", "incorrect"))
        return {"verdict": r["verdict"], "method": "llm", "reason": r["reason"]}

    def citation(self, question: str, answer: str, page_text: str) -> dict[str, Any]:
        """{'verdict': 'supported'|'not_supported'|None, 'reason'}."""
        if not page_text.strip():
            return {"verdict": "not_supported", "reason": "empty page text"}
        prompt = CITATION_PROMPT.format(question=question, answer=answer, page=page_text[:PAGE_CHARS])
        r = self._ask("citation", prompt, ("supported", "not_supported"))
        return {"verdict": r["verdict"], "reason": r["reason"]}


# ---------------------------------------------------------------- scoring with the judge


def cited_page_text(ref, doc_paths: dict[str, Path], cfg: dict[str, Any]) -> tuple[str, str]:
    """Text of a cited page for the citation check, the same whichever reader a variant used:
    Patram's Markdown parse from the cache if present, else the PDF's text layer."""
    from ..cache import ParseCache
    from ..readers import _prompt_id

    from ..endpoint import cache_revision

    cache = ParseCache(cfg["paths"]["cache"], "patram", cache_revision(cfg["model"]))
    hit = cache.get(ref, "markdown", "whole_page", "markdown|whole_page|" + _prompt_id("markdown", "whole_page"))
    if hit is not None and hit.ok:
        return hit.raw, "patram-markdown"
    pdf = doc_paths.get(ref.doc_id)
    if pdf is None:
        return "", "missing"
    import fitz

    with fitz.open(pdf) as doc:
        return doc[ref.page_index].get_text("text"), "pdf-text"


def _english_questions(cfg: dict[str, Any]) -> dict[str, str]:
    """pair_id -> English question, from the custom-set manifest (E5 runs hold only Hindi)."""
    from ..benchmarks.custom import QUESTIONS as path
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("lang") == "en" and d.get("pair_id"):
            out[d["pair_id"]] = d["question"]
    return out


def judge_rows(rows: list[dict], questions: list, preds: list, doc_paths: dict[str, Path],
               cfg: dict[str, Any], offline: bool = False, judge: Judge | None = None) -> Judge:
    """Add judged scores to score rows, in place, for questions from ``judge.sources``.

    judge_correct     1/0. Unanswerable questions: 1 only for "not found" (no model call).
    judge_method      rule:exact | rule:number | rule:abstained | llm
    citation_support  share of cited pages the judge says support the answer
    A reply the judge model did not give in the asked form leaves the score empty (None) and
    is counted in ``judge_unparsed``."""
    judge = judge or Judge(cfg, offline=offline)
    sources = set(cfg["judge"].get("sources", ["custom"]))
    # A Hindi question is judged with its English pair's text when the run has it, so both
    # languages get the same judge input; the gold answers are English either way.
    english = _english_questions(cfg)
    english.update({q.pair_id: q.question for q in questions if q.lang == "en" and q.pair_id})
    for row, q, p in zip(rows, questions, preds):
        if q.source not in sources:
            continue
        if not q.answerable:
            row["judge_correct"], row["judge_method"] = float(p.abstained), "rule:unanswerable"
            continue
        text_q = english.get(q.pair_id, q.question)
        a = judge.answer(text_q, q.answers, p.answer)
        row["judge_method"] = a["method"]
        row["judge_correct"] = None if a["verdict"] is None else float(a["verdict"] == "correct")
        row["judge_reason"] = a["reason"]
        if p.abstained or not p.citations:
            continue
        verdicts = []
        for ref in p.citations:
            text, src = cited_page_text(ref, doc_paths, cfg)
            c = judge.citation(text_q, p.answer, text)
            verdicts.append({"page": ref.cite(), "verdict": c["verdict"], "text_source": src})
        row["citation_verdicts"] = verdicts
        known = [v["verdict"] == "supported" for v in verdicts if v["verdict"] is not None]
        row["citation_support"] = sum(known) / len(known) if known else None
    return judge
