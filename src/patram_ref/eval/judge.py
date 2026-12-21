"""LLM judge for free-form answers and citation support (custom set).

TODO(day 3): use one fixed, declared open instruction model (e.g. served with vLLM),
greedy decoding, a fixed rubric prompt; validate agreement against ~50 hand-labelled items
and report that agreement in the write-up. Never used to tune the system on test data.
"""

from __future__ import annotations


def judge_answer(question: str, gold: list[str], pred: str | None) -> float:
    raise NotImplementedError("LLM judge not implemented yet")


def judge_citation_support(question: str, answer: str, page_text: str) -> bool:
    raise NotImplementedError("citation-support judge not implemented yet")
