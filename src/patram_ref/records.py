"""Data records shared by every pipeline stage.

Page indices are 0-based PDF indices everywhere inside the code. Printed page labels
(roman numerals, "A-3", ...) are kept separately in ``PageRef.page_label`` and are never
used to identify a page.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PageRef:
    doc_id: str
    page_index: int  # 0-based PDF page index
    page_label: str | None = None  # printed label, display only

    @property
    def key(self) -> tuple[str, int]:
        return (self.doc_id, self.page_index)

    def cite(self) -> str:
        """Human-readable citation, 1-based page number."""
        return f"{self.doc_id}, p.{self.page_index + 1}"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PageRef":
        return cls(d["doc_id"], int(d["page_index"]), d.get("page_label"))


@dataclass
class ParsedPage:
    """One reader output for one page. ``raw`` is kept exactly as produced."""

    ref: PageRef
    reader: str  # patram | pymupdf | docling
    format: str  # markdown | html | json | text
    mode: str  # whole_page | element_crop | tile_2x2
    raw: str
    ok: bool = True
    error: str | None = None
    prompt: str | None = None
    model_revision: str | None = None
    latency_s: float | None = None
    output_tokens: int | None = None
    prompt_tokens: int | None = None
    finish_reason: str | None = None  # "length" means the output hit max_new_tokens (truncated)
    attempts: int | None = None  # HTTP attempts, including retries

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ParsedPage":
        d = dict(d)
        d["ref"] = PageRef.from_dict(d["ref"])
        return cls(**d)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    refs: list[PageRef]
    kind: str = "text"  # text | table | chart | page | section
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return self.refs[0].doc_id


@dataclass
class Question:
    qid: str
    question: str
    answers: list[str]  # empty list when unanswerable
    answerable: bool
    evidence: list[PageRef]  # gold supporting pages (may be empty if unknown)
    doc_ids: list[str]  # documents in scope for the non-pooled setting
    category: str = "text"  # text | table | chart | multi_page | layout | ...
    lang: str = "en"
    pair_id: str | None = None  # links English/Hindi variants of the same question
    split: str = "dev"
    source: str = "custom"  # benchmark name
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Question":
        d = dict(d)
        d["evidence"] = [PageRef.from_dict(e) for e in d.get("evidence", [])]
        return cls(**d)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int


@dataclass
class Prediction:
    qid: str
    answer: str | None  # None means the system said "not found"
    citations: list[PageRef]
    retrieved: list[dict[str, Any]]  # [{"chunk_id", "refs", "score"}] in rank order
    raw_output: str = ""
    context_tokens: int = 0
    model_calls: int = 0
    latency_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def abstained(self) -> bool:
        return self.answer is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
