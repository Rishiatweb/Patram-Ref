"""On-disk cache for parsed pages so retrieval experiments never re-run the reader.

Layout: <root>/<reader>/<revision>/<format>/<mode>/<prompt_hash>/<doc_id>/<page_index>.json
The prompt hash is part of the key: changing a prompt never silently reuses old output.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .records import PageRef, ParsedPage


def _h(text: str | None) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()[:10]


class ParseCache:
    def __init__(self, root: str | Path, reader: str, revision: str | None):
        self.root = Path(root)
        self.reader = reader
        self.revision = revision or "unpinned"

    def path(self, ref: PageRef, fmt: str, mode: str, prompt: str | None) -> Path:
        return (
            self.root / self.reader / self.revision / fmt / mode / _h(prompt)
            / ref.doc_id / f"{ref.page_index:05d}.json"
        )

    def get(self, ref: PageRef, fmt: str, mode: str, prompt: str | None) -> ParsedPage | None:
        p = self.path(ref, fmt, mode, prompt)
        if not p.exists():
            return None
        return ParsedPage.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def put(self, page: ParsedPage) -> None:
        p = self.path(page.ref, page.format, page.mode, page.prompt)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(page.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


class AnswerCache:
    """Caches Patram answer calls keyed by the exact request, so committed caches let anyone
    re-run answering without a GPU and get identical predictions."""

    def __init__(self, root: str | Path, revision: str | None):
        self.root = Path(root) / "answers" / (revision or "unpinned")

    def _path(self, key_parts: list[str]) -> Path:
        key = hashlib.sha256("\x1f".join(key_parts).encode()).hexdigest()
        return self.root / key[:2] / f"{key}.json"

    def get(self, key_parts: list[str]) -> dict | None:
        p = self._path(key_parts)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, key_parts: list[str], value: dict) -> None:
        p = self._path(key_parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
