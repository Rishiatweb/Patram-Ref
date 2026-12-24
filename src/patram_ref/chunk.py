"""Chunking strategies (E2) and element-aware chunk contents (E7e).

- fixed:   fixed-size token windows with overlap, within a page (chunks never cross pages)
- page:    one chunk per page
- element: tables and charts become their own chunks; text is grouped under its heading.
           ``chunk.element_keep`` controls what each table/chart chunk carries:
           title, caption, headers (header rows repeated when a table is split; units
           normally live in headers and captions).

Chunk text stays in the reader's format; ``meta["format"]`` records it for indexing.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .normalize import Element, clean_raw, extract_elements
from .records import Chunk, ParsedPage
from .tokens import count_tokens


def _windows(text: str, max_tokens: int, overlap: int) -> list[str]:
    words = text.split(" ")
    costs = [count_tokens(w + " ") for w in words]
    out, start = [], 0
    while start < len(words):
        total, end = 0, start
        while end < len(words) and (total + costs[end] <= max_tokens or end == start):
            total += costs[end]
            end += 1
        out.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        back, ov = end, 0
        while back > start + 1 and ov + costs[back - 1] <= overlap:
            back -= 1
            ov += costs[back]
        start = back
    return [w for w in out if w.strip()]


def _prefix(el: Element, keep: set[str]) -> str:
    parts = []
    if "title" in keep and el.title:
        parts.append(f"Section: {el.title}")
    if "caption" in keep and el.caption:
        parts.append(el.caption)
    return "\n".join(parts)


def _split_rows(header: list[str], rows: list[str], max_tokens: int, wrap) -> list[str]:
    """Group rows into parts of at most ``max_tokens``, each starting with ``header``."""
    budget = max(max_tokens - count_tokens(wrap(header, [])), 32)
    parts, cur, cur_tok = [], [], 0
    for row in rows:
        t = count_tokens(row + "\n")
        if cur and cur_tok + t > budget:
            parts.append(wrap(header, cur))
            cur, cur_tok = [], 0
        cur.append(row)
        cur_tok += t
    if cur or not parts:
        parts.append(wrap(header, cur))
    return parts


_TR_RE = re.compile(r"<tr\b.*?</tr>", re.S | re.I)


def _split_table(el: Element, fmt: str, max_tokens: int, keep: set[str]) -> list[str]:
    """Split an oversize table by rows, the same way in every format. With "headers" kept,
    every part repeats the header rows; without it, only the first part has them (the E7e
    ablation). A JSON row names its own columns, so there the headers are the other fields."""
    carry = "headers" in keep
    if fmt == "html":
        header = _TR_RE.findall("".join(el.header_lines))
        rows = _TR_RE.findall(el.text)
        if len(rows) <= len(header) or el.text.lower().count("<table") != 1:
            return [el.text]
        return _split_rows(header if carry else [], rows[len(header):] if carry else rows, max_tokens,
                           lambda h, r: "\n".join(["<table>", *h, *r, "</table>"]))
    if fmt == "json":
        node = json.loads(el.text)
        rows = node.get("rows") if isinstance(node, dict) else node
        if not isinstance(rows, list) or len(rows) < 2:
            return [el.text]
        rest = {k: v for k, v in node.items() if k != "rows"} if isinstance(node, dict) else {}
        head = [json.dumps(rest, ensure_ascii=False)[1:-1] + ","] if rest else []
        dumped = [json.dumps(r, ensure_ascii=False) for r in rows]

        def wrap(h: list[str], r: list[str]) -> str:
            return "{" + "".join(h) + '"rows": [\n' + ",\n".join(r) + "\n]}"

        parts = _split_rows(head, dumped, max_tokens, wrap)
        if head and not carry:
            parts = _split_rows([], dumped, max_tokens, wrap)
            parts[0] = "{" + head[0] + parts[0][1:]
        return parts
    lines, n = el.text.splitlines(), len(el.header_lines) if carry else 0
    return _split_rows(lines[:n], lines[n:], max_tokens, lambda h, r: "\n".join(h + r))


def _element_chunks(page: ParsedPage, raw: str, cfg: dict[str, Any]) -> list[tuple[str, str]]:
    max_tokens = int(cfg["max_tokens"])
    keep = set(cfg.get("element_keep", []))
    out: list[tuple[str, str]] = []  # (kind, text)
    text_buf: list[str] = []
    buf_title: str | None = None

    def flush():
        nonlocal text_buf
        if text_buf:
            body = "\n\n".join(text_buf)
            prefix = f"Section: {buf_title}\n" if buf_title and "title" in keep else ""
            for w in _windows(body, max_tokens - count_tokens(prefix), int(cfg.get("overlap_tokens", 0))):
                out.append(("section", prefix + w))
        text_buf = []

    for el in extract_elements(raw, page.format):
        if el.kind in ("heading", "text"):
            if el.title != buf_title or (
                text_buf and count_tokens("\n\n".join(text_buf + [el.text])) > max_tokens
            ):
                flush()
                buf_title = el.title
            text_buf.append(el.text)
            continue
        flush()
        prefix = _prefix(el, keep)
        if el.kind == "table" and count_tokens(el.text) > max_tokens:
            bodies = _split_table(el, page.format, max_tokens - count_tokens(prefix), keep)
        else:
            bodies = [el.text]
        for b in bodies:
            out.append((el.kind, f"{prefix}\n{b}" if prefix else b))
    flush()
    return out


def chunk_pages(pages: list[ParsedPage], cfg: dict[str, Any]) -> list[Chunk]:
    strategy = cfg["strategy"]
    chunks: list[Chunk] = []
    for page in pages:
        if not page.ok or not page.raw.strip():
            continue
        ref = page.ref
        raw = clean_raw(page.raw, page.format, page.truncated)  # the cached raw output stays untouched
        if not raw:
            continue
        if strategy == "page":
            pieces = [("page", raw)]
        elif strategy == "fixed":
            pieces = [("text", w) for w in _windows(raw, int(cfg["max_tokens"]), int(cfg.get("overlap_tokens", 0)))]
        elif strategy == "element":
            pieces = _element_chunks(page, raw, cfg)
        else:
            raise ValueError(f"unknown chunk strategy {strategy!r}")
        for i, (kind, text) in enumerate(pieces):
            chunks.append(Chunk(
                chunk_id=f"{ref.doc_id}:{ref.page_index}:{strategy}:{i}",
                text=text,
                refs=[ref],
                kind=kind,
                meta={"format": page.format, "reader": page.reader},
            ))
    return chunks
