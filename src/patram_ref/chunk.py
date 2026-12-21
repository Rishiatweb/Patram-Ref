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

from typing import Any

from .normalize import Element, extract_elements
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


def _split_md_table(el: Element, max_tokens: int, keep: set[str]) -> list[str]:
    """Split an oversize Markdown table by rows. With "headers" kept, every part repeats the
    header rows; without it, only the first part has them (the E7e ablation)."""
    lines = el.text.splitlines()
    if "headers" in keep:
        header, body = el.header_lines, lines[len(el.header_lines):]
    else:
        header, body = [], lines
    budget = max(max_tokens - count_tokens("\n".join(header)), 32)
    parts, cur, cur_tok = [], [], 0
    for line in body:
        t = count_tokens(line + "\n")
        if cur and cur_tok + t > budget:
            parts.append("\n".join(header + cur))
            cur, cur_tok = [], 0
        cur.append(line)
        cur_tok += t
    if cur or not parts:
        parts.append("\n".join(header + cur))
    return parts


def _element_chunks(page: ParsedPage, cfg: dict[str, Any]) -> list[tuple[str, str]]:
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

    for el in extract_elements(page.raw, page.format):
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
        if el.kind == "table" and page.format in ("markdown", "text") and count_tokens(el.text) > max_tokens:
            bodies = _split_md_table(el, max_tokens - count_tokens(prefix), keep)
        else:
            bodies = [el.text]  # TODO: split oversize HTML/JSON tables with header carry-over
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
        if strategy == "page":
            pieces = [("page", page.raw)]
        elif strategy == "fixed":
            pieces = [("text", w) for w in _windows(page.raw, int(cfg["max_tokens"]), int(cfg.get("overlap_tokens", 0)))]
        elif strategy == "element":
            pieces = _element_chunks(page, cfg)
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
