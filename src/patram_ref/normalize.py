"""Turn raw reader output into indexable text and structural elements.

Raw output is never overwritten: chunks are built from it, and each chunk keeps its own
format (a Markdown table stays a Markdown table, an HTML table stays HTML) so that E1
measures the formats rather than one flattened text.

Element extraction is implemented for Markdown and, roughly, for HTML and JSON.
TODO(day 2): check against real Patram output (chart representation in particular).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser


@dataclass
class Element:
    kind: str  # heading | text | table | chart
    text: str  # element body in the source format
    title: str | None = None  # nearest preceding heading
    caption: str | None = None  # short block directly before/after a table or chart
    header_lines: list[str] = field(default_factory=list)  # table header rows, for carry-over


_CAPTION_RE = re.compile(r"^\s*(table|figure|fig\.|chart|graph|exhibit)\b", re.I)


def is_caption(text: str) -> bool:
    return len(text) <= 300 and bool(_CAPTION_RE.match(text))


# ---------- Markdown ----------

def _md_blocks(raw: str) -> list[str]:
    return [b.strip("\n") for b in re.split(r"\n\s*\n", raw) if b.strip()]


def _md_elements(raw: str) -> list[Element]:
    out: list[Element] = []
    heading: str | None = None
    pending_caption: str | None = None
    for block in _md_blocks(raw):
        lines = block.splitlines()
        first = lines[0].strip()
        if first.startswith("#"):
            heading = first.lstrip("#").strip()
            out.append(Element("heading", block, title=heading))
            continue
        if all(l.strip().startswith("|") for l in lines if l.strip()):
            header = lines[:2] if len(lines) > 1 and re.match(r"^\s*\|?\s*:?-{2,}", lines[1]) else lines[:1]
            out.append(Element("table", block, title=heading, caption=pending_caption, header_lines=header))
            pending_caption = None
            continue
        if is_caption(first):
            kind = "chart" if re.match(r"^\s*(figure|fig\.|chart|graph)", first, re.I) else None
            if kind == "chart":
                out.append(Element("chart", block, title=heading, caption=first))
            else:
                pending_caption = block
            continue
        if pending_caption:
            out.append(Element("text", pending_caption, title=heading))
            pending_caption = None
        out.append(Element("text", block, title=heading))
    if pending_caption:
        out.append(Element("text", pending_caption, title=heading))
    return out


# ---------- HTML ----------

class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.row: list[str] | None = None
        self.cell: list[str] = []
        self.buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush()

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
        elif tag == "tr" and self.row is not None:
            self.lines.append(" | ".join(self.row))
            self.row = None
        elif tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"):
            self._flush()

    def handle_data(self, data):
        if self.row is not None:
            self.cell.append(data)
        else:
            self.buf.append(data)

    def _flush(self):
        text = " ".join("".join(self.buf).split())
        if text:
            self.lines.append(text)
        self.buf = []

    def text(self) -> str:
        self._flush()
        return "\n".join(self.lines)


def html_to_text(raw: str) -> str:
    p = _TextExtractor()
    p.feed(raw)
    return p.text()


_HTML_TABLE_RE = re.compile(r"<table\b.*?</table>", re.S | re.I)
_HTML_HEAD_RE = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S | re.I)
_HTML_CAPTION_RE = re.compile(r"<caption[^>]*>(.*?)</caption>", re.S | re.I)
_HTML_HEADER_ROW_RE = re.compile(r"<thead\b.*?</thead>|<tr\b.*?</tr>", re.S | re.I)


def _html_elements(raw: str) -> list[Element]:
    out: list[Element] = []
    pos = 0
    heading: str | None = None
    for m in _HTML_TABLE_RE.finditer(raw):
        before = raw[pos:m.start()]
        heads = _HTML_HEAD_RE.findall(before)
        if heads:
            heading = html_to_text(heads[-1])
        if html_to_text(before).strip():
            out.append(Element("text", before, title=heading))
        table = m.group(0)
        cap = _HTML_CAPTION_RE.search(table)
        hdr = _HTML_HEADER_ROW_RE.search(table)
        out.append(Element(
            "table", table, title=heading,
            caption=html_to_text(cap.group(1)) if cap else None,
            header_lines=[hdr.group(0)] if hdr else [],
        ))
        pos = m.end()
    rest = raw[pos:]
    if html_to_text(rest).strip():
        out.append(Element("text", rest, title=heading))
    return out


# ---------- JSON ----------

def _load_json(raw: str):
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    return json.loads(text)


def json_to_text(raw: str) -> str:
    try:
        data = _load_json(raw)
    except (json.JSONDecodeError, ValueError):
        return raw  # format-validation failure: index raw text, count it in parse stats
    lines: list[str] = []

    def walk(node, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        else:
            lines.append(f"{path}: {node}")

    walk(data, "")
    return "\n".join(lines)


def json_is_valid(raw: str) -> bool:
    try:
        _load_json(raw)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def _json_elements(raw: str) -> list[Element]:
    """Top-level items become elements; items that look like tables become table elements.
    TODO(day 2): adapt to Patram's actual JSON page schema."""
    try:
        data = _load_json(raw)
    except (json.JSONDecodeError, ValueError):
        return [Element("text", raw)]
    items = data if isinstance(data, list) else (
        next((v for v in data.values() if isinstance(v, list)), None) if isinstance(data, dict) else None
    ) or [data]
    out = []
    for item in items:
        body = json.dumps(item, ensure_ascii=False, indent=1)
        kind = "text"
        if isinstance(item, dict):
            t = str(item.get("type", "")).lower()
            kind = "table" if "table" in t or "rows" in item else "chart" if "chart" in t else "text"
        out.append(Element(kind, body, title=item.get("title") if isinstance(item, dict) else None))
    return out


# ---------- public API ----------

def to_index_text(raw: str, fmt: str) -> str:
    """Plain text used for BM25 / embeddings. Chunks keep their raw-format text separately."""
    if fmt == "html":
        return html_to_text(raw)
    if fmt == "json":
        return json_to_text(raw)
    return raw


def extract_elements(raw: str, fmt: str) -> list[Element]:
    if fmt == "markdown" or fmt == "text":
        return _md_elements(raw)
    if fmt == "html":
        return _html_elements(raw)
    if fmt == "json":
        return _json_elements(raw)
    raise ValueError(f"unknown format {fmt!r}")
