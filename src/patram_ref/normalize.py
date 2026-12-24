"""Turn raw reader output into indexable text and structural elements.

Raw output is never overwritten: chunks are built from it, and each chunk keeps its own
format (a Markdown table stays a Markdown table, an HTML table stays HTML) so that E1
measures the formats rather than one flattened text.

``clean_raw`` first removes what is not page content: code fences around the output, and CSS
in HTML. The rules follow real Patram 1.5 output: charts come as "[Figure: ...]" in Markdown,
as image alt text in HTML, and under "chart"/"charts" keys in JSON.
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
# Headings and HTML blocks need a number ("Chart V. 4", "Table 2.1"), so "Table of Contents" stays a heading.
_NUMBERED_RE = re.compile(
    r"^\s*(table|figure|fig\.?|chart|graph|exhibit)\s*(no\.?\s*)?([A-Z]{0,4}[.\-]?\s*\d|[IVXLC]+\b)", re.I)
_CHART_CAPTION_RE = re.compile(r"^\s*(figure|fig\b|chart|graph)", re.I)
_FIGURE_RE = re.compile(r"^\s*(\[(figure|chart|graph)\b|!\[)", re.I)
_CHART_WORDS_RE = re.compile(r"\b(charts?|graphs?|plots?|diagrams?|maps?|histogram|infographic|axis)\b", re.I)
_UNITS_RE = re.compile(r"^\s*[(\[](?!figure|chart|graph)[^()\[\]]{1,100}[)\]]\s*$", re.I)  # "(in Rs crore)"


def _plain(text: str) -> str:
    """Text without Markdown heading and emphasis marks."""
    return re.sub(r"[*_`]+", "", text.strip().lstrip("#")).strip()


def is_caption(text: str) -> bool:
    return len(text) <= 300 and bool(_CAPTION_RE.match(_plain(text)))


# ---------- cleaning ----------

_FENCE_RE = re.compile(r"^[ \t]*```\w*[ \t]*$\n?", re.M)
_HTML_DROP_RE = re.compile(r"<(style|script|head)\b.*?</\1\s*>|<!--.*?-->|<!doctype[^>]*>"
                           r"|<(?:style|script)\b.*\Z", re.S | re.I)  # the last: CSS cut off at the token limit
_HTML_STYLE_ATTR_RE = re.compile(r"""\s(?:class|style)\s*=\s*(?:"[^"]*"|'[^']*')(?=[^<>]*>)""", re.I)
_HTML_IMG_RE = re.compile(r"""<img\b(?:"[^"]*"|'[^']*'|[^>"'])*>""", re.I)
_HTML_ALT_RE = re.compile(r"""\balt\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I | re.S)


def _img_to_text(m: re.Match) -> str:
    """Alt text is where Patram describes a chart. As element text it survives chunk windows."""
    alt = _HTML_ALT_RE.search(m.group(0))
    text = " ".join((alt.group(1) or alt.group(2) or "").split()) if alt else ""
    return f"<figure>[Figure: {text.replace('<', '&lt;').replace('>', '&gt;')}]</figure>" if text else ""


def cut_repeated_tail(text: str, max_unit: int = 400, min_repeats: int = 10, min_chars: int = 200) -> str:
    """Cut a repetition loop at the end of the text, keeping its first repeat.

    A page that hits the token limit is usually stuck repeating one piece (empty table rows,
    "4/4/4/..."). The rule, the same for every format: the text ends in at least
    ``min_repeats`` exact repeats of a unit of at most ``max_unit`` characters, spanning at
    least ``min_chars``. The last repeat may be cut short."""
    n = len(text)
    for unit in range(1, min(max_unit, n // min_repeats) + 1):
        i = n - unit - 1
        while i >= 0 and text[i] == text[i + unit]:
            i -= 1
        start = i + 1  # text[start:] has period ``unit``
        if n - start >= max(min_repeats * unit, min_chars):
            return text[:start + unit]
    return text


def clean_raw(raw: str, fmt: str, truncated: bool = False) -> str:
    """Raw output without code fences and, for HTML, without CSS. Same format, same content.
    A page cut off at the token limit (``truncated``) also loses its repeated tail."""
    text = _FENCE_RE.sub("", cut_repeated_tail(raw) if truncated else raw)
    if fmt == "html":
        text = _HTML_IMG_RE.sub(_img_to_text, _HTML_DROP_RE.sub("", text))
        text = _HTML_STYLE_ATTR_RE.sub("", text)
        text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


# ---------- shared by Markdown and HTML ----------

@dataclass
class _Block:
    kind: str  # heading | table | text
    text: str  # in the source format
    plain: str  # without markup
    caption: str | None = None
    header_lines: list[str] = field(default_factory=list)


def _blocks_to_elements(blocks: list[_Block]) -> list[Element]:
    """Attach captions to the table or chart they belong to, and track the current heading."""
    out: list[Element] = []
    heading: str | None = None
    pending: _Block | None = None  # a caption waiting for its table or chart

    def flush() -> None:
        nonlocal pending
        if pending:
            kind = "chart" if _CHART_CAPTION_RE.match(pending.plain) else "text"
            out.append(Element(kind, pending.text, title=heading))
        pending = None

    for b in blocks:
        first = b.plain.splitlines()[0] if b.plain else ""
        if b.kind == "table":
            caption = b.caption or (pending.plain if pending else None)
            if b.caption:
                flush()
            out.append(Element("table", b.text, title=heading, caption=caption, header_lines=b.header_lines))
            pending = None
        elif _FIGURE_RE.match(b.plain):
            if pending and not _CHART_CAPTION_RE.match(pending.plain):
                flush()
            kind = "chart" if pending or _CHART_WORDS_RE.search(b.plain) else "text"
            out.append(Element(kind, b.text, title=heading, caption=pending.plain if pending else None))
            pending = None
        elif len(first) <= 300 and (_NUMBERED_RE if b.kind == "heading" else _CAPTION_RE).match(first):
            flush()
            if out and out[-1].kind == "chart" and out[-1].caption is None and _FIGURE_RE.match(
                    _strip_tags(out[-1].text)) and _CHART_CAPTION_RE.match(first):
                out[-1].caption = b.plain  # caption below the figure
            else:
                pending = _Block(b.kind, b.text, b.plain)
        elif pending and _UNITS_RE.match(b.plain):
            pending.text, pending.plain = f"{pending.text}\n{b.text}", f"{pending.plain}\n{b.plain}"
        else:
            flush()
            if b.kind == "heading":
                heading = b.plain
            out.append(Element(b.kind, b.text, title=heading))
    flush()
    return out


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


# ---------- Markdown ----------

def _is_row(line: str) -> bool:
    return line.strip().startswith("|")


def _md_blocks(raw: str) -> list[str]:
    """Blocks separated by blank lines; a table is its own block even without blank lines."""
    out = []
    for block in re.split(r"\n\s*\n", raw):
        cur: list[str] = []
        for line in block.strip("\n").splitlines():
            if cur and _is_row(line) != _is_row(cur[-1]):
                out.append("\n".join(cur))
                cur = []
            cur.append(line)
        out.append("\n".join(cur))
    return [b for b in out if b.strip()]


def _md_elements(raw: str) -> list[Element]:
    blocks = []
    for text in _md_blocks(raw):
        lines = text.splitlines()
        if _is_row(lines[0]):
            header = lines[:2] if len(lines) > 1 and re.match(r"^\s*\|?\s*:?-{2,}", lines[1]) else lines[:1]
            blocks.append(_Block("table", text, text, header_lines=header))
        elif lines[0].strip().startswith("#"):
            blocks.append(_Block("heading", lines[0], _plain(lines[0])))
            rest = "\n".join(lines[1:])
            if rest.strip():
                blocks.append(_Block("text", rest, _plain(rest)))
        else:
            blocks.append(_Block("text", text, _plain(text)))
    return _blocks_to_elements(blocks)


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
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "figure", "figcaption", "caption"):
            self._flush()

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
        elif tag == "tr" and self.row is not None:
            self.lines.append(" | ".join(self.row))
            self.row = None
        elif tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "figure", "figcaption", "caption"):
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


_HTML_TABLE_RE = re.compile(r"(<table\b.*?</table>)", re.S | re.I)
_HTML_BLOCK_END_RE = re.compile(r"(?<=</p>)|(?<=</div>)|(?<=</li>)|(?<=</figure>)|(?<=</figcaption>)|(?<=</h[1-6]>)", re.I)
_HTML_HEAD_RE = re.compile(r"<h[1-6]\b", re.I)
_HTML_CAPTION_RE = re.compile(r"<caption[^>]*>(.*?)</caption>", re.S | re.I)
_HTML_HEADER_ROW_RE = re.compile(r"<thead\b.*?</thead>|<tr\b.*?</tr>", re.S | re.I)


def _html_elements(raw: str) -> list[Element]:
    blocks = []
    for part in _HTML_TABLE_RE.split(raw):
        if part[:6].lower() == "<table":
            cap, hdr = _HTML_CAPTION_RE.search(part), _HTML_HEADER_ROW_RE.search(part)
            blocks.append(_Block("table", part, html_to_text(part), html_to_text(cap.group(1)) if cap else None,
                                 [hdr.group(0)] if hdr else []))
            continue
        for piece in _HTML_BLOCK_END_RE.split(part):
            plain = html_to_text(piece)
            if plain:
                blocks.append(_Block("heading" if _HTML_HEAD_RE.search(piece) else "text", piece.strip(), plain))
    return _blocks_to_elements(blocks)


# ---------- JSON ----------

def _load_all(raw: str) -> list:
    """Every JSON value in the output (tiles and crops give several). Floats stay strings,
    so "2.60" keeps the digits printed on the page. Raises ValueError on anything else."""
    text, pos, out = clean_raw(raw, "json"), 0, []
    decoder = json.JSONDecoder(parse_float=str)
    while pos < len(text):
        value, pos = decoder.raw_decode(text, pos)
        out.append(value)
        while pos < len(text) and text[pos].isspace():
            pos += 1
    if not out:
        raise ValueError("empty JSON output")
    return out


def _flatten(data) -> str:
    lines: list[str] = []

    def walk(node, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        else:
            lines.append(f"{path}: {node}" if path else str(node))

    walk(data, "")
    return "\n".join(lines)


def json_to_text(raw: str) -> str:
    """Flattened JSON. Lines before the first value (an element chunk's title and caption)
    are kept as they are."""
    start = re.search(r"^\s*[\[{]", raw, re.M)
    prefix, body = (raw[:start.start()], raw[start.start():]) if start else ("", raw)
    try:
        text = "\n".join(_flatten(v) for v in _load_all(body))
    except ValueError:
        return raw  # invalid JSON or a cut chunk: index the text as it is
    prefix = _FENCE_RE.sub("", prefix).strip()
    return f"{prefix}\n{text}" if prefix else text


def json_is_valid(raw: str) -> bool:
    try:
        _load_all(raw)
        return True
    except ValueError:
        return False


_JSON_KEYS = {"table": "table", "chart": "chart", "graph": "chart", "figure": "chart"}
_TITLE_KEYS = ("title", "section_title", "heading", "document_title")


def _json_kind(node, key: str) -> str | None:
    """table | chart | None. ``key`` is the key the node sits under."""
    if not isinstance(node, (dict, list)) or not node:
        return None
    if isinstance(node, dict):
        declared = str(node.get("type", "")).lower()
        if "rows" in node or "table" in declared:
            return "table"
        if "chart_id" in node or "chart" in declared or "graph" in declared:
            return "chart"
    return _JSON_KEYS.get(key.lower())


def _has_parts(node, key: str) -> bool:
    """True if the node holds a table, a chart or a list of objects, so it must be split."""
    if _json_kind(node, key):
        return True
    if isinstance(node, dict):
        return any(_has_parts(v, k) for k, v in node.items())
    return isinstance(node, list) and any(isinstance(v, (dict, list)) for v in node)


def _json_elements(raw: str) -> list[Element]:
    """Tables and charts become elements; everything else becomes text, in page order.
    Nothing is dropped, whatever schema the model chose for the page."""
    try:
        values = _load_all(raw)
    except ValueError:
        return [Element("text", raw)]
    out: list[Element] = []

    def dump(node) -> str:
        return json.dumps(node, ensure_ascii=False, indent=1)

    def walk(node, key: str, title: str | None) -> None:
        kind = _json_kind(node, key)
        if kind:
            caption = None
            if isinstance(node, dict):
                name = next((k for k in ("title", "caption") if isinstance(node.get(k), str)), None)
                if name and len(node) > 1:
                    caption = node[name]
                    node = {k: v for k, v in node.items() if k != name}
            out.append(Element(kind, dump(node), title=title, caption=caption))
        elif isinstance(node, dict):
            title = next((node[k] for k in _TITLE_KEYS if isinstance(node.get(k), str)), title)
            plain: dict = {}
            for k, v in node.items():
                if _has_parts(v, k):
                    if plain:
                        out.append(Element("text", dump(plain), title=title))
                        plain = {}
                    walk(v, k, title)
                else:
                    plain[k] = v
            if plain:
                out.append(Element("text", dump(plain), title=title))
        elif isinstance(node, list) and _has_parts(node, key):
            for item in node:  # items of "tables" are each a "table"
                walk(item, key[:-1] if key.lower().endswith("s") else "", title)
        else:
            out.append(Element("text", dump(node), title=title))

    for value in values:
        walk(value, "", None)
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
    raw = clean_raw(raw, fmt)
    if fmt == "markdown" or fmt == "text":
        return _md_elements(raw)
    if fmt == "html":
        return _html_elements(raw)
    if fmt == "json":
        return _json_elements(raw)
    raise ValueError(f"unknown format {fmt!r}")
