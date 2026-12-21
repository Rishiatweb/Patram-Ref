from patram_ref.chunk import chunk_pages
from patram_ref.records import PageRef, ParsedPage

MD = """# Revenue

Revenue grew strongly this year across all segments.

Table 3: Revenue by segment (₹ crore)

| Segment | 2024 | 2025 |
| --- | --- | --- |
| Retail | 10 | 12 |
| Corporate | 20 | 25 |

## Outlook

We expect growth to continue.
"""


def _page(raw, fmt="markdown"):
    return ParsedPage(PageRef("doc", 4, "5"), "patram", fmt, "whole_page", raw)


def test_page_strategy_one_chunk():
    chunks = chunk_pages([_page(MD)], {"strategy": "page", "max_tokens": 512})
    assert len(chunks) == 1 and chunks[0].refs[0].page_index == 4


def test_fixed_strategy_windows_stay_on_page():
    chunks = chunk_pages([_page("word " * 2000)], {"strategy": "fixed", "max_tokens": 100, "overlap_tokens": 10})
    assert len(chunks) > 5
    assert all(c.refs == [PageRef("doc", 4, "5")] for c in chunks)


def test_element_strategy_table_keeps_title_and_caption():
    cfg = {"strategy": "element", "max_tokens": 512, "overlap_tokens": 0, "element_keep": ["title", "caption", "headers"]}
    chunks = chunk_pages([_page(MD)], cfg)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert "Section: Revenue" in tables[0].text and "Table 3" in tables[0].text
    assert "| Retail | 10 | 12 |" in tables[0].text


def test_element_strategy_split_table_repeats_header_only_when_kept():
    rows = "\n".join(f"| row{i} | {i} | {i + 1} |" for i in range(200))
    raw = "| Segment | 2024 | 2025 |\n| --- | --- | --- |\n" + rows
    base = {"strategy": "element", "max_tokens": 200, "overlap_tokens": 0}
    kept = [c for c in chunk_pages([_page(raw)], {**base, "element_keep": ["headers"]}) if c.kind == "table"]
    dropped = [c for c in chunk_pages([_page(raw)], {**base, "element_keep": []}) if c.kind == "table"]
    assert len(kept) > 1 and all("| Segment |" in c.text for c in kept)
    assert "| Segment |" in dropped[0].text and not any("| Segment |" in c.text for c in dropped[1:])


def test_failed_pages_are_skipped():
    bad = _page("")
    bad.ok = False
    assert chunk_pages([bad], {"strategy": "page", "max_tokens": 512}) == []
