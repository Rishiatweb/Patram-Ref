from patram_ref.chunk import chunk_pages
from patram_ref.normalize import clean_raw, extract_elements, html_to_text, json_is_valid, json_to_text, to_index_text
from patram_ref.records import PageRef, ParsedPage
from patram_ref.tokens import count_tokens


def test_html_table_to_rows():
    html = "<h2>Fees</h2><table><tr><th>Course</th><th>Fee</th></tr><tr><td>BSc</td><td>10,000</td></tr></table>"
    text = html_to_text(html)
    assert "Course | Fee" in text and "BSc | 10,000" in text
    kinds = [e.kind for e in extract_elements(html, "html")]
    assert "table" in kinds


def test_json_flatten_and_validation():
    raw = '```json\n{"title": "Report", "rows": [{"year": 2024, "value": 5}]}\n```'
    assert json_is_valid(raw)
    text = json_to_text(raw)
    assert "rows[0].year: 2024" in text
    assert not json_is_valid("{broken")


def _chunks(raw, fmt, strategy="element"):
    page = ParsedPage(PageRef("d", 0, None), "patram", fmt, "whole_page", raw)
    return chunk_pages([page], {"strategy": strategy, "max_tokens": 512, "overlap_tokens": 64,
                                "element_keep": ["title", "caption", "headers"]})


# Shortened from real Patram 1.5 output (Economic Survey 2025-26, ch. 5).
MD = """```markdown
# Prices

**Table V. 1: Headline Inflation**

(per cent)

| State | 2024-25 |
|---|---|
| Delhi | 2.40 |

# Chart V.3: Key Metals

[Figure: Line chart showing Copper peaking at 32%.]

Table V. 2: Closing table
| a | b |
|---|---|
| 1 | 2 |
```"""
HTML = """<html><head><title>T</title><style>.s1{color:red}</style></head><body class="s1">
<h1 class="s2">Prices</h1><style>.s5{font-size:36px}</style><div class="s5">Table V. 1: Headline Inflation</div>
<style>.s6{width:100%}</style><table class="s6"><tr><style>.s7{padding:1px}</style><th class="s7">State</th></tr>
<tr><td class="s7">Delhi</td></tr></table>
<div class="s4">Chart V.3: Key Metals</div><div><img alt="Line chart: Copper > 30%, it's 32%." src="i.png" class="s7"></div>
<div>Body text.</div></body></html>"""
JSON = """```json
{"document_title": "Survey", "page_number": 206,
 "charts": [{"chart_id": "V.3", "title": "Key Metals", "data": {"Copper": "32%"}}],
 "table": {"title": "Table V. 1: Headline Inflation", "headers": ["State"], "rows": [{"State": "Delhi", "v": 2.60}]},
 "text_sections": [{"title": "Trade-off", "content": "Body text."}]}
```"""


def test_markdown_fence_bold_caption_units_and_chart_heading():
    els = extract_elements(MD, "markdown")
    t1, t2 = [e for e in els if e.kind == "table"]
    assert t1.caption == "Table V. 1: Headline Inflation\n(per cent)" and t1.title == "Prices"
    assert t2.caption == "Table V. 2: Closing table" and t2.text.endswith("| 1 | 2 |")
    chart = next(e for e in els if e.kind == "chart")
    assert chart.caption == "Chart V.3: Key Metals" and "32%" in chart.text and chart.title == "Prices"
    assert not any("```" in c.text for s in ("fixed", "page", "element") for c in _chunks(MD, "markdown", s))


def test_heading_table_of_contents_is_not_a_caption():
    els = extract_elements("# Table of Contents\n\nChapter 1", "markdown")
    assert [(e.kind, e.title) for e in els] == [("heading", "Table of Contents"), ("text", "Table of Contents")]


def test_caption_below_figure():
    els = extract_elements("[Figure: Bar chart of sales.]\n\nFigure 2: Sales\n\nText.", "markdown")
    assert [(e.kind, e.caption) for e in els] == [("chart", "Figure 2: Sales"), ("text", None)]


def test_html_css_dropped_and_chart_alt_kept():
    for s in ("fixed", "page", "element"):
        text = "\n".join(to_index_text(c.text, "html") for c in _chunks(HTML, "html", s))
        assert "font-size" not in text and "padding" not in text and "color:red" not in text
        assert "Copper > 30%, it's 32%." in text and "Body text." in text and "Delhi" in text
    els = extract_elements(HTML, "html")
    assert next(e for e in els if e.kind == "table").caption == "Table V. 1: Headline Inflation"
    chart = next(e for e in els if e.kind == "chart")
    assert chart.caption == "Chart V.3: Key Metals" and chart.title == "Prices"


def test_json_elements_keep_everything():
    els = extract_elements(JSON, "json")
    assert [e.kind for e in els] == ["text", "chart", "table", "text"]
    assert els[1].caption == "Key Metals" and els[2].caption == "Table V. 1: Headline Inflation"
    text = "\n".join(to_index_text(c.text, "json") for c in _chunks(JSON, "json"))
    for s in ("Body text.", "206", "32%", "2.60", "Key Metals", "rows[0].State: Delhi"):
        assert s in text
    assert json_is_valid(JSON + "\n\n" + JSON)  # tiles and crops give several values
    assert not json_is_valid("") and not json_is_valid('```json\n{"a": 1')


def test_repeated_tail_is_cut_on_truncated_pages_only():
    for unit, fmt in (("| | | |\n", "markdown"), ('<div class="s9"></div>\n   ', "html"), ("4/", "json")):
        raw = "Real content 1999\n" + unit * 300 + unit[:1]
        cut = clean_raw(raw, fmt, truncated=True)
        assert "Real content 1999" in cut and len(cut) < 60
        assert len(clean_raw(raw, "markdown")) > 500  # a page that ended normally keeps everything
    long_page = "\n".join(f"* Person {i}, City {i * 7}" for i in range(300))
    assert clean_raw(long_page, "markdown", truncated=True) == long_page
    assert clean_raw("<p>Text</p><style>.a{x:" + "0 0 #000, " * 200, "html", truncated=True) == "<p>Text</p>"


def _big_table(fmt):
    rows = [(f"State {i}", f"{i}.50") for i in range(200)]
    if fmt == "markdown":
        return "Table 1: Rates\n\n| State | Rate |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    if fmt == "html":
        return ("<p>Table 1: Rates</p><table><thead><tr><th>State</th><th>Rate</th></tr></thead><tbody>"
                + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</tbody></table>")
    return ('{"table": {"title": "Table 1: Rates", "unit": "per cent", "rows": ['
            + ",".join(f'{{"State": "{a}", "Rate": {b}}}' for a, b in rows) + "]}}")


def test_oversize_tables_are_split_by_rows_in_every_format():
    for fmt in ("markdown", "html", "json"):
        chunks = [c for c in _chunks(_big_table(fmt), fmt) if c.kind == "table"]
        assert len(chunks) > 1 and all(count_tokens(c.text) <= 540 for c in chunks), fmt
        assert all("Table 1: Rates" in c.text and "State" in c.text and "Rate" in c.text for c in chunks)
        text = "\n".join(to_index_text(c.text, fmt) for c in chunks)
        assert all(f"State {i}" in text and f"{i}.50" in text for i in range(200))
        if fmt == "json":
            assert all("unit: per cent" in to_index_text(c.text, fmt) for c in chunks)
