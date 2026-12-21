from patram_ref.normalize import extract_elements, html_to_text, json_is_valid, json_to_text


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
