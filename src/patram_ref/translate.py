"""Hindi -> English query translation for E5 (``answer.query_translation: indictrans2``).

TODO(day 4): implement with IndicTrans2 (ai4bharat/indictrans2-indic-en-1B) via
IndicTransToolkit. Cache translations to data/translations/ so runs are reproducible, and
report translation latency as part of query cost.
"""

from __future__ import annotations


def translate_query(text: str, src_lang: str, method: str) -> str:
    if src_lang == "en" or not method:
        return text
    raise NotImplementedError(f"query translation {method!r} not implemented yet (E5)")
