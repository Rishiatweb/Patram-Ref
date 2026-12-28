"""Token counting for context budgets.

Counts are an estimate, four characters per token, unless a tokenizer is set. The frozen
system and every committed result use the estimate, so budgets are comparable with each other
but are not exact token counts.
"""

from __future__ import annotations

import math

_tokenizer = None


def set_tokenizer(tokenizer) -> None:
    global _tokenizer
    _tokenizer = tokenizer


def count_tokens(text: str) -> int:
    if _tokenizer is not None:
        return len(_tokenizer.encode(text, add_special_tokens=False))
    return math.ceil(len(text) / 4)
