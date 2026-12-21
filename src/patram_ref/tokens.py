"""Token counting for context budgets.

TODO(day 1): replace the character heuristic with Patram's tokenizer
(``AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)``) once the model is
available, and measure the real image-token cost per page for ``answer.image_token_estimate``.
Budgets must be compared with the same counter across all configurations.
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
