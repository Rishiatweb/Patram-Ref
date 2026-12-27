import pytest

from patram_ref.readers import CALLS_PER_PAGE, _calls_for, parse_stats
from patram_ref.records import PageRef, ParsedPage


def _page(mode, attempts):
    return ParsedPage(PageRef("d", 0), "patram", "markdown", mode, "text", attempts=attempts)


@pytest.mark.parametrize("mode, attempts, retried", [
    ("whole_page", 1, 0), ("whole_page", 2, 1), ("element_crop", 2, 0), ("element_crop", 3, 1), ("whole_page", None, 0)])
def test_retried_counts_only_extra_attempts(mode, attempts, retried):
    assert parse_stats([_page(mode, attempts)])["retried"] == retried


def test_calls_per_page_matches_the_calls_made():
    from PIL import Image

    class Client:
        def parse_prompt(self, fmt, mode, element=None):
            return mode

    for mode, n in CALLS_PER_PAGE.items():
        assert len(_calls_for(Client(), Image.new("RGB", (40, 40)), "markdown", mode)) == n
