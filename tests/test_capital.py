import pytest

from analysis import capital


def test_parse_row_handles_leading_article():
    text = "Table 1\n  The Goldman Sachs Group, Inc.     4.5    3.4    3.5    11.4\n"
    assert capital.parse_row(text, "Goldman Sachs Group, Inc.") == {"minimum": 4.5, "scb": 3.4, "gsib": 3.5, "total": 11.4}


def test_parse_row_rejects_parts_that_do_not_add_up():
    with pytest.raises(ValueError):
        capital.parse_row("JPMorgan Chase & Co.  4.5  2.5  4.5  12.5", "JPMorgan Chase & Co.")
