"""Fed capital requirements for large banks, read from the text of the annual "Large Bank Capital Requirements" report.

Each firm's row is: minimum CET1, stress capital buffer (set from the stress test), G-SIB surcharge, total.
"""
import re

PARTS = ["minimum", "scb", "gsib", "total"]


def parse_row(text: str, legal_name: str) -> dict:
    """The firm's four percentages. Raises if the row is missing or the parts do not add up to the total."""
    m = re.search(rf"^\s*(?:The )?{re.escape(legal_name)}" + r"\s+(\d+\.\d)" * 4, text, re.MULTILINE)
    if not m:
        raise ValueError(f"No capital requirement row for {legal_name}")
    row = dict(zip(PARTS, map(float, m.groups())))
    if abs(row["minimum"] + row["scb"] + row["gsib"] - row["total"]) > 0.05:
        raise ValueError(f"Parts do not add up for {legal_name}: {row}")
    return row
