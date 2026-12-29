"""Comment letters the core firms filed on proposed rules, found through the Regulations.gov API.

The search matches any comment that mentions a name, so only results whose title names the firm are kept.
Letters filed only on an agency's own site (the SEC's, for example) are not on Regulations.gov.
"""
import re

import pandas as pd

FIRMS = {   # firm -> (search phrase, pattern the comment title must match)
    "Goldman Sachs": ("Goldman Sachs", r"goldman\s+sachs"),
    "JPMorgan Chase": ("JPMorgan", r"j\.?\s?p\.?\s?morgan"),
    "BlackRock": ("BlackRock", r"\bblackrock\b"),
}
COLUMNS = ["firm", "date", "agency", "title", "docket", "url"]


def filed_by(results: list[dict], firm: str) -> pd.DataFrame:
    pattern = FIRMS[firm][1]
    rows = []
    for x in results:
        a = x["attributes"]
        if a.get("withdrawn") or not re.search(pattern, a.get("title") or "", re.I):
            continue
        rows.append({"firm": firm, "date": a["postedDate"][:10], "agency": a["agencyId"], "title": a["title"],
                     "docket": x["id"].rsplit("-", 1)[0], "url": f"https://www.regulations.gov/comment/{x['id']}"})
    return pd.DataFrame(rows, columns=COLUMNS)
