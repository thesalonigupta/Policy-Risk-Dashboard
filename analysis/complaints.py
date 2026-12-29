"""Counts from the CFPB Consumer Complaint Database search API.

With size=0 the API returns totals and breakdowns, no individual complaints. A complaint is what a consumer
reported, not a finding that the firm did anything wrong.
"""
import pandas as pd

DIMENSIONS = {"product": "product", "issue": "issue", "company_response": "response", "timely": "timely"}
RELIEF = ["Closed with monetary relief", "Closed with non-monetary relief"]


def parse(payload: dict, firm: str, year: int) -> pd.DataFrame:
    """Long table of counts: one `total` row, then one row per category of each dimension."""
    rows = [(firm, year, "total", "All", payload["hits"]["total"]["value"])]
    for key, name in DIMENSIONS.items():
        for b in payload["aggregations"][key][key]["buckets"]:
            rows.append((firm, year, name, b.get("key_as_string", b["key"]), b["doc_count"]))
    return pd.DataFrame(rows, columns=["firm", "year", "dimension", "category", "complaints"])


def relief_share(rows: pd.DataFrame) -> float | None:
    """Share of closed complaints closed with money or other relief. Open ones are left out."""
    r = rows[(rows["dimension"] == "response") & rows["category"].str.startswith("Closed")]
    total = r["complaints"].sum()
    if not total:
        return None
    return float(r.loc[r["category"].isin(RELIEF), "complaints"].sum() / total)
