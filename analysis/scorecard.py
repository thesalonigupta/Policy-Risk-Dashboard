"""One-firm view that pulls together what the other tabs measure.

No composite score on purpose: any weighting of dollars, word counts and returns would be arbitrary.
A value of None means the data does not cover that firm, which is not the same as zero.
"""
import pandas as pd

from analysis import filings


def giving_and_lobbying(firm: str, employer_year: pd.DataFrame, lobbying: pd.DataFrame) -> dict:
    """Employee donations and company lobbying, compared over the years present in both tables."""
    d = employer_year[employer_year["employer"] == firm]
    l = lobbying[lobbying["firm"] == firm]
    years = sorted(set(d["year"]) & set(l["year"]))
    if not years:
        return {"years": [], "donations": None, "lobbying": None, "ratio": None}
    donations = float(d[d["year"].isin(years)]["total"].sum())
    spend = float(l[l["year"].isin(years)]["spend"].sum())
    return {"years": [int(y) for y in years], "donations": donations, "lobbying": spend,
            "ratio": spend / donations if donations else None}


def filing_language(firm: str, scored: pd.DataFrame) -> pd.DataFrame:
    """Latest score per risk category and its change from the firm's previous filing."""
    f = scored[scored["company"] == firm].sort_values("year")
    if f.empty:
        return pd.DataFrame()
    last = f.iloc[-1]
    prev = f.iloc[-2] if len(f) > 1 else None
    return pd.DataFrame([{
        "category": c, "year": int(last["year"]), "per_1k": float(last[f"{c}_per_1k"]),
        "change": None if prev is None else float(last[f"{c}_per_1k"] - prev[f"{c}_per_1k"]),
    } for c in filings.LEXICONS])


def lobbying_topics(firm: str, topics: pd.DataFrame) -> pd.DataFrame:
    """Topic shares in the latest complete year (the newest year in the file is treated as partial)."""
    years = sorted(topics["year"].unique())
    if not years:
        return pd.DataFrame()
    year = years[-2] if len(years) > 1 else years[-1]
    t = topics[(topics["firm"] == firm) & (topics["year"] == year) & (topics["activities"] > 0)]
    return t.assign(share=t["activities"] / t["total_activities"]).sort_values("share", ascending=False)


def enforcement_summary(ticker: str, events: pd.DataFrame) -> dict:
    e = events[events["ticker"] == ticker]
    return {"count": len(e), "amount": float(e["amount_usd"].sum())}
