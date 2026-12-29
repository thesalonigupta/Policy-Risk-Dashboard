"""Download yearly CFPB complaint counts for the core firms to data/public/complaints.csv.

Run: python fetch_complaints.py [--first-year 2021]
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from analysis import complaints

API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
# names exactly as the database lists them; BlackRock has no consumer products and no entry
COMPANIES = {"Goldman Sachs": "GOLDMAN SACHS BANK USA", "JPMorgan Chase": "JPMORGAN CHASE & CO."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-year", type=int, default=2021)
    ap.add_argument("--last-year", type=int, default=pd.Timestamp.today().year)
    a = ap.parse_args()
    s, frames = requests.Session(), []
    for firm, company in COMPANIES.items():
        for year in range(a.first_year, a.last_year + 1):
            r = s.get(API, params={"company": company, "date_received_min": f"{year}-01-01",
                                   "date_received_max": f"{year}-12-31", "size": 0}, timeout=120)
            r.raise_for_status()
            frames.append(complaints.parse(r.json(), firm, year))
            time.sleep(1)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(Path(__file__).parent / "data" / "public" / "complaints.csv", index=False)
    print(out[out["dimension"] == "total"].pivot(index="year", columns="firm", values="complaints"))


if __name__ == "__main__":
    main()
