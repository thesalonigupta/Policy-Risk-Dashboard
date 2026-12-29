"""Find the core firms' comment letters on Regulations.gov and write data/public/comment_letters.csv.

Run: python fetch_comments.py
Needs a free key from https://api.data.gov/signup/ in REGULATIONS_GOV_API_KEY (or a proxy that adds it).
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests

from analysis import comments

API = "https://api.regulations.gov/v4/comments"


def search(session, phrase: str) -> list[dict]:
    out, page = [], 1
    while True:
        r = session.get(API, params={"filter[searchTerm]": f'"{phrase}"', "sort": "-postedDate",
                                     "page[size]": 250, "page[number]": page}, timeout=90)
        r.raise_for_status()
        data = r.json()
        out += data["data"]
        if not data["meta"].get("hasNextPage"):
            if data["meta"].get("totalElements", 0) > len(out):
                print(f"{phrase}: only the newest {len(out)} of {data['meta']['totalElements']} mentions were searched")
            return out
        page += 1
        time.sleep(1)


def main():
    s = requests.Session()
    key = os.environ.get("REGULATIONS_GOV_API_KEY")
    if key:
        s.headers["X-Api-Key"] = key
    out = pd.concat([comments.filed_by(search(s, phrase), firm) for firm, (phrase, _) in comments.FIRMS.items()],
                    ignore_index=True)
    out.to_csv(Path(__file__).parent / "data" / "public" / "comment_letters.csv", index=False)
    print(out.groupby("firm").size())


if __name__ == "__main__":
    main()
