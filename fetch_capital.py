"""Download the Fed's capital requirement reports and write data/public/capital_requirements.csv.

Run: python fetch_capital.py      # needs the `pdftotext` command (poppler-utils)
"""
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import requests

from analysis import capital

BASE = "https://www.federalreserve.gov/publications/files/large-bank-capital-requirements-"
# report year -> release date in the file name; add a line when the Fed publishes a new one
REPORTS = {2022: "20220804", 2023: "20230727", 2024: "20240828", 2025: "20250829", 2026: "20260624"}
BANKS = {"Goldman Sachs": "Goldman Sachs Group, Inc.", "JPMorgan Chase": "JPMorgan Chase & Co."}   # BlackRock is not a bank


def main():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for year, stamp in REPORTS.items():
            url = f"{BASE}{stamp}.pdf"
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            pdf = Path(tmp) / f"{stamp}.pdf"
            pdf.write_bytes(r.content)
            text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
            for firm, name in BANKS.items():
                rows.append({"firm": firm, "year": year, **capital.parse_row(text, name), "url": url})
    out = pd.DataFrame(rows)
    out.to_csv(Path(__file__).parent / "data" / "public" / "capital_requirements.csv", index=False)
    print(out.drop(columns="url").to_string(index=False))


if __name__ == "__main__":
    main()
