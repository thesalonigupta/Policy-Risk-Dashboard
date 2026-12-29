"""Download FEC bulk files and summarize what each core firm's PAC gave, to data/public/pac_spending.csv.

Run: python fetch_pac_spending.py            # 2024 and 2026 cycles; downloads about 800 MB into pac_cache/
"""
import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from analysis import pac

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "pac_cache"
# FEC's own bulk-download bucket (www.fec.gov/data/browse-data redirects here)
BULK = "https://cg-519a459a-0ea3-42c2-b7bc-fa1143481f74.s3-us-gov-west-1.amazonaws.com/bulk-downloads"
LEGISLATORS = "https://raw.githubusercontent.com/unitedstates/congress-legislators/gh-pages/"   # the project's own published files
FIRM_PACS = {"Goldman Sachs": r"GOLDMAN SACHS", "JPMorgan Chase": r"J\.? ?P\.? ?MORGAN", "BlackRock": r"BLACKROCK"}


def download(cycle: int, name: str) -> Path:
    dest = CACHE / f"{name}{cycle % 100:02d}.zip"
    if not dest.exists():
        CACHE.mkdir(exist_ok=True)
        with requests.get(f"{BULK}/{cycle}/{dest.name}", stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
    return dest


def read(path: Path, cols: list[str], keep=None) -> pd.DataFrame:
    """Read the largest .txt in the zip in chunks, keeping only the filer ids in `keep`."""
    with zipfile.ZipFile(path) as z:
        member = max(z.infolist(), key=lambda i: i.file_size)
        with z.open(member) as raw:
            chunks = pd.read_csv(io.TextIOWrapper(raw, encoding="latin-1"), sep="|", names=cols, dtype=str,
                                 quoting=3, chunksize=200_000)
            return pd.concat([c if keep is None else c[c["CMTE_ID"].isin(keep)] for c in chunks], ignore_index=True)


def firm_pac_ids(committees: pd.DataFrame) -> dict[str, str]:
    """committee id -> firm, for corporate PACs whose name or sponsor names the firm."""
    text = committees["CMTE_NM"].fillna("") + " / " + committees["CONNECTED_ORG_NM"].fillna("")
    out = {}
    for firm, pattern in FIRM_PACS.items():
        hit = committees[text.str.contains(pattern, case=False) & (committees["ORG_TP"] == "C")]
        for r in hit.itertuples():
            out[r.CMTE_ID] = firm
            print(f"{firm}: {r.CMTE_ID} {r.CMTE_NM}")
    return out


def banking_members() -> pd.DataFrame:
    leg = requests.get(LEGISLATORS + "legislators-current.json", timeout=90).json()
    membership = requests.get(LEGISLATORS + "committee-membership-current.json", timeout=90).json()
    panel = {m["bioguide"] for cid in ("HSBA", "SSBK") for m in membership.get(cid, [])}
    return pd.DataFrame([{"cand_id": fec, "member": L["name"].get("official_full") or L["name"]["last"],
                          "party": L["terms"][-1]["party"], "on_banking_panel": L["id"]["bioguide"] in panel}
                         for L in leg for fec in L["id"].get("fec", [])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", nargs="*", type=int, default=[2024, 2026])
    args = ap.parse_args()
    members = banking_members()
    tables = []
    for cycle in args.cycles:
        cm = read(download(cycle, "cm"), pac.CM_COLS)
        ids = firm_pac_ids(cm)
        rows = pd.concat([read(download(cycle, "pas2"), pac.PAS2_COLS, set(ids)),
                          read(download(cycle, "oth"), pac.OTH_COLS, set(ids))], ignore_index=True)
        gifts = pac.pac_gifts(rows).assign(cycle=cycle)
        gifts["firm"] = gifts["CMTE_ID"].map(ids)
        tables.append(pac.summarize(gifts, cm, members))
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(ROOT / "data" / "public" / "pac_spending.csv", index=False)
    print(out.groupby(["firm", "cycle"])["amount"].agg(["sum", "size"]))


if __name__ == "__main__":
    main()
