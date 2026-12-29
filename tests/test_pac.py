import pandas as pd

from analysis import pac


def _row(**kw):
    base = dict(CMTE_ID="P1", TRANSACTION_TP="24K", MEMO_CD=None, TRANSACTION_AMT="1000", OTHER_ID="C1",
                CAND_ID=None, NAME="X", SUB_ID="1", firm="A", cycle=2024)
    return {**base, **kw}


def test_gifts_drop_memos_receipts_and_duplicates():
    rows = pd.DataFrame([_row(), _row(CAND_ID="H1"), _row(SUB_ID="2", MEMO_CD="X"), _row(SUB_ID="3", TRANSACTION_TP="15")])
    out = pac.pac_gifts(rows)
    assert len(out) == 1 and out["CAND_ID"].iloc[0] == "H1"


def test_only_campaign_committees_are_linked_to_members():
    gifts = pac.pac_gifts(pd.DataFrame([_row(), _row(SUB_ID="2", OTHER_ID="C2")]))
    cm = pd.DataFrame({"CMTE_ID": ["C1", "C2"], "CMTE_NM": ["CAMPAIGN", "LEADERSHIP"], "CMTE_TP": ["H", "Q"],
                       "CMTE_DSGN": ["P", "D"], "CAND_ID": ["H1", "H1"]})
    members = pd.DataFrame({"cand_id": ["H1"], "member": ["M"], "party": ["Democrat"], "on_banking_panel": [True]})
    out = pac.summarize(gifts, cm, members).set_index("recipient")
    assert out.loc["CAMPAIGN", "on_banking_panel"] and not out.loc["LEADERSHIP", "on_banking_panel"]
    assert out.loc["LEADERSHIP", "kind"] == "Leadership PACs"
