"""Where each firm's employee-funded PAC sends its money, from FEC bulk files.

`pas2` and `oth` are pipe-delimited files without headers. A PAC's own reports appear with its id in the first
column and the recipient committee in OTHER_ID. Some rows are in both files, so they are de-duplicated on SUB_ID.
"""
import pandas as pd

BASE_COLS = ["CMTE_ID", "AMNDT_IND", "RPT_TP", "TRANSACTION_PGI", "IMAGE_NUM", "TRANSACTION_TP", "ENTITY_TP", "NAME",
             "CITY", "STATE", "ZIP_CODE", "EMPLOYER", "OCCUPATION", "TRANSACTION_DT", "TRANSACTION_AMT", "OTHER_ID"]
TAIL_COLS = ["TRAN_ID", "FILE_NUM", "MEMO_CD", "MEMO_TEXT", "SUB_ID"]
PAS2_COLS = BASE_COLS + ["CAND_ID"] + TAIL_COLS
OTH_COLS = BASE_COLS + TAIL_COLS
CM_COLS = ["CMTE_ID", "CMTE_NM", "TRES_NM", "CMTE_ST1", "CMTE_ST2", "CMTE_CITY", "CMTE_ST", "CMTE_ZIP", "CMTE_DSGN",
           "CMTE_TP", "CMTE_PTY_AFFILIATION", "CMTE_FILING_FREQ", "ORG_TP", "CONNECTED_ORG_NM", "CAND_ID"]
GIVING_TYPES = {"24K", "24Z"}   # contributions and in-kind contributions to other committees


def recipient_kind(cmte_type: str, designation: str) -> str:
    if cmte_type in ("H", "S", "P"):
        return "Candidate campaigns"
    if cmte_type in ("X", "Y", "Z"):
        return "Party committees"
    if designation == "D":
        return "Leadership PACs"
    return "Other PACs and committees"


def pac_gifts(rows: pd.DataFrame) -> pd.DataFrame:
    """Contributions made by the PACs: giving types only, no memo lines, each SUB_ID once."""
    r = rows[rows["TRANSACTION_TP"].isin(GIVING_TYPES) & (rows["MEMO_CD"].fillna("") != "X")]
    # pas2 rows carry CAND_ID and oth rows do not, so keep the copy that has it
    r = r.sort_values("CAND_ID", na_position="last").drop_duplicates("SUB_ID")
    return r.assign(amount=pd.to_numeric(r["TRANSACTION_AMT"], errors="coerce")).dropna(subset=["amount"])


def summarize(gifts: pd.DataFrame, committees: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """One row per firm and recipient. `gifts` needs firm and cycle; `members` has cand_id, member, party,
    on_banking_panel. A recipient is linked to a member only through an FEC candidate id, never by name."""
    cm = committees.drop_duplicates("CMTE_ID").set_index("CMTE_ID")
    g = gifts.copy()
    for col, src in [("recipient", "CMTE_NM"), ("tp", "CMTE_TP"), ("dsgn", "CMTE_DSGN"), ("cm_cand", "CAND_ID")]:
        g[col] = g["OTHER_ID"].map(cm[src])
    g["recipient"] = g["recipient"].fillna(g["NAME"])
    g["kind"] = [recipient_kind(t, d) for t, d in zip(g["tp"], g["dsgn"])]
    g["cand_id"] = g["CAND_ID"].fillna(g["cm_cand"])
    # leadership and other PACs are not a member's campaign, so they are never linked
    g.loc[g["kind"] != "Candidate campaigns", "cand_id"] = None
    out = (g.groupby(["firm", "cycle", "recipient", "kind", "cand_id"], dropna=False)
           .agg(amount=("amount", "sum"), gifts=("amount", "size")).reset_index())
    out = out.merge(members.drop_duplicates("cand_id"), on="cand_id", how="left")
    out["on_banking_panel"] = out["on_banking_panel"].fillna(False).astype(bool)
    return out.drop(columns="cand_id").sort_values(["firm", "cycle", "amount"], ascending=[True, True, False])
