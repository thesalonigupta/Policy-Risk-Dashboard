from analysis import complaints


def _payload(responses):
    agg = lambda key, pairs: {key: {"buckets": [{"key": k, "doc_count": n} for k, n in pairs]}}
    return {"hits": {"total": {"value": sum(n for _, n in responses)}},
            "aggregations": {"product": agg("product", [("Credit card", 4)]), "issue": agg("issue", []),
                             "company_response": agg("company_response", responses),
                             "timely": agg("timely", [("Yes", 4)])}}


def test_parse_gives_a_total_row_and_categories():
    out = complaints.parse(_payload([("Closed with explanation", 4)]), "A", 2025)
    assert out.query("dimension == 'total'")["complaints"].tolist() == [4]
    assert out.query("dimension == 'product'")["category"].tolist() == ["Credit card"]


def test_relief_share_ignores_open_complaints():
    out = complaints.parse(_payload([("Closed with monetary relief", 1), ("Closed with explanation", 1), ("In progress", 2)]), "A", 2025)
    assert complaints.relief_share(out) == 0.5
