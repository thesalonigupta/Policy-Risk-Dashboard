from analysis import comments


def _hit(i, title, **kw):
    return {"id": f"OCC-2026-0001-{i}", "attributes": {"title": title, "postedDate": "2026-01-02T05:00:00Z",
                                                       "agencyId": "OCC", "withdrawn": False, **kw}}


def test_keeps_only_letters_whose_title_names_the_firm():
    out = comments.filed_by([_hit("0001", "Comment from J.P. Morgan"), _hit("0002", "Comment from Jane Doe"),
                             _hit("0003", "JPMorgan Chase", withdrawn=True)], "JPMorgan Chase")
    assert out["docket"].tolist() == ["OCC-2026-0001"]
    assert out["url"].iloc[0].endswith("/comment/OCC-2026-0001-0001")


def test_a_surname_alone_is_not_goldman_sachs():
    assert comments.filed_by([_hit("0001", "Comment from Ed Goldman")], "Goldman Sachs").empty
