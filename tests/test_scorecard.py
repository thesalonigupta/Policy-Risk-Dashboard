import pandas as pd

from analysis import lda, scorecard


def test_giving_and_lobbying_uses_only_shared_years():
    d = pd.DataFrame({"employer": ["A", "A"], "year": [2023, 2024], "total": [100.0, 300.0]})
    l = pd.DataFrame({"firm": ["A", "A"], "year": [2024, 2025], "spend": [900.0, 5000.0]})
    out = scorecard.giving_and_lobbying("A", d, l)
    assert (out["years"], out["donations"], out["lobbying"], out["ratio"]) == ([2024], 300.0, 900.0, 3.0)


def test_uncovered_firm_is_none_not_zero():
    d = pd.DataFrame({"employer": ["A"], "year": [2024], "total": [1.0]})
    l = pd.DataFrame({"firm": ["A"], "year": [2024], "spend": [1.0]})
    assert scorecard.giving_and_lobbying("B", d, l)["donations"] is None


def test_filing_language_change_from_previous_year():
    s = pd.DataFrame({"company": ["A", "A"], "year": [2025, 2024], "AI_per_1k": [3.0, 1.0],
                      "Regulatory_per_1k": [5.0, 6.0], "Political_per_1k": [1.0, 1.0]})
    out = scorecard.filing_language("A", s).set_index("category")
    assert out.loc["AI", "change"] == 2.0 and out.loc["Regulatory", "change"] == -1.0


def test_lobbying_topics_skips_newest_year():
    t = pd.DataFrame({"firm": ["A"] * 2, "year": [2025, 2026], "topic": ["AI"] * 2,
                      "activities": [2, 9], "total_activities": [10, 10]})
    out = scorecard.lobbying_topics("A", t)
    assert list(out["year"]) == [2025] and out["share"].iloc[0] == 0.2


def test_enforcement_summary():
    e = pd.DataFrame({"ticker": ["GS", "GS", "C"], "amount_usd": [1.0, 2.0, 7.0]})
    assert scorecard.enforcement_summary("GS", e) == {"count": 2, "amount": 3.0}


def _filing(year, people):
    return {"filing_year": year, "lobbying_activities": [{"lobbyists": [
        {"lobbyist": {"first_name": f, "last_name": l}, "covered_position": j} for f, l, j in people]}]}


def test_revolving_door_carries_a_job_across_years_and_counts_people_once():
    out = lda.revolving_door([
        _filing(2023, [("Ann", "Lee", "Counsel, Senate Banking Committee"), ("Bo", "Ray", "N/A")]),
        _filing(2024, [("ANN", "LEE", ""), ("Cy", "Fox", "Attorney, SEC")]),
        _filing(2024, [("Ann", "Lee", None)]),
    ], "A").set_index("year")
    assert out.loc[2023, ["lobbyists", "former_government", "Congress"]].tolist() == [2, 1, 1]
    assert out.loc[2024, ["lobbyists", "former_government", "Financial regulator or Treasury"]].tolist() == [2, 2, 1]


def test_secretary_abbreviation_is_not_the_sec():
    out = lda.revolving_door([_filing(2024, [("Di", "Orr", "Sec. to the Mayor")])], "A")
    assert out["Financial regulator or Treasury"].iloc[0] == 0


def test_abbreviated_executive_branch_jobs_are_matched():
    for job in ["Counsel, US Dept. of Commerce", "Dir., WH Office", "Associate Director, OMB", "Specialist - FTC"]:
        out = lda.revolving_door([_filing(2024, [("A", "B", job)])], "A")
        assert out["White House or other agency"].iloc[0] == 1, job
