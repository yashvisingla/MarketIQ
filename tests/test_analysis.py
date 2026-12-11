import pandas as pd
import pytest

from marketiq.analysis import campaign_summary


def test_roas_uses_totals_not_average_of_daily_roas():
    df = pd.DataFrame({
        "campaign_name": ["a", "a"],
        "category": ["social", "social"],
        "spend": [1.0, 99.0],
        "revenue": [10.0, 99.0],   # daily ROAS 10 and 1
        "orders": [1, 1],
        "clicks": [1, 1],
        "impressions": [1, 1],
    })
    summary = campaign_summary(df)
    assert summary.loc[0, "roas"] == pytest.approx(109 / 100)  # not (10 + 1) / 2


def test_summary_is_sorted_by_roas_descending():
    df = pd.DataFrame({
        "campaign_name": ["low", "high"],
        "category": ["social", "search"],
        "spend": [100.0, 100.0],
        "revenue": [50.0, 400.0],
        "orders": [1, 1],
        "clicks": [1, 1],
        "impressions": [1, 1],
    })
    summary = campaign_summary(df)
    assert summary["campaign_name"].tolist() == ["high", "low"]
    assert summary.loc[1, "profit"] == pytest.approx(-50.0)
