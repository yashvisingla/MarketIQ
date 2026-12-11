import numpy as np
import pandas as pd
import pytest

from marketiq.curves import fit_response_curves


def test_recovers_known_curve():
    spend = np.array([100.0, 200.0, 400.0, 800.0, 1600.0])
    df = pd.DataFrame({
        "campaign_name": "a",
        "spend": spend,
        "revenue": 3.0 * spend ** 0.8,   # exact power curve
    })
    curves = fit_response_curves(df)
    assert curves.loc[0, "a"] == pytest.approx(3.0, rel=1e-6)
    assert curves.loc[0, "b"] == pytest.approx(0.8, rel=1e-6)
    assert curves.loc[0, "r2"] == pytest.approx(1.0)


def test_ignores_zero_revenue_days_and_skips_tiny_campaigns():
    df = pd.DataFrame({
        "campaign_name": ["a", "a", "a", "a", "b", "b"],
        "spend": [10.0, 20.0, 40.0, 80.0, 10.0, 20.0],
        "revenue": [20.0, 0.0, 80.0, 160.0, 5.0, 10.0],
    })
    curves = fit_response_curves(df)
    assert curves["campaign_name"].tolist() == ["a"]   # b has only 2 days
    assert curves.loc[0, "days_used"] == 3             # the zero-revenue day is dropped
