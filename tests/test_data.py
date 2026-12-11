import numpy as np
import pandas as pd
import pytest

from marketiq.data import clean, load_raw


def make_raw() -> pd.DataFrame:
    return pd.DataFrame({
        "c_date": pd.to_datetime(["2021-02-01", "2021-02-02"]),
        "campaign_name": ["facebOOK_tier2 ", "google_hot"],
        "category": ["social", "search"],
        "impressions": [1000, 2000],
        "mark_spent": [100.0, 200.0],
        "clicks": [10, 20],
        "leads": [2, 0],
        "orders": [1, 0],
        "revenue": [300.0, 0.0],
    })


def test_clean_renames_columns_and_standardises_names():
    df = clean(make_raw())
    assert "spend" in df.columns and "date" in df.columns
    assert "mark_spent" not in df.columns
    assert df["campaign_name"].tolist() == ["facebook_tier2", "google_hot"]


def test_clean_calculates_roas():
    df = clean(make_raw())
    assert df.loc[0, "roas"] == pytest.approx(3.0)  # 300 / 100


def test_clean_marks_division_by_zero_as_missing():
    df = clean(make_raw())
    assert np.isnan(df.loc[1, "cpa"])  # 200 / 0 orders
    assert not np.isinf(df.select_dtypes("number")).any().any()


def test_load_raw_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"c_date": ["2021-02-01"], "revenue": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_raw(path)
