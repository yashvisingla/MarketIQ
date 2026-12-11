"""Loading and cleaning the raw marketing data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RENAME_COLUMNS = {"c_date": "date", "mark_spent": "spend"}
REQUIRED_COLUMNS = {
    "c_date", "campaign_name", "category", "impressions",
    "mark_spent", "clicks", "leads", "orders", "revenue",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw marketing CSV and check that the expected columns exist."""
    df = pd.read_csv(path, parse_dates=["c_date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise names and add marketing KPIs (CTR, CPC, CPL, CPA, conversion rate, ROAS)."""
    out = df.rename(columns=RENAME_COLUMNS).copy()
    out["campaign_name"] = out["campaign_name"].str.lower().str.strip()

    out["ctr"] = out["clicks"] / out["impressions"]
    out["cpc"] = out["spend"] / out["clicks"]
    out["cpl"] = out["spend"] / out["leads"]
    out["cpa"] = out["spend"] / out["orders"]
    out["conversion_rate"] = out["orders"] / out["clicks"]
    out["roas"] = out["revenue"] / out["spend"]

    # Division by zero gives inf (e.g. cost per order when orders = 0): mark as missing
    out = out.replace([np.inf, -np.inf], np.nan)
    out["day_of_week"] = out["date"].dt.day_name()
    return out


def load_clean(path: str | Path) -> pd.DataFrame:
    """Load the raw CSV and return the cleaned DataFrame."""
    return clean(load_raw(path))
