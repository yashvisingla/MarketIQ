"""Campaign-level performance summary."""
from __future__ import annotations

import pandas as pd


def campaign_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Total spend and revenue per campaign, with ROAS, CPA and profit.

    Totals are added up first and ratios calculated afterwards, so large days
    carry more weight than small ones.
    """
    summary = df.groupby(["campaign_name", "category"], as_index=False).agg(
        spend=("spend", "sum"),
        revenue=("revenue", "sum"),
        orders=("orders", "sum"),
        clicks=("clicks", "sum"),
        impressions=("impressions", "sum"),
    )
    summary["roas"] = summary["revenue"] / summary["spend"]
    summary["cpa"] = summary["spend"] / summary["orders"]
    summary["profit"] = summary["revenue"] - summary["spend"]
    return summary.sort_values("roas", ascending=False).reset_index(drop=True)
