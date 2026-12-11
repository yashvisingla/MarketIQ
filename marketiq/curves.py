"""Response curves: how revenue changes with spend (revenue = a * spend^b)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def fit_response_curves(df: pd.DataFrame) -> pd.DataFrame:
    """Fit revenue = a * spend^b per campaign using a log-log linear regression.

    Days with zero spend or zero revenue are skipped (the log of 0 is undefined).
    Returns columns: campaign_name, a, b, r2, days_used.
    """
    usable = df[(df["spend"] > 0) & (df["revenue"] > 0)]
    rows = []
    for name, group in usable.groupby("campaign_name"):
        if len(group) < 3:
            continue
        fit = stats.linregress(np.log(group["spend"]), np.log(group["revenue"]))
        rows.append({
            "campaign_name": name,
            "a": float(np.exp(fit.intercept)),
            "b": float(fit.slope),
            "r2": float(fit.rvalue ** 2),
            "days_used": len(group),
        })
    return pd.DataFrame(rows).sort_values("b", ascending=False).reset_index(drop=True)
