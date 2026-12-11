"""Budget optimisation: reallocate a fixed budget to maximise predicted revenue."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class OptimizationResult:
    """Outcome of a budget optimisation run."""

    allocation: pd.DataFrame
    total_budget: float
    revenue_before: float
    revenue_after: float
    success: bool

    @property
    def uplift_pct(self) -> float:
        """Predicted revenue change, in percent."""
        return (self.revenue_after / self.revenue_before - 1) * 100


def optimize_budget(
    summary: pd.DataFrame,
    curves: pd.DataFrame,
    min_factor: float = 0.5,
    max_factor: float = 1.5,
) -> OptimizationResult:
    """Find the spend split that maximises predicted revenue at a fixed total budget.

    Each campaign's spend can move between min_factor and max_factor times its
    current level. Predicted revenue = current revenue * k^b, where k is the
    spend multiplier and b the (capped at 1) diminishing-returns exponent.
    """
    if not 0 <= min_factor <= 1 <= max_factor:
        raise ValueError("Need 0 <= min_factor <= 1 <= max_factor")

    data = summary[["campaign_name", "spend", "revenue"]].merge(
        curves[["campaign_name", "b"]], on="campaign_name"
    )
    if data.empty:
        raise ValueError("No campaigns have both a summary and a fitted curve")
    data["b"] = data["b"].clip(upper=1.0)  # assume no increasing returns

    spend = data["spend"].to_numpy()
    revenue = data["revenue"].to_numpy()
    b = data["b"].to_numpy()
    total_budget = float(spend.sum())

    # Scaled to about 1 so the solver converges reliably
    def objective(k: np.ndarray) -> float:
        return -float(np.sum(revenue * k ** b) / revenue.sum())

    constraint = {"type": "eq", "fun": lambda k: np.sum(spend * k) / total_budget - 1}
    result = minimize(
        objective,
        x0=np.ones(len(spend)),
        method="SLSQP",
        bounds=[(min_factor, max_factor)] * len(spend),
        constraints=constraint,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    data["new_spend"] = spend * result.x
    data["new_revenue"] = revenue * result.x ** b
    data["spend_change_pct"] = (result.x - 1) * 100
    data["revenue_change"] = data["new_revenue"] - data["revenue"]
    data = data.sort_values("spend_change_pct", ascending=False).reset_index(drop=True)

    return OptimizationResult(
        allocation=data,
        total_budget=total_budget,
        revenue_before=float(revenue.sum()),
        revenue_after=float(data["new_revenue"].sum()),
        success=bool(result.success),
    )
