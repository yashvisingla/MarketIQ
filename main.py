"""Run the full MarketIQ pipeline: clean data, analyse, fit curves, optimise budget."""
from __future__ import annotations

import argparse
from pathlib import Path

from marketiq.analysis import campaign_summary
from marketiq.curves import fit_response_curves
from marketiq.data import load_clean
from marketiq.optimizer import optimize_budget
from marketiq.plots import plot_allocation, plot_daily_trend, plot_roas


def main() -> None:
    parser = argparse.ArgumentParser(description="MarketIQ budget optimiser")
    parser.add_argument("--data", default="data/marketing.csv", help="path to the raw CSV")
    parser.add_argument("--out", default="outputs", help="folder for results")
    parser.add_argument("--min-factor", type=float, default=0.5)
    parser.add_argument("--max-factor", type=float, default=1.5)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = load_clean(args.data)
    df.to_csv("data/marketing_clean.csv", index=False)

    summary = campaign_summary(df)
    summary.to_csv(out / "campaign_summary.csv", index=False)
    plot_roas(summary, out / "roas_by_campaign.png")
    plot_daily_trend(df, out / "daily_trend.png")

    curves = fit_response_curves(df)
    curves.to_csv(out / "response_curves.csv", index=False)

    result = optimize_budget(summary, curves, args.min_factor, args.max_factor)
    result.allocation.to_csv(out / "optimized_budget.csv", index=False)
    plot_allocation(result.allocation, out / "budget_allocation.png")

    print(summary.round(2).to_string(index=False))
    print()
    print(result.allocation.round(2).to_string(index=False))
    print(f"\nOptimiser success: {result.success}")
    print(f"Budget (unchanged): {result.total_budget:,.0f}")
    print(f"Revenue before:     {result.revenue_before:,.0f}")
    print(f"Revenue after:      {result.revenue_after:,.0f} ({result.uplift_pct:+.1f}%)")


if __name__ == "__main__":
    main()
