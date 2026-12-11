"""Charts saved as PNG files."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, just save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_roas(summary: pd.DataFrame, path: str | Path) -> None:
    """Bar chart of ROAS by campaign with a break-even line at 1.0."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=summary, x="roas", y="campaign_name", hue="category", dodge=False)
    plt.axvline(1.0, color="red", linestyle="--", label="Break-even")
    plt.title("Return on Ad Spend by Campaign")
    plt.xlabel("ROAS (revenue / spend)")
    plt.ylabel("")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_daily_trend(df: pd.DataFrame, path: str | Path) -> None:
    """Line chart of total daily spend and revenue."""
    daily = df.groupby("date")[["spend", "revenue"]].sum()
    daily.plot(figsize=(10, 5), title="Daily Spend vs Revenue")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_allocation(allocation: pd.DataFrame, path: str | Path) -> None:
    """Current vs recommended spend per campaign."""
    x = np.arange(len(allocation))
    plt.figure(figsize=(11, 6))
    plt.bar(x - 0.2, allocation["spend"], width=0.4, label="Current spend")
    plt.bar(x + 0.2, allocation["new_spend"], width=0.4, label="Recommended spend")
    plt.xticks(x, allocation["campaign_name"], rotation=45, ha="right")
    plt.ylabel("Spend")
    plt.title("Current vs Recommended Budget Allocation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
