import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df = pd.read_csv("data/marketing_clean.csv", parse_dates=["date"])

# 1. Campaign-level summary: add up the totals first, THEN calculate ratios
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
summary = summary.sort_values("roas", ascending=False)

print(summary.round(2).to_string(index=False))
summary.to_csv("outputs/campaign_summary.csv", index=False)

# 2. Chart: ROAS by campaign (the red line at 1.0 is break-even)
plt.figure(figsize=(10, 6))
sns.barplot(data=summary, x="roas", y="campaign_name", hue="category", dodge=False)
plt.axvline(1.0, color="red", linestyle="--", label="Break-even")
plt.title("Return on Ad Spend by Campaign (Feb 2021)")
plt.xlabel("ROAS (revenue / spend)")
plt.ylabel("")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/roas_by_campaign.png", dpi=150)
plt.close()

# 3. Chart: daily spend vs revenue trend
daily = df.groupby("date")[["spend", "revenue"]].sum()
daily.plot(figsize=(10, 5), title="Daily Spend vs Revenue")
plt.ylabel("Amount")
plt.tight_layout()
plt.savefig("outputs/daily_trend.png", dpi=150)
plt.close()

print("\nCharts saved in the outputs folder.")