import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Settings you can change
MIN_FACTOR = 0.5   # a campaign's budget can fall to 50% of its current level
MAX_FACTOR = 1.5   # ...or rise to 150%

# 1. Current performance per campaign (from the cleaned data) + fitted curves
df = pd.read_csv("data/marketing_clean.csv", parse_dates=["date"])
current = df.groupby("campaign_name", as_index=False).agg(
    spend=("spend", "sum"), revenue=("revenue", "sum")
)
curves = pd.read_csv("outputs/response_curves.csv")[["campaign_name", "b"]]
data = current.merge(curves, on="campaign_name")

# Assume no increasing returns: cap b at 1
data["b"] = data["b"].clip(upper=1.0)

S = data["spend"].to_numpy()      # current spend
R = data["revenue"].to_numpy()    # current revenue
b = data["b"].to_numpy()          # diminishing-returns exponent
total_budget = S.sum()

# 2. Decision variable k = spend multiplier per campaign (1.0 = no change)
#    Predicted revenue = current revenue * k^b
#    (both functions are scaled to about 1 so the solver converges reliably)
def neg_total_revenue(k):
    return -np.sum(R * k ** b) / R.sum()

constraints = {"type": "eq", "fun": lambda k: np.sum(S * k) / total_budget - 1}
bounds = [(MIN_FACTOR, MAX_FACTOR)] * len(S)

result = minimize(
    neg_total_revenue, x0=np.ones(len(S)),
    method="SLSQP", bounds=bounds, constraints=constraints,
    options={"ftol": 1e-12, "maxiter": 500},
)
print("Optimiser success:", result.success)

# 3. Build the before/after comparison
data["new_spend"] = S * result.x
data["new_revenue"] = R * result.x ** b
data["spend_change_pct"] = (result.x - 1) * 100
data["revenue_change"] = data["new_revenue"] - data["revenue"]
data = data.sort_values("spend_change_pct", ascending=False)

print(data.round(2).to_string(index=False))
old_rev, new_rev = R.sum(), data["new_revenue"].sum()
print(f"\nBudget (unchanged): {total_budget:,.0f}")
print(f"Revenue before: {old_rev:,.0f}")
print(f"Revenue after:  {new_rev:,.0f}  ({(new_rev / old_rev - 1) * 100:+.1f}%)")
data.to_csv("outputs/optimized_budget.csv", index=False)

# 4. Chart: current vs recommended spend
x = np.arange(len(data))
plt.figure(figsize=(11, 6))
plt.bar(x - 0.2, data["spend"], width=0.4, label="Current spend")
plt.bar(x + 0.2, data["new_spend"], width=0.4, label="Recommended spend")
plt.xticks(x, data["campaign_name"], rotation=45, ha="right")
plt.ylabel("Spend")
plt.title("Current vs Recommended Budget Allocation")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/budget_allocation.png", dpi=150)
plt.close()