import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("data/marketing_clean.csv", parse_dates=["date"])

# Keep days with real spend and real revenue (the log of 0 is undefined)
fit_df = df[(df["spend"] > 0) & (df["revenue"] > 0)]

# Fit revenue = a * spend^b for each campaign, using a straight line on log-log scale:
# log(revenue) = log(a) + b * log(spend)
results = []
for name, g in fit_df.groupby("campaign_name"):
    res = stats.linregress(np.log(g["spend"]), np.log(g["revenue"]))
    results.append({
        "campaign_name": name,
        "a": np.exp(res.intercept),
        "b": res.slope,
        "r2": res.rvalue ** 2,
        "days_used": len(g),
    })

curves = pd.DataFrame(results).sort_values("b", ascending=False)
print(curves.round(3).to_string(index=False))
curves.to_csv("outputs/response_curves.csv", index=False)

# Plot spend vs revenue with the fitted curve for every campaign
names = curves["campaign_name"].tolist()
fig, axes = plt.subplots(3, 4, figsize=(18, 11))
for ax, name in zip(axes.flat, names):
    g = fit_df[fit_df["campaign_name"] == name]
    p = curves[curves["campaign_name"] == name].iloc[0]
    x = np.linspace(g["spend"].min(), g["spend"].max(), 100)
    ax.scatter(g["spend"], g["revenue"], alpha=0.6, s=18)
    ax.plot(x, p["a"] * x ** p["b"], color="red")
    ax.set_title(f"{name}  (b={p['b']:.2f})", fontsize=10)
    ax.set_xlabel("Spend")
    ax.set_ylabel("Revenue")
for ax in axes.flat[len(names):]:
    ax.axis("off")
plt.suptitle("Spend vs Revenue by Campaign (red = fitted response curve)", fontsize=14)
plt.tight_layout()
plt.savefig("outputs/response_curves.png", dpi=130)
plt.close()
print("\nSaved outputs/response_curves.csv and outputs/response_curves.png")