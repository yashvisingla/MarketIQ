import pandas as pd
import numpy as np

# 1. Load the raw data, converting c_date into a real date type
df = pd.read_csv("data/marketing.csv", parse_dates=["c_date"])

# 2. Rename columns to clearer names
df = df.rename(columns={"c_date": "date", "mark_spent": "spend"})

# 3. Standardise campaign names (fixes "facebOOK_tier2")
df["campaign_name"] = df["campaign_name"].str.lower().str.strip()

# 4. Add the metrics marketers actually use
df["ctr"] = df["clicks"] / df["impressions"]        # click-through rate
df["cpc"] = df["spend"] / df["clicks"]              # cost per click
df["cpl"] = df["spend"] / df["leads"]               # cost per lead
df["cpa"] = df["spend"] / df["orders"]              # cost per order
df["conversion_rate"] = df["orders"] / df["clicks"] # clicks that became orders
df["roas"] = df["revenue"] / df["spend"]            # revenue per unit spent

# 5. Division by zero gives inf (e.g. cost per order when orders = 0). Mark those as missing.
df = df.replace([np.inf, -np.inf], np.nan)

# 6. Add time features for later analysis
df["day_of_week"] = df["date"].dt.day_name()

# 7. Save the cleaned data
df.to_csv("data/marketing_clean.csv", index=False)

# 8. Quick check
print(df.columns.tolist())
print(df.head())
print("\nCampaign names:")
print(df["campaign_name"].value_counts())
print("\nMissing values after cleaning:")
print(df.isnull().sum())