import pandas as pd

# 1. Load the CSV file into a DataFrame (a table in memory)
df = pd.read_csv("data/marketing.csv")

# 2. How big is the dataset? (rows, columns)
print("Shape:", df.shape)

# 3. Look at the first 5 rows
print("\nFirst 5 rows:")
print(df.head())

# 4. Column names and data types
print("\nColumn info:")
df.info()

# 5. Missing values per column
print("\nMissing values:")
print(df.isnull().sum())

# 6. Basic statistics for the numeric columns
print("\nSummary statistics:")
print(df.describe())