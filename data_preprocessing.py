
import pandas as pd
from pathlib import Path

print("========== IPL DATA CLEANING ==========")

# Create output folder
Path("cleaned_data").mkdir(exist_ok=True)

# Load original dataset
df = pd.read_csv("dataset/deliveries.csv")

print("\nOriginal dataset shape:", df.shape)

# 1. Handle missing numeric values
zero_columns = [
    "isWide",
    "isNoBall",
    "Byes",
    "LegByes",
    "Penalty"
]

for col in zero_columns:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# 2. Handle missing dismissal information
text_columns = [
    "dismissal_kind",
    "player_dismissed"
]

for col in text_columns:
    if col in df.columns:
        df[col] = df[col].fillna("None")

# 3. Remove duplicate records
duplicates = df.duplicated().sum()

print("\nDuplicate records found:", duplicates)

df = df.drop_duplicates().copy()

# 4. Convert date column
if "date" in df.columns:
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    print("Invalid dates:", df["date"].isna().sum())

# 5. Create total_runs column
if "batsman_runs" in df.columns and "extras" in df.columns:
    df["total_runs"] = (
        df["batsman_runs"] + df["extras"]
    )

# 6. Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 7. Save cleaned dataset
output_path = "cleaned_data/deliveries_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset shape:", df.shape)

print("\nCleaned dataset saved successfully!")
print("Location:", output_path)