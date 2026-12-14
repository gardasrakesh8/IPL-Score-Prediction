
import pandas as pd

file_path = "processed_data/ipl_features.csv"

print("========== FEATURE VERIFICATION ==========")

# 1. Load processed dataset
df = pd.read_csv(file_path)

print("\n1. DATASET INFORMATION")
print("Shape:", df.shape)
print("Total rows:", len(df))
print("Total columns:", len(df.columns))

# 2. Check columns
print("\n2. AVAILABLE COLUMNS")
print(df.columns.tolist())

# 3. Check missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

# 4. Check duplicate records
print("\n4. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

# 5. Check numerical statistics
print("\n5. NUMERICAL STATISTICS")
print(df.describe())

# 6. Check important feature ranges
print("\n6. FEATURE CHECKS")

print("Minimum current score:", df["current_score"].min())
print("Minimum final score:", df["final_score"].min())

print("Minimum overs completed:", df["overs_completed"].min())
print("Maximum overs completed:", df["overs_completed"].max())

print("Minimum wickets lost:", df["wickets_lost"].min())
print("Maximum wickets lost:", df["wickets_lost"].max())

print("Minimum run rate:", df["current_run_rate"].min())

# 7. Check invalid records
print("\n7. INVALID DATA CHECKS")

print("Current score greater than final score:",
      (df["current_score"] > df["final_score"]).sum())

print("Negative current scores:",
      (df["current_score"] < 0).sum())

print("Negative final scores:",
      (df["final_score"] < 0).sum())

print("Wickets greater than 10:",
      (df["wickets_lost"] > 10).sum())

print("Missing venues:", df["venue"].isnull().sum())

# 8. Display sample records
print("\n8. FIRST 10 RECORDS")
print(df.head(10).to_string(index=False))

print("\n========== VERIFICATION COMPLETED ==========")
