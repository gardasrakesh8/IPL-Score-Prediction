
import pandas as pd
from pathlib import Path

print("========== IPL FEATURE ENGINEERING ==========")

# 1. Load datasets
deliveries = pd.read_csv("cleaned_data/deliveries_cleaned.csv")
matches = pd.read_csv("dataset/matches.csv")

# 2. Prepare required columns
deliveries["over"] = pd.to_numeric(deliveries["over"], errors="coerce")
deliveries["total_runs"] = pd.to_numeric(
    deliveries["total_runs"], errors="coerce"
)

deliveries = deliveries.dropna(
    subset=["matchId", "inning", "over", "total_runs"]
)

# 3. Consider normal innings only
deliveries = deliveries[deliveries["inning"].isin([1, 2])].copy()

# 4. Calculate wicket events
deliveries["wicket_event"] = (
    deliveries["dismissal_kind"].notna()
    & (deliveries["dismissal_kind"] != "retired hurt")
).astype(int)

# 5. Calculate final score for each innings
final_scores = (
    deliveries.groupby(["matchId", "inning"])["total_runs"]
    .sum()
    .reset_index()
    .rename(columns={"total_runs": "final_score"})
)

# 6. Group delivery data by over
over_data = (
    deliveries.groupby(
        ["matchId", "inning", "over", "batting_team", "bowling_team"]
    )
    .agg(
        runs_in_over=("total_runs", "sum"),
        wickets_in_over=("wicket_event", "sum")
    )
    .reset_index()
)

# 7. Sort overs
over_data = over_data.sort_values(
    ["matchId", "inning", "over"]
)

# 8. Calculate cumulative statistics
group_columns = ["matchId", "inning"]

over_data["current_score"] = (
    over_data.groupby(group_columns)["runs_in_over"].cumsum()
)

over_data["wickets_lost"] = (
    over_data.groupby(group_columns)["wickets_in_over"].cumsum()
)

# 9. Calculate overs completed
over_data["overs_completed"] = over_data["over"] + 1

# 10. Calculate current run rate
over_data["current_run_rate"] = (
    over_data["current_score"] / over_data["overs_completed"]
)

# 11. Calculate last 5 over runs
over_data["last_5_over_runs"] = (
    over_data.groupby(group_columns)["runs_in_over"]
    .transform(lambda x: x.rolling(5, min_periods=1).sum())
)

# 12. Calculate remaining wickets
over_data["wickets_remaining"] = 10 - over_data["wickets_lost"]

# 13. Add final score
features = over_data.merge(
    final_scores,
    on=["matchId", "inning"],
    how="inner"
)

# 14. Add venue information
match_info = matches[["matchId", "venue"]].drop_duplicates(
    subset=["matchId"]
)

features = features.merge(
    match_info,
    on="matchId",
    how="left"
)

# 15. Keep useful prediction points
# Predict after 5 to 19 completed overs
features = features[
    (features["overs_completed"] >= 5)
    & (features["overs_completed"] <= 19)
].copy()

# 16. Remove rows with missing required values
features = features.dropna(
    subset=[
        "batting_team",
        "bowling_team",
        "venue",
        "current_score",
        "current_run_rate",
        "final_score"
    ]
)

# 17. Save feature dataset
Path("processed_data").mkdir(exist_ok=True)

features.to_csv(
    "processed_data/ipl_features.csv",
    index=False
)

print("\nFeature engineering completed!")

print("\nFinal dataset shape:", features.shape)

print("\nGenerated features:")
print(features.columns.tolist())

print("\nFirst 5 records:")
print(features.head())

print("\nSaved successfully:")
print("processed_data/ipl_features.csv")
