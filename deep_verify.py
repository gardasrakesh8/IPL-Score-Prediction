
import pandas as pd

# Load original cleaned data and generated features
deliveries = pd.read_csv(
    "cleaned_data/deliveries_cleaned.csv"
)

features = pd.read_csv(
    "processed_data/ipl_features.csv"
)

print("========== DEEP DATA VERIFICATION ==========")

# Check final scores against original deliveries
original_scores = (
    deliveries[deliveries["inning"].isin([1, 2])]
    .groupby(["matchId", "inning"])["total_runs"]
    .sum()
    .reset_index(name="original_final_score")
)

comparison = features.merge(
    original_scores,
    on=["matchId", "inning"],
    how="left"
)

comparison["score_difference"] = (
    comparison["final_score"]
    - comparison["original_final_score"]
)

print("\n1. FINAL SCORE VALIDATION")
print("Mismatched final scores:",
      (comparison["score_difference"] != 0).sum())

# Check that current score does not exceed final score
print("\n2. CURRENT SCORE VALIDATION")
print("Invalid current scores:",
      (features["current_score"] > features["final_score"]).sum())

# Check wickets remaining calculation
expected_remaining = 10 - features["wickets_lost"]

print("\n3. WICKET VALIDATION")
print("Incorrect remaining wickets:",
      (features["wickets_remaining"] != expected_remaining).sum())

# Check run rate calculation
expected_rate = (
    features["current_score"] / features["overs_completed"]
)

rate_difference = (
    features["current_run_rate"] - expected_rate
).abs()

print("\n4. RUN RATE VALIDATION")
print("Incorrect run rates:",
      (rate_difference > 0.000001).sum())

# Check innings and overs
print("\n5. INNINGS AND OVERS")
print("Available innings:", sorted(features["inning"].unique()))
print("Overs completed:",
      sorted(features["overs_completed"].unique()))

# Display one match for manual inspection
print("\n6. SAMPLE MATCH VALIDATION")

sample = features[
    (features["matchId"] == 335982)
    & (features["inning"] == 1)
]

print(
    sample[
        [
            "overs_completed",
            "current_score",
            "wickets_lost",
            "current_run_rate",
            "final_score"
        ]
    ].to_string(index=False)
)

print("\n========== DEEP VERIFICATION COMPLETED ==========")
