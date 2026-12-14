
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

print("========== DETAILED MODEL EVALUATION ==========")

# Load data and saved model
df = pd.read_csv("processed_data/ipl_features.csv")
model = joblib.load("model/ipl_score_model.pkl")

features = [
    "batting_team",
    "bowling_team",
    "venue",
    "inning",
    "current_score",
    "wickets_lost",
    "overs_completed",
    "current_run_rate",
    "last_5_over_runs"
]

X = df[features]
y = df["final_score"]

# Recreate the same match-based test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["matchId"])
)

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

# Predict test scores
predictions = model.predict(X_test)

results = X_test.copy()
results["actual_score"] = y_test
results["predicted_score"] = predictions

results["absolute_error"] = (
    results["actual_score"] - results["predicted_score"]
).abs()

# Evaluate performance by overs completed
print("\nPERFORMANCE BY OVERS")

for over in sorted(results["overs_completed"].unique()):
    group = results[
        results["overs_completed"] == over
    ]

    mae = mean_absolute_error(
        group["actual_score"],
        group["predicted_score"]
    )

    print(
        f"After {over} overs: "
        f"MAE = {mae:.2f} runs, "
        f"Records = {len(group)}"
    )

# Show randomly selected predictions
print("\nRANDOM SAMPLE PREDICTIONS")

print(
    results.sample(
        min(15, len(results)),
        random_state=42
    )[
        [
            "inning",
            "overs_completed",
            "current_score",
            "wickets_lost",
            "actual_score",
            "predicted_score",
            "absolute_error"
        ]
    ].round(2).to_string(index=False)
)

print("\nOVERALL MAE:",
      mean_absolute_error(y_test, predictions))

print("OVERALL R2:",
      r2_score(y_test, predictions))

print("\n========== EVALUATION COMPLETED ==========")
