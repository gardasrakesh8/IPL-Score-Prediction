
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("========== IPL MODEL COMPARISON ==========")

# 1. Load dataset
df = pd.read_csv("processed_data/ipl_features.csv")

# 2. Select input features and target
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

# 3. Split by match ID to avoid match overlap
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["matchId"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# 4. Prepare categorical and numerical columns
categorical_features = [
    "batting_team",
    "bowling_team",
    "venue"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# 5. Create models
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []
trained_models = {}

# 6. Train and evaluate each model
for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

    trained_models[name] = pipeline

    print(f"{name} completed!")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

# 7. Display comparison
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(by="MAE")

print("\n========== MODEL COMPARISON RESULTS ==========")
print(comparison.to_string(index=False))

# 8. Save the best model
best_model_name = comparison.iloc[0]["Model"]
best_model = trained_models[best_model_name]

joblib.dump(best_model, "model/best_ipl_score_model.pkl")

print("\n========== BEST MODEL ==========")
print("Selected Model:", best_model_name)
print("Saved at: model/best_ipl_score_model.pkl")

# 9. Show prediction examples
sample_predictions = best_model.predict(X_test.iloc[:10])

print("\n========== SAMPLE PREDICTIONS ==========")

for actual, predicted in zip(
    y_test.iloc[:10],
    sample_predictions
):
    print(
        f"Actual: {actual} | "
        f"Predicted: {predicted:.2f}"
    )

print("\n========== COMPARISON COMPLETED ==========")
