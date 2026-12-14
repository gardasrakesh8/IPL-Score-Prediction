
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("========== IPL MODEL TRAINING ==========")

# 1. Load dataset
df = pd.read_csv("processed_data/ipl_features.csv")

# 2. Select input features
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

# 3. Split data by matchId
# All records from one match stay in the same split.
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

train_matches = set(df.iloc[train_idx]["matchId"])
test_matches = set(df.iloc[test_idx]["matchId"])

assert train_matches.isdisjoint(test_matches)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Training matches:", len(train_matches))
print("Testing matches:", len(test_matches))

# 4. Identify categorical and numerical columns
categorical_features = [
    "batting_team",
    "bowling_team",
    "venue"
]

numerical_features = [
    "inning",
    "current_score",
    "wickets_lost",
    "overs_completed",
    "current_run_rate",
    "last_5_over_runs"
]

# 5. Encode categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# 6. Create Random Forest model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# 7. Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")

# 8. Make predictions
predictions = model.predict(X_test)

# 9. Evaluate model
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")

print(f"MAE: {mae:.2f} runs")
print(f"RMSE: {rmse:.2f} runs")
print(f"R2 Score: {r2:.4f}")

# 10. Display actual vs predicted scores
results = pd.DataFrame({
    "Actual Score": y_test.values,
    "Predicted Score": np.round(predictions, 2)
})

print("\nSample predictions:")
print(results.head(10).to_string(index=False))

# 11. Save trained model
Path("model").mkdir(exist_ok=True)

joblib.dump(model, "model/ipl_score_model.pkl")

print("\nModel saved successfully!")
print("Location: model/ipl_score_model.pkl")

print("\n========== TRAINING COMPLETED ==========")
