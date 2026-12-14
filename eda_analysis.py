
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------
# 1. Set up folders and load cleaned data
# ---------------------------------------

os.makedirs("plots", exist_ok=True)

file_path = "cleaned_data/deliveries_cleaned.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        f"Could not find {file_path}. "
        "Please run data_preprocessing.py first."
    )

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# Set graph style
sns.set_theme(style="whitegrid")


# ---------------------------------------
# 2. Prepare data for analysis
# ---------------------------------------

required_columns = [
    "matchId",
    "inning",
    "over",
    "batting_team",
    "total_runs"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Convert numeric columns
df["total_runs"] = pd.to_numeric(
    df["total_runs"], errors="coerce"
).fillna(0)

df["inning"] = pd.to_numeric(
    df["inning"], errors="coerce"
)

df["over"] = pd.to_numeric(
    df["over"], errors="coerce"
)

# Calculate each innings' total score
innings = (
    df.groupby(
        ["matchId", "inning", "batting_team"],
        as_index=False
    )
    .agg(
        total_score=("total_runs", "sum")
    )
)

print("\nInnings data prepared successfully!")


# ---------------------------------------
# 3. Graph 1: Total runs by team
# ---------------------------------------

team_scores = (
    innings.groupby("batting_team")["total_score"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))
sns.barplot(
    x=team_scores.index,
    y=team_scores.values
)

plt.title("Total Runs Scored by Each Team")
plt.xlabel("Batting Team")
plt.ylabel("Total Runs")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("plots/team_total_runs.png", dpi=300)
plt.close()


# ---------------------------------------
# 4. Graph 2: Average innings score
# ---------------------------------------

average_scores = (
    innings.groupby("batting_team")["total_score"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))
sns.barplot(
    x=average_scores.index,
    y=average_scores.values
)

plt.title("Average Innings Score by Team")
plt.xlabel("Batting Team")
plt.ylabel("Average Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("plots/average_score.png", dpi=300)
plt.close()


# ---------------------------------------
# 5. Graph 3: Runs scored per over
# ---------------------------------------

over_runs = (
    df.groupby("over")["total_runs"]
    .mean()
    .sort_index()
)

plt.figure(figsize=(10, 6))
sns.lineplot(
    x=over_runs.index,
    y=over_runs.values,
    marker="o"
)

plt.title("Average Runs Scored per Over")
plt.xlabel("Over Number")
plt.ylabel("Average Runs per Delivery")
plt.xticks(sorted(over_runs.index))
plt.tight_layout()

plt.savefig("plots/runs_per_over.png", dpi=300)
plt.close()


# ---------------------------------------
# 6. Graph 4: Top 10 highest innings scores
# ---------------------------------------

top_scores = innings.nlargest(10, "total_score").copy()

top_scores["innings_label"] = (
    top_scores["batting_team"].astype(str)
    + " - Match "
    + top_scores["matchId"].astype(str)
)

plt.figure(figsize=(12, 7))
sns.barplot(
    data=top_scores,
    x="total_score",
    y="innings_label"
)

plt.title("Top 10 Highest Innings Scores")
plt.xlabel("Total Score")
plt.ylabel("Team and Match")
plt.tight_layout()

plt.savefig("plots/top_10_scores.png", dpi=300)
plt.close()


# ---------------------------------------
# 7. Graph 5: Average wickets per innings
# ---------------------------------------

if "player_dismissed" in df.columns:

    dismissed = (
        df["player_dismissed"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Ignore empty values and the cleaning placeholder "None"
    df["is_wicket"] = (
        dismissed.ne("")
        & dismissed.ne("None")
        & dismissed.ne("nan")
    ).astype(int)

    innings_wickets = (
        df.groupby(
            ["matchId", "inning", "batting_team"],
            as_index=False
        )
        .agg(
            wickets=("is_wicket", "sum")
        )
    )

    average_wickets = (
        innings_wickets.groupby("batting_team")["wickets"]
        .mean()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(
        x=average_wickets.index,
        y=average_wickets.values
    )

    plt.title("Average Wickets Lost per Innings by Team")
    plt.xlabel("Batting Team")
    plt.ylabel("Average Wickets")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig("plots/average_wickets.png", dpi=300)
    plt.close()

else:
    print(
        "\nSkipping wicket graph: "
        "'player_dismissed' column was not found."
    )


# ---------------------------------------
# 8. Display saved graph filenames
# ---------------------------------------

print("\n===================================")
print("EDA ANALYSIS COMPLETED!")
print("===================================")

print("\nGraphs saved in the plots folder:")

for filename in sorted(os.listdir("plots")):
    if filename.endswith(".png"):
        print(" -", filename)

print("\nOpen the plots folder to view your graphs.")
