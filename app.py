
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="IPL Score Predictor",
    page_icon="🏏",
    layout="wide"
)

# ==================================================
# 2. FILE PATHS
# ==================================================

HISTORY_DIR = Path("prediction_history")
HISTORY_FILE = HISTORY_DIR / "history.csv"

HISTORY_COLUMNS = [
    "Date",
    "Batting Team",
    "Bowling Team",
    "Venue",
    "Innings",
    "Current Score",
    "Wickets Lost",
    "Overs Completed",
    "Current Run Rate",
    "Last 5 Overs Runs",
    "Predicted Final Score"
]

HISTORY_DIR.mkdir(exist_ok=True)

# ==================================================
# 3. LOAD MODEL AND DATASET
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load("model/best_ipl_score_model.pkl")


@st.cache_data
def load_dataset():
    return pd.read_csv("processed_data/ipl_features.csv")


model = load_model()
df = load_dataset()

teams = sorted(
    set(df["batting_team"].dropna().unique()) |
    set(df["bowling_team"].dropna().unique())
)

venues = sorted(df["venue"].dropna().unique())

# ==================================================
# 4. HISTORY FUNCTIONS
# ==================================================

def load_history():

    if HISTORY_FILE.exists() and HISTORY_FILE.stat().st_size > 0:
        history = pd.read_csv(HISTORY_FILE)

        # Ensure all expected columns exist
        for column in HISTORY_COLUMNS:
            if column not in history.columns:
                history[column] = None

        return history[HISTORY_COLUMNS]

    return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_prediction(record):

    history = load_history()

    new_record = pd.DataFrame([record])

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(HISTORY_FILE, index=False)


# ==================================================
# 5. CUSTOM CSS DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #101827;
}

h1 {
    color: #f59e0b;
    font-weight: bold;
}

h2, h3, p, label {
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 12px;
}

.stButton button {
    background-color: #f59e0b;
    color: black;
    font-weight: bold;
    border-radius: 10px;
    min-height: 45px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. HEADER
# ==================================================

st.title("🏏 IPL SCORE PREDICTOR")

st.subheader(
    "Machine Learning Based Cricket Score Prediction"
)

st.write(
    "Predict the final IPL innings score using "
    "historical cricket match data and machine learning."
)

st.info(
    "Enter the current match situation to generate "
    "a final score prediction."
)

st.divider()


# ==================================================
# 7. MATCH INPUT SECTION
# ==================================================

st.header("📋 Match Information")

col1, col2 = st.columns(2)

with col1:

    batting_team = st.selectbox(
        "Batting Team",
        teams
    )

    bowling_options = [
        team for team in teams
        if team != batting_team
    ]

    bowling_team = st.selectbox(
        "Bowling Team",
        bowling_options
    )

    venue = st.selectbox(
        "Match Venue",
        venues
    )

    inning = st.selectbox(
        "Innings",
        [1, 2]
    )


with col2:

    current_score = st.number_input(
        "Current Score",
        min_value=0,
        max_value=350,
        value=75,
        step=1
    )

    wickets_lost = st.number_input(
        "Wickets Lost",
        min_value=0,
        max_value=9,
        value=2,
        step=1
    )

    overs_completed = st.slider(
        "Completed Overs",
        min_value=5,
        max_value=19,
        value=10
    )

    last_5_over_runs = st.number_input(
        "Runs in Last 5 Overs",
        min_value=0,
        max_value=150,
        value=40,
        step=1
    )


# ==================================================
# 8. AUTOMATIC RUN RATE
# ==================================================

current_run_rate = current_score / overs_completed

st.metric(
    "Current Run Rate",
    f"{current_run_rate:.2f}"
)

st.divider()


# ==================================================
# 9. SCORE PREDICTION
# ==================================================

if st.button(
    "🔮 PREDICT FINAL SCORE",
    use_container_width=True
):

    if batting_team == bowling_team:

        st.error(
            "Batting and bowling teams must be different."
        )

    elif last_5_over_runs > current_score:

        st.error(
            "Last 5 overs runs cannot exceed current score."
        )

    else:

        input_data = pd.DataFrame([{

            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "venue": venue,
            "inning": inning,
            "current_score": current_score,
            "wickets_lost": wickets_lost,
            "overs_completed": overs_completed,
            "current_run_rate": current_run_rate,
            "last_5_over_runs": last_5_over_runs

        }])

        prediction = float(
            model.predict(input_data)[0]
        )

        prediction = max(
            prediction,
            float(current_score)
        )

        predicted_score = round(prediction)

        # Save prediction
        record = {

            "Date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Batting Team": batting_team,
            "Bowling Team": bowling_team,
            "Venue": venue,
            "Innings": inning,
            "Current Score": current_score,
            "Wickets Lost": wickets_lost,
            "Overs Completed": overs_completed,
            "Current Run Rate": round(
                current_run_rate, 2
            ),
            "Last 5 Overs Runs": last_5_over_runs,
            "Predicted Final Score": predicted_score

        }

        save_prediction(record)

        # Save result in session
        st.session_state["latest_prediction"] = predicted_score

        # Display result
        st.success(
            "Prediction generated and saved successfully!"
        )

        st.header("🎯 Prediction Result")

        result1, result2, result3 = st.columns(3)

        result1.metric(
            "Predicted Final Score",
            f"{predicted_score} runs"
        )

        result2.metric(
            "Current Score",
            f"{current_score} runs"
        )

        result3.metric(
            "Estimated Additional Runs",
            f"{max(0, predicted_score - current_score)}"
        )

        st.caption(
            "This is a machine learning estimate, "
            "not a guaranteed match result."
        )


# ==================================================
# 10. PREDICTION HISTORY
# ==================================================

st.divider()

st.header("📈 Prediction History")

history = load_history()

if not history.empty:

    st.metric(
        "Total Predictions",
        len(history)
    )

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )

    # Download history
    csv_data = history.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction History",
        data=csv_data,
        file_name="ipl_prediction_history.csv",
        mime="text/csv"
    )

    # Clear history
    if st.button("🗑️ Clear Prediction History"):

        pd.DataFrame(
            columns=HISTORY_COLUMNS
        ).to_csv(
            HISTORY_FILE,
            index=False
        )

        st.success(
            "Prediction history cleared successfully."
        )

        st.rerun()


else:

    st.info(
        "No predictions available. "
        "Make your first prediction!"
    )


# ==================================================
# 11. DATA VISUALIZATION
# ==================================================

if not history.empty:

    st.divider()

    st.header("📊 Prediction Analytics")

    chart_data = history.copy()

    chart_data["Date"] = pd.to_datetime(
        chart_data["Date"],
        errors="coerce"
    )

    chart_data["Predicted Final Score"] = pd.to_numeric(
        chart_data["Predicted Final Score"],
        errors="coerce"
    )

    chart_data["Current Score"] = pd.to_numeric(
        chart_data["Current Score"],
        errors="coerce"
    )

    chart_data = chart_data.dropna(
        subset=["Date", "Predicted Final Score"]
    )

    # CHART 1
    st.subheader(
        "1. Predicted Score History"
    )

    if not chart_data.empty:

        score_history = chart_data.sort_values("Date")

        st.line_chart(
            score_history.set_index("Date")[
                ["Predicted Final Score"]
            ]
        )

    # CHART 2
    st.subheader(
        "2. Average Predicted Score by Team"
    )

    team_analysis = (
        chart_data.groupby("Batting Team")[
            "Predicted Final Score"
        ]
        .mean()
        .sort_values(ascending=False)
    )

    if not team_analysis.empty:

        st.bar_chart(team_analysis)

    # CHART 3
    st.subheader(
        "3. Current Score vs Predicted Final Score"
    )

    score_comparison = chart_data[
        ["Current Score", "Predicted Final Score"]
    ].tail(10)

    if not score_comparison.empty:

        st.bar_chart(score_comparison)


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <center>
        <p>
        🏏 IPL Score Predictor |
        Python | Pandas | Scikit-learn |
        Gradient Boosting | Streamlit
        </p>
        <p>Machine Learning Project</p>
    </center>
    """,
    unsafe_allow_html=True
)
