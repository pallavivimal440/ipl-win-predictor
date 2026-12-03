from pathlib import Path
import pandas as pd
import streamlit as st

from src.predict import CITIES, TEAMS, predict_win, replay_match

st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="centered")
st.title("🏏 IPL Win Predictor")
st.caption("Predicts the winner of a chase (2nd innings) ball by ball using Machine Learning.")

tab_live, tab_replay = st.tabs(["Live Predictor", "Match Replay"])

# ---------------- TAB 1: LIVE PREDICTOR ----------------
with tab_live:
    col1, col2 = st.columns(2)
    batting_team = col1.selectbox("Batting team (chasing)", TEAMS)
    bowling_team = col2.selectbox("Bowling team", [t for t in TEAMS if t != batting_team])
    city = st.selectbox("City", CITIES)

    target = st.number_input("Target", min_value=1, max_value=300, value=180)

    c1, c2, c3, c4 = st.columns(4)
    score = c1.number_input("Current score", min_value=0, max_value=300, value=90)
    overs_done = c2.number_input("Overs done", min_value=0, max_value=19, value=10)
    balls_done = c3.number_input("Balls in over", min_value=0, max_value=5, value=0)
    wickets_lost = c4.number_input("Wickets lost", min_value=0, max_value=9, value=3)

    if st.button("Predict", type="primary"):
        if score >= target:
            st.success(f"{batting_team} has already reached the target!")
        else:
            p_bat, p_bowl = predict_win(batting_team, bowling_team, city, target,
                                        score, overs_done, balls_done, wickets_lost)
            m1, m2 = st.columns(2)
            m1.metric(batting_team, f"{p_bat:.1f}%")
            m2.metric(bowling_team, f"{p_bowl:.1f}%")
            st.progress(int(p_bat))

            runs_left = target - score
            balls_left = 120 - (overs_done * 6 + balls_done)
            st.write(f"**{runs_left} runs needed from {balls_left} balls**")


# ---------------- TAB 2: MATCH REPLAY ----------------
with tab_replay:
    st.write("Pick a past match and see how the win probability changed ball by ball.")

    data_path = Path("data/model_data.csv")

    if data_path.exists():
        df = pd.read_csv(data_path)

        info = df.groupby("match_id").first().reset_index()
        info["label"] = (
            info["batting_team"] + " vs " + info["bowling_team"]
            + " (" + info["city"] + ", match " 
            + info["match_id"].astype(str) + ")"
        )

        choice = st.selectbox("Match", info["label"])
        match_id = info.loc[
            info["label"] == choice, "match_id"
        ].iloc[0]

        m = df[df["match_id"] == match_id].reset_index(drop=True)
        probs = replay_match(m)

        chart = pd.DataFrame({
            "Balls bowled": 120 - m["balls_left"],
            "Chasing team win %": probs
        })

        st.line_chart(
            chart,
            x="Balls bowled",
            y="Chasing team win %"
        )

    else:
        st.warning(
            "Match Replay dataset is unavailable. "
            "Live Predictor is still available."
        )
