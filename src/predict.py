import joblib
import pandas as pd

_bundle = joblib.load("models/win_model.pkl")
pipeline = _bundle["pipeline"]
TEAMS = _bundle["teams"]
CITIES = _bundle["cities"]


def build_features(batting_team, bowling_team, city, target, score, overs_done, balls_done, wickets_lost):
    """Turn a live match situation into the features the model was trained on."""
    balls_bowled = overs_done * 6 + balls_done
    runs_left = target - score
    balls_left = 120 - balls_bowled
    wickets_left = 10 - wickets_lost
    crr = score * 6 / max(balls_bowled, 1)
    rrr = runs_left * 6 / max(balls_left, 1)
    return pd.DataFrame([{
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "city": city,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "target": target,
        "crr": crr,
        "rrr": rrr,
    }])


def predict_win(batting_team, bowling_team, city, target, score, overs_done, balls_done, wickets_lost):
    """Return (batting team win %, bowling team win %)."""
    X = build_features(batting_team, bowling_team, city, target, score,
                       overs_done, balls_done, wickets_lost)
    p_bat = pipeline.predict_proba(X)[0][1]
    return p_bat * 100, (1 - p_bat) * 100


def replay_match(match_df):
    """Win probability of the chasing team after every ball of one match."""
    X = match_df[["batting_team", "bowling_team", "city", "runs_left",
                  "balls_left", "wickets_left", "target", "crr", "rrr"]]
    return pipeline.predict_proba(X)[:, 1] * 100