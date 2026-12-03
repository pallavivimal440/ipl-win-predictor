import pandas as pd

matches = pd.read_csv("data/ipl_matches_data.csv")
balls = pd.read_csv("data/ball_by_ball_data.csv")
teams = pd.read_csv("data/teams_data.csv")
team_name = dict(zip(teams["team_id"], teams["team_name"]))

# 1. Keep only normal 20-over matches that had a winner
matches = matches[(matches["result"] == "win") & (matches["overs"] == 20)].copy()
matches["city"] = matches["city"].fillna("Unknown")

# 2. Remove super overs, keep only the matches we selected
balls = balls[(balls["is_super_over"] == False) & (balls["match_id"].isin(matches["match_id"]))].copy()

# 3. Target = 1st innings total + 1
first = balls[balls["innings"] == 1].groupby("match_id")["total_runs"].sum().reset_index(name="first_innings_runs")
first["target"] = first["first_innings_runs"] + 1

# 4. Work only on the 2nd innings (the chase)
chase = balls[balls["innings"] == 2].copy()
chase = chase.merge(first[["match_id", "target"]], on="match_id")

# 5. Ball-by-ball running totals (sort first so cumulative sums are correct)
chase = chase.sort_values(["match_id", "over_number", "ball_number"]).reset_index(drop=True)
chase["current_score"] = chase.groupby("match_id")["total_runs"].cumsum()
chase["wickets_fallen"] = chase.groupby("match_id")["is_wicket"].cumsum()

# Legal balls only (wide and no-ball are not counted as balls bowled)
chase["legal_ball"] = (~chase["is_wide_ball"]) & (~chase["is_no_ball"])
chase["balls_bowled"] = chase.groupby("match_id")["legal_ball"].cumsum()

# 6. Create match-situation features
chase["runs_left"] = chase["target"] - chase["current_score"]
chase["balls_left"] = 120 - chase["balls_bowled"]
chase["wickets_left"] = 10 - chase["wickets_fallen"]
chase["crr"] = chase["current_score"] * 6 / chase["balls_bowled"].clip(lower=1)
chase["rrr"] = chase["runs_left"] * 6 / chase["balls_left"].clip(lower=1)

# 7. Add team names, city and the label (1 = chasing team won)
chase = chase.merge(matches[["match_id", "city", "match_winner"]], on="match_id")
chase["batting_team"] = chase["team_batting"].map(team_name)
chase["bowling_team"] = chase["team_bowling"].map(team_name)
chase["result"] = (chase["team_batting"] == chase["match_winner"]).astype(int)

# 8. Clean: keep only valid situations
chase = chase[(chase["balls_left"] > 0) & (chase["runs_left"] > 0) & (chase["wickets_left"] >= 0)]

final = chase[["match_id", "batting_team", "bowling_team", "city",
               "runs_left", "balls_left", "wickets_left", "target",
               "crr", "rrr", "result"]]

final.to_csv("data/model_data.csv", index=False)
print("Saved data/model_data.csv")
print("Shape:", final.shape)
print("Matches used:", final["match_id"].nunique())
print("Result balance (1 = chasing team won):")
print(final["result"].value_counts(normalize=True).round(3))
print(final.head())