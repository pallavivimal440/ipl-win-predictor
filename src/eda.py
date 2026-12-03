import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("images", exist_ok=True)

matches = pd.read_csv("data/ipl_matches_data.csv")
balls = pd.read_csv("data/ball_by_ball_data.csv")
teams = pd.read_csv("data/teams_data.csv")

# Dictionary mapping team_id -> team_name
team_name = dict(zip(teams["team_id"], teams["team_name"]))

# Keep only matches that had a winner
matches = matches[matches["result"] == "win"].copy()
matches["winner"] = matches["match_winner"].map(team_name)

# ---- Graph 1: Teams with the most match wins ----
wins = matches["winner"].value_counts().head(10)
plt.figure(figsize=(9, 5))
wins.sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 10 Teams by Total Wins")
plt.xlabel("Wins")
plt.tight_layout()
plt.savefig("images/01_team_wins.png")
plt.show()

# ---- Does the toss winner also win the match? ----
toss_win_match_win = (matches["toss_winner"] == matches["match_winner"]).mean() * 100
print(f"Toss winner also won the match: {toss_win_match_win:.1f}%")

# ---- Graph 2: Season-wise average 1st innings score ----
b = balls[(balls["is_super_over"] == False) & (balls["innings"] == 1)]
score = b.groupby("match_id")["total_runs"].sum().reset_index(name="score")
score = score.merge(matches[["match_id", "season"]], on="match_id")
avg = score.groupby("season")["score"].mean()
plt.figure(figsize=(10, 5))
avg.plot(marker="o", color="darkgreen")
plt.title("Average 1st Innings Score per Season")
plt.ylabel("Runs")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/02_avg_score.png")
plt.show()

# ---- Graph 3: How often does the chasing team win? ----
second = balls[(balls["is_super_over"] == False) & (balls["innings"] == 2)]
chasing_team = second.groupby("match_id")["team_batting"].first().reset_index(name="chasing_team")
chase = matches.merge(chasing_team, on="match_id")
chase_win = (chase["chasing_team"] == chase["match_winner"]).mean() * 100
print(f"Chasing team won the match: {chase_win:.1f}%")

plt.figure(figsize=(5, 5))
plt.pie([chase_win, 100 - chase_win],
        labels=["Chasing team won", "Defending team won"],
        autopct="%1.1f%%", colors=["orange", "lightgray"])
plt.title("Chase vs Defend")
plt.savefig("images/03_chase_vs_defend.png")
plt.show()

# ---- Graph 4: Top run scorers ----
top_bat = balls.groupby("batter")["batter_runs"].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 5))
top_bat.sort_values().plot(kind="barh", color="crimson")
plt.title("Top 10 Run Scorers (All Seasons)")
plt.xlabel("Runs")
plt.tight_layout()
plt.savefig("images/04_top_batters.png")
plt.show()