import pandas as pd

m = pd.read_csv("data/ipl_matches_data.csv")
b = pd.read_csv("data/ball_by_ball_data.csv")

print("Matches:", m.shape, "| Balls:", b.shape)
print("\nSeasons:", sorted(m["season"].astype(str).unique()))
print("\nResult counts:\n", m["result"].value_counts())
print("\nInnings counts:\n", b["innings"].value_counts())