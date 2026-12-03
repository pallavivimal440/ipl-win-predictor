import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("models", exist_ok=True)
df = pd.read_csv("data/model_data.csv")

cat_cols = ["batting_team", "bowling_team", "city"]
num_cols = ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]

X = df[cat_cols + num_cols]
y = df["result"]

# Split by MATCH, not by row.
# Rows of one match are almost identical, so a random row split would leak
# the same match into both train and test and give fake high accuracy.
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=df["match_id"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
print("Train matches:", df.iloc[train_idx]["match_id"].nunique(),
      "| Test matches:", df.iloc[test_idx]["match_id"].nunique())

def make_pipeline(model, scale):
    # Teams/city -> one-hot encoding, numbers -> scaled (needed for Logistic Regression)
    num_step = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", num_step, num_cols),
    ])
    return Pipeline([("prep", pre), ("model", model)])

models = {
    "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000), scale=True),
    "Random Forest": make_pipeline(
        RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=20,
                               n_jobs=-1, random_state=42), scale=False),
}

best_name, best_pipe, best_auc = None, None, 0
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    auc = roc_auc_score(y_test, prob)
    print(f"\n{name}")
    print(f"  Accuracy : {accuracy_score(y_test, pred):.3f}")
    print(f"  ROC-AUC  : {auc:.3f}")
    print(f"  Log loss : {log_loss(y_test, prob):.3f}")
    if auc > best_auc:
        best_name, best_pipe, best_auc = name, pipe, auc

print(f"\nBest model: {best_name} (ROC-AUC {best_auc:.3f})")

# Save the model together with the lists needed by the dashboard later
joblib.dump({
    "pipeline": best_pipe,
    "teams": sorted(df["batting_team"].unique()),
    "cities": sorted(df["city"].unique()),
}, "models/win_model.pkl")
print("Saved models/win_model.pkl")