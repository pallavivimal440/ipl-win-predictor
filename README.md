# 🏏 IPL Win Predictor

A machine learning project that predicts the winning probability of the chasing team
in an IPL match, ball by ball, with an interactive Streamlit dashboard.

![Dashboard](images/dashboard.png)
![Replay](images/replay.png)

## Features
- **Live Predictor:** enter target, score, overs and wickets to get win % for both teams
- **Match Replay:** see how the win probability changed ball by ball in a past match
- Trained on 1,187 IPL matches (2008-2026), about 1.35 lakh ball-by-ball situations

## How it works
1. **Data prep** (`src/data_prep.py`): for every ball of the 2nd innings, create features:
   runs left, balls left, wickets left, target, current run rate, required run rate,
   batting team, bowling team, city.
2. **Model** (`src/train.py`): Logistic Regression vs Random Forest, compared on unseen matches.
3. **Dashboard** (`app.py`): Streamlit app that loads the saved model.

## Results
| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 79.9% | 0.890 |
| Random Forest | 79.6% | 0.893 |

The train/test split is done **by match** (not by row), so the same match never appears
in both sets. A random row split would leak data and show fake high accuracy.

## Project structure

ipl-win-predictor/
├── app.py
├── src/
│ ├── eda.py
│ ├── data_prep.py
│ ├── train.py
│ └── predict.py
├── models/win_model.pkl
├── images/
└── requirements.txt


## Run it yourself
1. Install libraries: `pip install -r requirements.txt`
2. Download the IPL dataset (ball-by-ball + matches CSVs) from Kaggle and place the
   files in the `data/` folder. Dataset: <https://www.kaggle.com/datasets/maratheabhishek/ipl-dataset-2008-to-2025
Credit: Abhishek Marathe (Kaggle). Data source: Cricsheet (https://cricsheet.org/)>
3. Create features: `python src/data_prep.py`
4. Train the model: `python src/train.py`
5. Start the dashboard: `streamlit run app.py`

## Limitations
- Only predicts the 2nd innings (chase)
- Does not know player quality, pitch or weather
- Match Replay uses matches the model was trained on, so it is for demonstration only

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Streamlit