# NBA Player Performance Prediction Pipeline

Classifies whether an NBA player averages 20+ points per game from
their other 2025/26 stats, using Python, pandas and scikit-learn.

## Results

| Model               | Accuracy | Precision | Recall | F1    | 5-fold F1 |
|---------------------|----------|-----------|--------|-------|-----------|
| Logistic Regression | 97.8%    | 0.889     | 0.889  | 0.889 | 0.851     |
| Random Forest       | 98.9%    | 0.900     | 1.000  | 0.947 | 0.862     |

Always guessing "not a 20+ scorer" is already about 90% accurate, so F1
is the score to watch. On the test set the two models differ by one
player, and cross-validation shows them close to tied.

![Feature importance](feature_importance.png)

## How it works

1. Load 28,716 game rows and convert minutes from MM:SS to decimals
2. Average each player's games and keep players with 20+ games (454)
3. Label players averaging 20+ PPG (43 of 454)
4. Split 80/20, stratified, then train and compare two models

## Limitations

- Features come from the same season as the label, so this identifies
  scorers rather than forecasting them.
- Shot volume and shooting percentages nearly determine points.
- Only 43 players are positive examples.
- The data runs to June 2026, so it includes playoff games.

## Run it

1. Download the 2025/26 NBA daily leaders dataset from Kaggle - [NBA - PLAYER STATS - SEASON 25/26](https://www.kaggle.com/datasets/eduardopalmieri/nba-player-stats-season-2526)
2. Save it as Data/nba_dailyleaders_full.csv
3. python -m pip install -r requirements.txt
4. python explore.py

## What I learned

My first model was 97.8% accurate, but always guessing "no" already gets about 90%, so I learned to judge it on precision, recall and F1 instead.
Random Forest looked better at first, but the gap was only one player (Tyler Herro), and cross-validation showed the two models were about tied.
I also learned to question my features: shots and free throws are what points are made of, so this model recognizes scorers rather than
predicting future ones.