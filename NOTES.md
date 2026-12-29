# NBA Player Performance Prediction Pipeline

## Goal
Predict whether an NBA player averages 20+ points per game (PPG) based on their other season stats — a binary classification problem.

## Data
- Source: Kaggle NBA daily leaders dataset (2025/26 season)
- Raw data: game-by-game stats, one row per player per game (28,716 rows)

## Progress Log

### Step 1 — Data exploration
- Loaded CSV with pandas, inspected shape, columns, and missing values
- Found `MP` (minutes played) stored as text (e.g. "32:15") instead of a number

### Step 2 — Data cleaning
- Converted `MP` from "MM:SS" string format into decimal minutes

### Step 3 — Aggregation
- Grouped game-by-game rows by player, averaging their stats across the season
- Reduced 28,716 game rows into 582 player rows (one row per player)
- Added `GP` (games played) column by counting games per player

### Step 4 — Filtering
- Removed players with fewer than 20 games played (small sample sizes)
- 582 players → 454 players remaining

### Step 5 — Target label & feature selection
- Created target label `is_20plus`: True if PTS >= 20, False otherwise
- Class balance: 411 False, 43 True (imbalanced — ~9.5% are 20+ scorers)
- Selected features: MP, FGA, FG%, 3PA, 3P%, FTA, FT%, TRB, AST, STL, BLK, TOV, GP
- Excluded PTS (is the target) and GmSc (too derived from points) to avoid data leakage

### Step 6 — Handling missing values
- Some players had NaN for 3P%/FT% (0 attempts all season)
- Filled these with 0, since no attempts reasonably means 0%

### Step 7 — Train/test split
- Split into 80% train (363 players) / 20% test (91 players)
- Used stratify=y to preserve the True/False ratio in both sets

### Step 8 — First model: Logistic Regression
- Trained a baseline Logistic Regression classifier on the training set
- Results: accuracy 97.8%, precision, recall and F1 all 0.889

### Step 9 — Second model: Random Forest
- Trained 200 trees on the same split: accuracy 98.9%, precision 0.90, recall 1.00, F1 0.947
- Both models wrongly flagged Ja Morant (19.45 PPG)
- Only Logistic Regression missed Tyler Herro (20.59 PPG)

### Step 10 — Cross-validation
- 5-fold average F1: Logistic Regression 0.851, Random Forest 0.862
- The gap is tiny compared with the swing between folds, so the models are about tied

### Step 11 — Feature importance
- Top three: FGA (0.33), FTA (0.20), MP (0.14)
- Shot volume matters far more than shooting percentage