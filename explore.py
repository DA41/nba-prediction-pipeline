import pandas as pd

# Load raw game-by-game player stats
df = pd.read_csv("Data/nba_dailyleaders_full.csv")
print(df.shape)

## Early Exploration
# print(df.columns.tolist())
# print(df.head())
# print(df.isnull().sum())
# print(df['Date'].min())
# print(df['Date'].max())
# print(df['Player'].nunique())
# print(df.dtypes)


# Convert "MM:SS" minutes-played text into a decimal number of minutes
def convert_minutes(mp_str):
    if ':' in mp_str:
        minutes, seconds = mp_str.split(':')
        return int(minutes) + int(seconds) / 60
    return float(mp_str)
df['MP'] = df['MP'].apply(convert_minutes)

# Group all games by player, and avg their per-game stats
season_stats = df.groupby('Player').agg({
    'PTS': 'mean',
    'MP': 'mean',
    'FGA': 'mean',
    'FG%': 'mean',
    '3PA': 'mean',
    '3P%': 'mean',
    'FTA': 'mean',
    'FT%': 'mean',
    'TRB': 'mean',
    'AST': 'mean',
    'STL': 'mean',
    'BLK': 'mean',
    'TOV': 'mean',
    'GmSc': 'mean',
    'Date': 'count'  # becomes "games played"
}).rename(columns={'Date': 'GP'})

print(season_stats.shape)
print(season_stats.head())

# only keep players w/ a reasonable number of games played
season_stats = season_stats[season_stats['GP'] >= 20]
print(season_stats.shape)

# Create the target label: True if player avg 20+ ppg, False otherwise
season_stats["is_20plus"] = season_stats['PTS'] >= 20
print(season_stats['is_20plus'].value_counts())

# Features: everything the model can use
feature_columns = ['MP', 'FGA', 'FG%', '3PA', '3P%', 'FTA', 'FT%', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'GP']
X = season_stats[feature_columns]

# Target: what we want to predict
Y = season_stats['is_20plus']

print(X.shape)
print(Y.shape)

# Fill missing shooting % w/ 0 (0 attempts)
X = X.fillna(0)
print(X.isnull().sum())

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size = 0.2, random_state = 42, stratify = Y
)

print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

print("Model Trained!")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

Y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(Y_test, Y_pred))
print("Precision:", precision_score(Y_test, Y_pred))
print("Recall:", recall_score(Y_test, Y_pred))
print("F1 score:", f1_score(Y_test, Y_pred))

# ---------- Random Forest ----------
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, Y_train)
rf_pred = rf_model.predict(X_test)

print("RF Accuracy: ", accuracy_score(Y_test, rf_pred))
print("RF Precision: ", precision_score(Y_test, rf_pred))
print("RF Recall: ", recall_score(Y_test, rf_pred))
print("RF F1 Score: ", f1_score(Y_test, rf_pred))

# ---------- What each model got wrong ----------
print("Logistic Regression Confusion Matrix: ")
print(confusion_matrix(Y_test, Y_pred))
print("Random Forest Confusion Matrix: ")
print(confusion_matrix(Y_test, rf_pred))

results = pd.DataFrame({ "PTS": season_stats.loc[X_test.index, "PTS"],
                        "actual": Y_test,
                        "logistic": Y_pred,
                        "forest": rf_pred,
                        })
print(results[(results["actual"] !=
               results["logistic"]) | (results["actual"] !=
                                      results["forest"])])

# ---------- Cross-validation----------
from sklearn.model_selection import StratifiedKFold, cross_val_score

folds = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

lr_scores = cross_val_score(LogisticRegression(max_iter = 1000), X, Y, cv = folds, scoring = "f1")
rf_scores = cross_val_score(RandomForestClassifier(n_estimators = 200, random_state = 42), X, Y, cv =folds, scoring = "f1")

print("LR F1 per fold: ", lr_scores.round(2), "average: ", lr_scores.mean().round(3))
print("RF F1 per fold: ", rf_scores.round(2), "average: ", rf_scores.mean().round(3))

# ---------- Feature Importance Chart ----------
import matplotlib.pyplot as plt

importances = pd.Series(rf_model.feature_importances_, index = feature_columns)
importances = importances.sort_values()

plt.figure(figsize = (8, 5))
plt.barh(importances.index, importances.values)
plt.xlabel("Importance")
plt.title("What the Random Forest relies on to spot 20+ PPG scorers")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi = 150)