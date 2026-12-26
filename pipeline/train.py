import os
import joblib
import pandas as pd 
from nba_api.stats.endpoints import leaguegamefinder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

SEASONS = ["2025-26", "2026-27"]

FEATURE_COLS = [
    "home_win_pct_10",
    "away_win_pct_10",
    "home_pts_diff_10",
    "away_pts_diff_10",
    "win_pct_diff",
    "pts_diff_gap",   
]

def fetch_game_logs():
    # Fetch regular-season NBA games for recent seasons
    frames = []
    for season in SEASONS:
        print(f"Fetching {season} NBA game logs . . .")
        finder = leaguegamefinder.LeagueGameFinder(
            season_nullable = season,
            league_id_nullable = "00",
            season_type_nullable = "Regular Season",
        )
        frames.append(finder.get_data_frames()[0])
    df = pd.concat(frames, ignore_index = True)
    return df

def build_features(df):
    # Engineer leak-free rolling 10-game features and merge home/away matchups
    df = df[["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP", "WL", "PLUS_MINUS"]].copy()
    df = df.dropna(subset = ["WL", "PLUS_MINUS"])
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["WIN"] = (df["WL"] == "W").astype(int)

    #SORT chronologically per team so rolling stats only use PAST games
    df = df.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])

    df["win_pct_10"] = (
        df.groupby("TEAM_ABBREVIATION")["WIN"].transform(lambda s: s.shift(1).rolling(10, min_periods = 3).mean())
    )

    df["pts_diff_10"] = (
        df.groupby("TEAM_ABBREVIATION")["PLUS_MINUS"].transform(lambda s: s.shift(1).rolling(10, min_periods = 3).mean())
    )

    # Splits into home ('vs.') and away ('@') rows, then merge on GAME_ID
    home = df[df["MATCHUP"].str.contains("vs.", na = False)].copy()
    away = df[df["MATCHUP"].str.contains("@", na = False)].copy()

    merged = pd.merge(
        home[["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "WIN", "win_pct_10", "pts_diff_10"]],
        away[["GAME_ID", "TEAM_ABBREVIATION", "win_pct_10", "pts_diff_10"]],
        on = "GAME_ID",
        suffixes = ("_home", "_away")
    )

    merged = merged.rename(
        columns = {
            "WIN": "home_win",
            "win_pct_10_home": "home_win_pct_10",
            "win_pct_10_away": "away_win_pct_10",
            "pts_diff_10_home": "home_pts_diff_10",
            "pts_diff_10_away": "away_pts_diff_10",
        }
    )

    # Relative matchup features
    merged["win_pct_diff"] = merged["home_win_pct_10"] - merged["away_win_pct_10"]
    merged["pts_diff_gap"] = merged["home_pts_diff_10"] - merged["away_pts_diff_10"]

    merged = merged.dropna(subset = FEATURE_COLS).sort_values("GAME_DATE")
    return merged

def train_and_save():
    raw_df = fetch_game_logs()
    data = build_features(raw_df)
    print(f"Prepared {len(data)} games with leak-free rolling features . \n")

    #Chronological 80/20 train-test split (never random-split time-series data)
    split_idx = int( len(data) * 0.8)
    train_df = data.iloc[ :split_idx]
    test_df = data.iloc[split_idx: ]

    X_train, y_train = train_df[FEATURE_COLS], train_df["home_win"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["home_win"]

    models = {
        "rf_v1": RandomForestClassifier(n_estimators = 100, max_depth = 6, random_state = 42),
        "gb_v1": GradientBoostingClassifier(n_estimators = 100, learning_rate = 0.05, max_depth = 3, random_state = 42),
    }

    os.makedirs("models", exist_ok = True)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        ll = log_loss(y_test, probs)
        brier = brier_score_loss(y_test, probs)
        
        path = f"models/{name}.joblib"
        joblib.dump(model, path)
        print(f"[{name}] Acc: {acc: .1%} | Log loss: {ll: .4f} | Brier: {brier: .4f} -> Saved to {path}")

if __name__ == "__main__":
    train_and_save()