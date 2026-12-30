import os
import joblib
import numpy as np
import pandas as pd 
from nba_api.stats.endpoints import leaguegamefinder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]

FEATURE_COLS = [
    "home_win_pct_10",
    "away_win_pct_10",
    "home_pts_diff_10",
    "away_pts_diff_10",
    "win_pct_diff",
    "pts_diff_gap",
    "home_rest_days",
    "away_rest_days",
    "rest_diff",
    "home_elo",
    "away_elo",
    "elo_diff",   
]

def fetch_historical_games():
    # Fetch regular-season NBA games for recent seasons
    frames = []
    for season in SEASONS:
        finder = leaguegamefinder.LeagueGameFinder(
            season_nullable = season,
            league_id_nullable = "00",
            season_type_nullable = "Regular Season",
        )
        frames.append(finder.get_data_frames()[0])
    df = pd.concat(frames, ignore_index = True)
    df = df[["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP", "WL", "PLUS_MINUS"]].dropna()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["WIN"] = (df["WL"] == "W").astype(int)
    df["IS_HOME"] = df["MATCHUP"].str.contains(" vs. ")

    return df.sort_values(["GAME_DATE", "GAME_ID"])

def build_features(df):

    #SORT chronologically per team so rolling stats only use PAST games
    df = df.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"]).copy()

    df["win_pct_10"] = (
        df.groupby("TEAM_ABBREVIATION")["WIN"].transform(lambda s: s.shift(1).rolling(10, min_periods = 1).mean()).fillna(0.5)
    )

    df["pts_diff_10"] = (
        df.groupby("TEAM_ABBREVIATION")["PLUS_MINUS"].transform(lambda s: s.shift(1).rolling(10, min_periods = 1).mean()).fillna(0.0)
    )

    df["rest_days"] = (
        df.groupby("TEAM_ABBREVIATION")["GAME_DATE"].diff().dt.days.fillna(3).clip(upper=7)
    )

    # Splits into home ('vs.') and away ('@') rows, then merge on GAME_ID
    home = df[df["IS_HOME"]].copy()
    away = df[ ~df["IS_HOME"]].copy()

    games = home.merge(away, on = "GAME_ID", suffixes = ("_home", "_away")).sort_values("GAME_DATE_home")

    elo = {}
    home_elos, away_elos = [], []

    for _, row in games.iterrows():
        h_team, a_team = row["TEAM_ABBREVIATION_home"], row["TEAM_ABBREVIATION_away"]
        h_elo = elo.get(h_team, 1500.0)
        a_elo = elo.get(a_team, 1500.0)
        home_elos.append(h_elo)
        away_elos.append(a_elo)

        expected_home = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 100.0))/ 400.0))
        actual_home = float(row["WIN_home"])
        delta = 20.0 * (actual_home - expected_home)
        elo[h_team] = h_elo + delta
        elo[a_team] = a_elo - delta

    games["home_elo"] = home_elos
    games["away_elo"] = away_elos

    out = pd.DataFrame(
        {
            "game_date": games["GAME_DATE_home"],
            "home_win": games["WIN_home"],
            "home_win_pct_10": games["win_pct_10_home"],
            "away_win_pct_10": games["win_pct_10_away"],
            "home_pts_diff_10": games["pts_diff_10_home"],
            "away_pts_diff_10": games["pts_diff_10_away"],
            "win_pct_diff": games["win_pct_10_home"] - games["win_pct_10_away"],
            "pts_diff_gap": games["pts_diff_10_home"] - games["pts_diff_10_away"],
            "home_rest_days": games["rest_days_home"],
            "away_rest_days": games["rest_days_away"],
            "rest_diff": games["rest_days_home"] - games["rest_days_away"],
            "home_elo": games["home_elo"],
            "away_elo": games["away_elo"],
            "elo_diff": games["home_elo"] - games["away_elo"],
        }
    )
    return out.sort_values("game_date")

def main():
    print("Fetching historical NBA games . . .")
    raw = fetch_historical_games()
    data = build_features(raw)

    # Time-based split (last 20% for validation)
    split_idx = int(len(data) * 0.8)
    train_df, val_df = data.iloc[:split_idx], data.iloc[split_idx:]
    X_train, y_train = train_df[FEATURE_COLS], train_df["home_win"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["home_win"]

    models = {
        "rf_v2": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10, random_state=42),
        "gb_v2": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        preds = (probs >= 0.5).astype(int)
        print(
            f"[{name}] Val Acc: {accuracy_score(y_val, preds):.1%} | "
            f"Log Loss: {log_loss(y_val, probs):.4f} | Brier: {brier_score_loss(y_val, probs):.4f}"
        )
        joblib.dump(model, f"models/{name}.joblib")
        print(f"Saved models/{name}.joblib")

if __name__ == "__main__":
    main()
