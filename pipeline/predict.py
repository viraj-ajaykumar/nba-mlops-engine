import os
from datetime import datetime
import joblib
import pandas as pd 
import psycopg2
from dotenv import load_dotenv
from datetime import date
from nba_api.stats.endpoints import leaguegamefinder
from sklearn.metrics import log_loss, brier_score_loss

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

CURRENT_SEASON = "2026-27"
MODEL_VERSIONS = ["rf_v1", "gb_v1"]
FEATURE_COLS = [
    "home_win_pct_10",
    "away_win_pct_10",
    "home_pts_diff_10",
    "away_pts_diff_10",
    "win_pct_diff",
    "pts_diff_gap", 
]

def get_latest_team_stats():
    #Compute each team's most recent 10-game rolling win percentge and point differential 
    finder = leaguegamefinder.LeagueGameFinder(
        season_nullable = CURRENT_SEASON,
        league_id_nullable = "00",
        season_type_nullable = "Regular Season",
    )

    df = finder.get_data_frames()[0]
    df = df[["GAME_DATE", "TEAM_ABBREVIATION", "WL", "PLUS_MINUS"]].dropna()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["WIN"] = (df["WL"] == "W").astype(int)
    df = df.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])

    stats = {}

    for team, group in df.groupby("TEAM_ABBREVIATION"):
        last_10 = group.tail(10)
        stats[team] = {
            "win_pct_10": float(last_10["WIN"].mean()),
            "pts_diff_10": float(last_10["PLUS_MINUS"].mean()),
        }
    
    return stats

def build_matchup_row(home_team, away_team, team_stats):
    #Build a single row Data Frame matching the exact training feature columns 
    h = team_stats.get(home_team, {"win_pct_10": 0.5, "pts_diff_10": 0.0})
    a = team_stats.get(away_team, {"win_pct_10": 0.5, "pts_diff_10": 0.0})

    row = {
        "home_win_pct_10": h["win_pct_10"],
        "away_win_pct_10": a["win_pct_10"],
        "home_pts_diff_10": h["pts_diff_10"],
        "away_pts_diff_10": a["pts_diff_10"],
        "win_pct_diff": h["win_pct_10"] - a["win_pct_10"],
        "pts_diff_gap": h["pts_diff_10"] - a["pts_diff_10"],
    }

    return pd.DataFrame([row])[FEATURE_COLS]

def run_prediction_pipeline():
    # Load both models
    models = {name: joblib.load(f"models/{name}.joblib") for name in MODEL_VERSIONS}
    team_stats = None

    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    try:
        # STEP 1: Predicting upcoming games for each model
        for model_name, model in models.items():
            cur.execute(
                """
                SELECT g.game_id, g.home_team, g.away_team
                FROM games g
                LEFT JOIN predictions p
                    ON g.game_id = p.game_id AND p.model_version = %s
                WHERE g.home_win IS NULL
                    AND p.id IS NULL;
                """,
                (model_name,),
            )

            upcoming_games = cur.fetchall()

            if upcoming_games:
                if team_stats is None:
                    print("Fetching latest 10-game rolling stats")
                    team_stats = get_latest_team_stats()
                
                for game_id, home_team, away_team in upcoming_games:
                    X = build_matchup_row(home_team, away_team, team_stats)
                    home_prob = round(float(model.predict_proba(X)[0,1]), 4)
                    predicted_winner = home_team if home_prob >= 0.5 else away_team

                    cur.execute(
                        """
                        INSERT INTO predictions (game_id, model_version, home_win_prob, predicted_winner)
                        VALUES (%s, %s, %s, %s);
                        """,
                        (game_id, model_name, home_prob, predicted_winner)
                    )

                    print(
                        f"[{model_name}] {away_team} @ {home_team} -> "
                        f"Pick: {predicted_winner} (Home Win Prob: {home_prob: .1%})"
                    )
            else:
                print(f"[{model_name}] No new upocimng games to predict")
        
        #STEP 2: Grade any ungraded predictions whose games are Final
        cur.execute(
            """
            UPDATE predictions p
            SET is_correct = ((p.predicted_winner = g.home_team AND g.home_win = TRUE) OR (p.predicted_winner = g.away_team AND g.home_win = FALSE))
            FROM games g 
            WHERE p.game_id = g.game_id AND g.home_win IS NOT NULL AND p.is_correct IS NULL;
            """
        )

        print(f"\n Graded {cur.rowcount} completed prediction(s).")

        #STEP 3: Compute and log rolling metrics for EACH model
        for model_name in MODEL_VERSIONS:
            cur.execute(
                """
                SELECT g.home_win, p.home_win_prob, p.is_correct
                FROM predictions p
                JOIN games g ON p.game_id = g.game_id
                WHERE p.model_version = %s AND p.is_correct IS NOT NULL
                ORDER BY p.created_At DESC
                LIMIT 50;
                """,
                (model_name, ),
            )

            graded_rows = cur.fetchall()

            if graded_rows:
                y_true = [1 if row[0] else 0 for row in graded_rows]
                y_proba = [float(row[1]) for row in graded_rows]
                correct_flags = [1 if row[2] else 0 for row in graded_rows]

                rolling_acc = sum(correct_flags)/ len(correct_flags)
                ll = float(log_loss( y_true, y_proba, labels = [0, 1]))
                brier = float( brier_score_loss( y_true, y_proba))

                cur.execute(
                    """
                    INSERT INTO model_metrics (eval_date, model_version, rolling_accuracy, log_loss, brier_score)
                    VALUES (%s, %s, %s, %s, %s2)
                    """,
                    (date.today(), model_name, rolling_acc, ll, brier)
                )

                print(
                    f"[{model_name}] Logged metrics ({len(graded_rows)} games) ->"
                    f"Acc: {rolling_acc: .1%}, Log Loss: {ll: .4f}, Brier: {brier : .4f}"
                )

            else:
                print(f"[{model_name}] No graded predictions yet.")

        conn.commit()
        print("\n Success! Champion/Challenger pipeline finished.")
    
    except Exception as e:
        conn.rollback()
        print(f"Error in prediction pipeline: {e}")
    
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    run_prediction_pipeline()