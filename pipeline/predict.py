import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import joblib
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from sklearn.metrics import log_loss, brier_score_loss

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
ET = ZoneInfo("America/New_York")

MODEL_VERSIONS = ["rf_v2", "gb_v2"]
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


def get_latest_team_stats(conn):
    """Compute 10-game rolling stats, rest days, and Elo from completed Neon games."""
    df = pd.read_sql(
        """
        SELECT game_date, home_team, away_team, home_score, away_score, home_win
        FROM games
        WHERE home_win IS NOT NULL
        ORDER BY game_date ASC;
        """,
        conn,
    )
    if df.empty:
        return {}

    df["game_date"] = pd.to_datetime(df["game_date"])

    # Compute sequential Elo ratings
    elo = {}
    for _, row in df.iterrows():
        h_team, a_team = row["home_team"], row["away_team"]
        h_elo = elo.get(h_team, 1500.0)
        a_elo = elo.get(a_team, 1500.0)
        expected_home = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 100.0)) / 400.0))
        actual_home = 1.0 if row["home_win"] else 0.0
        delta = 20.0 * (actual_home - expected_home)
        elo[h_team] = h_elo + delta
        elo[a_team] = a_elo - delta

    # Build per-team game logs for rolling 10-game stats & last played date
    home_logs = pd.DataFrame(
        {
            "game_date": df["game_date"],
            "team": df["home_team"],
            "win": df["home_win"].astype(int),
            "pts_diff": (df["home_score"].fillna(0) - df["away_score"].fillna(0)).astype(float),
        }
    )
    away_logs = pd.DataFrame(
        {
            "game_date": df["game_date"],
            "team": df["away_team"],
            "win": (~df["home_win"].astype(bool)).astype(int),
            "pts_diff": (df["away_score"].fillna(0) - df["home_score"].fillna(0)).astype(float),
        }
    )
    logs = pd.concat([home_logs, away_logs]).sort_values("game_date")

    stats = {}
    for team, grp in logs.groupby("team"):
        last_10 = grp.tail(10)
        stats[team] = {
            "win_pct_10": float(last_10["win"].mean()),
            "pts_diff_10": float(last_10["pts_diff"].mean()),
            "last_game_date": grp["game_date"].iloc[-1],
            "elo": elo.get(team, 1500.0),
        }
    return stats


def build_matchup_row(home_team, away_team, game_date, team_stats):
    default = {"win_pct_10": 0.5, "pts_diff_10": 0.0, "last_game_date": None, "elo": 1500.0}
    h = team_stats.get(home_team, default)
    a = team_stats.get(away_team, default)

    gd = pd.to_datetime(game_date)
    h_rest = min((gd - h["last_game_date"]).days, 7) if h["last_game_date"] is not None else 3
    a_rest = min((gd - a["last_game_date"]).days, 7) if a["last_game_date"] is not None else 3

    row = {
        "home_win_pct_10": h["win_pct_10"],
        "away_win_pct_10": a["win_pct_10"],
        "home_pts_diff_10": h["pts_diff_10"],
        "away_pts_diff_10": a["pts_diff_10"],
        "win_pct_diff": h["win_pct_10"] - a["win_pct_10"],
        "pts_diff_gap": h["pts_diff_10"] - a["pts_diff_10"],
        "home_rest_days": float(max(h_rest, 0)),
        "away_rest_days": float(max(a_rest, 0)),
        "rest_diff": float(max(h_rest, 0) - max(a_rest, 0)),
        "home_elo": h["elo"],
        "away_elo": a["elo"],
        "elo_diff": h["elo"] - a["elo"],
    }
    return pd.DataFrame([row])[FEATURE_COLS]


def run_prediction_pipeline():
    models = {name: joblib.load(f"models/{name}.joblib") for name in MODEL_VERSIONS}
    team_stats = None

    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    try:
        # STEP 1: Predict upcoming games for each V2 model
        for model_name, model in models.items():
            cur.execute(
                """
                SELECT g.game_id, g.game_date, g.home_team, g.away_team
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
                    print("Computing latest 10-game rolling stats, rest days & Elo from Neon...")
                    team_stats = get_latest_team_stats(conn)

                for game_id, game_date, home_team, away_team in upcoming_games:
                    X = build_matchup_row(home_team, away_team, game_date, team_stats)
                    home_prob = round(float(model.predict_proba(X)[0, 1]), 4)
                    predicted_winner = home_team if home_prob >= 0.5 else away_team

                    cur.execute(
                        """
                        INSERT INTO predictions (game_id, model_version, home_win_prob, predicted_winner)
                        VALUES (%s, %s, %s, %s);
                        """,
                        (game_id, model_name, home_prob, predicted_winner),
                    )
                    print(f"[{model_name}] {away_team} @ {home_team} -> {predicted_winner} (Home: {home_prob:.1%})")
            else:
                print(f"[{model_name}] No new upcoming games to predict.")

        # STEP 2: Grade ungraded predictions whose games are Final
        cur.execute(
            """
            UPDATE predictions p
            SET is_correct = (
                (p.predicted_winner = g.home_team AND g.home_win = TRUE)
                OR (p.predicted_winner = g.away_team AND g.home_win = FALSE)
            )
            FROM games g
            WHERE p.game_id = g.game_id AND g.home_win IS NOT NULL AND p.is_correct IS NULL;
            """
        )
        print(f"\nGraded {cur.rowcount} completed prediction(s).")

        # STEP 3: Compute and log rolling metrics for each V2 model
        today_et = datetime.now(ET).date()
        for model_name in MODEL_VERSIONS:
            cur.execute(
                """
                SELECT g.home_win, p.home_win_prob, p.is_correct
                FROM predictions p
                JOIN games g ON p.game_id = g.game_id
                WHERE p.model_version = %s AND p.is_correct IS NOT NULL
                ORDER BY p.created_at DESC
                LIMIT 50;
                """,
                (model_name,),
            )
            graded_rows = cur.fetchall()

            if graded_rows:
                y_true = [1 if row[0] else 0 for row in graded_rows]
                y_proba = [float(row[1]) for row in graded_rows]
                correct_flags = [1 if row[2] else 0 for row in graded_rows]

                rolling_acc = sum(correct_flags) / len(correct_flags)
                ll = float(log_loss(y_true, y_proba, labels=[0, 1]))
                brier = float(brier_score_loss(y_true, y_proba))

                cur.execute(
                    """
                    INSERT INTO model_metrics (eval_date, model_version, rolling_accuracy, log_loss, brier_score)
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    (today_et, model_name, rolling_acc, ll, brier),
                )
                print(
                    f"[{model_name}] Logged metrics ({len(graded_rows)} games) -> "
                    f"Acc: {rolling_acc:.1%}, Log Loss: {ll:.4f}, Brier: {brier:.4f}"
                )
            else:
                print(f"[{model_name}] No graded predictions yet.")

        conn.commit()
        print("\nSuccess! V2 Champion/Challenger pipeline finished.")

    except Exception as e:
        conn.rollback()
        print(f"Error in prediction pipeline: {e}", file=sys.stderr)
        sys.exit(1)

    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    run_prediction_pipeline()