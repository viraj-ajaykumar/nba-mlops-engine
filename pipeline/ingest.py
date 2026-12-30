import os
import sys
import requests
import psycopg2
from dotenv import load_dotenv
from nba_api.live.nba.endpoints import scoreboard

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

ESPN_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)

# Map ESPN's few non-standard team abbreviations to NBA.com tricodes
ESPN_TO_NBA_ABBR = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}


def normalize_abbr(abbr: str) -> str:
    return ESPN_TO_NBA_ABBR.get(abbr, abbr)


def ingest_todays_game():
    # 1. Fetch live NBA scoreboard (cdn.nba.com works on GitHub Actions)
    board = scoreboard.ScoreBoard()
    game_date = board.score_board_date
    games = board.games.get_dict()

    if not games:
        print("No NBA games found for today.")
        return

    # 2. Connect to Neon PostgreSQL
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    try:
        for game in games:
            game_id = game["gameId"]
            home_team = game["homeTeam"]["teamTricode"]
            away_team = game["awayTeam"]["teamTricode"]
            status = game["gameStatus"]  # 1 = Scheduled, 2 = Live, 3 = Final

            if status == 3:
                home_score = game["homeTeam"]["score"]
                away_score = game["awayTeam"]["score"]
                home_win = home_score > away_score
            else:
                home_score = None
                away_score = None
                home_win = None

            cur.execute(
                """
                INSERT INTO games (game_id, game_date, home_team, away_team, home_score, away_score, home_win)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (game_id) DO UPDATE SET
                    home_score = COALESCE(EXCLUDED.home_score, games.home_score),
                    away_score = COALESCE(EXCLUDED.away_score, games.away_score),
                    home_win = COALESCE(EXCLUDED.home_win, games.home_win);
                """,
                (game_id, game_date, home_team, away_team, home_score, away_score, home_win),
            )
            print(f"Saved: {away_team} @ {home_team} | Status: {game['gameStatusText']}")

        conn.commit()
        print(f"\nSuccess! {len(games)} synced to Neon for {game_date}.")

    except Exception as e:
        conn.rollback()
        print(f"Error ingesting games: {e}", file=sys.stderr)
        sys.exit(1)

    finally:
        cur.close()
        conn.close()


def backfill_completed_games():
    """Backfill final scores and home_win for any pending games via ESPN's public API."""
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    try:
        cur.execute("SELECT DISTINCT game_date FROM games WHERE home_win IS NULL;")
        pending_dates = [row[0] for row in cur.fetchall()]

        if not pending_dates:
            print("No pending games to backfill.")
            return

        updated = 0
        for gdate in pending_dates:
            date_str = str(gdate).replace("-", "")  # YYYY-MM-DD -> YYYYMMDD
            resp = requests.get(
                ESPN_SCOREBOARD_URL,
                params={"dates": date_str},
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()

            for event in data.get("events", []):
                comp = event["competitions"][0]
                if not comp["status"]["type"].get("completed", False):
                    continue

                competitors = comp["competitors"]
                home = next(c for c in competitors if c["homeAway"] == "home")
                away = next(c for c in competitors if c["homeAway"] == "away")

                home_team = normalize_abbr(home["team"]["abbreviation"])
                away_team = normalize_abbr(away["team"]["abbreviation"])
                home_score = int(home["score"])
                away_score = int(away["score"])
                home_win = home_score > away_score

                cur.execute(
                    """
                    UPDATE games
                    SET home_score = %s, away_score = %s, home_win = %s
                    WHERE game_date = %s
                      AND home_team = %s
                      AND away_team = %s
                      AND home_win IS NULL;
                    """,
                    (home_score, away_score, home_win, gdate, home_team, away_team),
                )
                updated += cur.rowcount

        conn.commit()
        print(f"Backfilled {updated} completed game(s) in Neon via ESPN.")

    except Exception as e:
        conn.rollback()
        print(f"Error backfilling games: {e}", file=sys.stderr)
        sys.exit(1)

    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    ingest_todays_game()
    backfill_completed_games()