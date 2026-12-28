import os
import psycopg2
from dotenv import load_dotenv
from nba_api.live.nba.endpoints import scoreboard
from nba_api.stats.endpoints import leaguegamefinder

# Load DATABASE_URL from .env
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

def ingest_todays_game():

    # 1. Fetch live NBA scoreboard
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

            # Only save final scores and winner if the game is finished (status == 3)
            if status == 3:
                home_score = game["homeTeam"]["score"]
                away_score = game["awayTeam"]["score"]
                home_win = home_score > away_score
            else:
                home_score = None
                away_score = None
                home_win = None
            
            # 3. Insert the game, or update it if it's already in the table (UPSERT)
            cur.execute(
                """
                INSERT INTO games (game_id, game_date, home_team, away_team, home_score, away_score, home_win)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (game_id) DO UPDATE SET
                    home_score = EXCLUDED.home_score,
                    away_score = EXCLUDED.away_score,
                    home_win = EXCLUDED.home_win;
                """,
                (game_id, game_date, home_team, away_team, home_score, away_score, home_win), 
            )

            print(f"Saved: {away_team} @ {home_team} | Status: {game['gameStatusText']}")

        conn.commit()
        print(f"\nSuccess! {len(games)} synced to Neon for{game_date}.")

    except Exception as e:
        conn.rollback()
        print(f"Error ingesting games: {e}")

    finally:
        cur.close()
        conn.close()

def backfill_completed_games():
    # Updates home_win in Neon for any past games that are still a NULL
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()

    try:
        cur.execute("SELECT game_id FROM games WHERE home_win is null")
        pending_ids = {row[0] for row in cur.fetchall()}

        if not pending_ids:
            print("No pending games to backfill")
            return
        
        finder = leaguegamefinder.LeagueGameFinder(
            season_nullable = "2026-27",
            league_id_nullable = "00",
            season_type_nullable = "Regular Season",
        )
        df = finder.get_data_frames()[0]
        home_games = df[df["MATCHUP"].str.contains("vs.", na = False)].dropna(subset = ["WL"])

        updated = 0

        for _, row in home_games.iterrows():
            gid = str(row["GAME_ID"])

            if gid in pending_ids:
                home_win = bool(row["WL"] == "W")
                cur.execute(
                    "UPDATE games SET home_win = %s WHERE game_id = %s;",
                    (home_win, gid)
                )
                updated += 1
        
        conn.commit()
        print (f"Backfilled {updated} completed game(s) in Neon")
    
    except Exception as e:
        conn.rollback()
        print(f"Error backfilling games: {e}")
    
    finally:
        cur.close()
        conn.close()
    
if __name__ == "__main__":
    ingest_todays_game()
    backfill_completed_games()