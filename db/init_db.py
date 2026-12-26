import os                       # Lets python read the environment variables from the system
import psycopg2                 # PostgreSQL driver that lets python talk to Neon
from dotenv import load_dotenv  # Loads kwy-value airs from your local .env files. 

# 1 load the .env file so os.getnav() can find the DATABASE_URL
load_dotenv()

# 2 Grab the Neon connection string from the .env file 
DATABASE_URL = os.getenv("DATABASE_URL")

def init_db():

    # Saftey check: stop immediately if the DATABASE_URL is not found or .env file is missing/misspelled
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is not set in the .env file")

    # Open a connection to Neon PostgreSQL database
    conn = psycopg2.connect(DATABASE_URL)

    # Create a cursor-this object that actually executes the SQL commands
    cur = conn.cursor()

    try:

        # Table 1: Stores every NBA game and its final outcome
        # IF NOT EXISTS makes this script safe to re run without crashing
        cur.execute("""
            CREATE TABLE IF NOT EXISTS games (
                game_id VARCHAR(20) PRIMARY KEY,     -- Unique NBA game ID
                game_date DATE NOT NULL,             -- Date the game is played
                home_team VARCHAR(10) NOT NULL,      -- 3-letter team code for the home team
                away_team VARCHAR(10) NOT NULL,      -- 3-letter team code for the away team
                home_score INTEGER,                  -- NULL before the game finishes
                away_score INTEGER,                  -- NULL before the game finishes
                home_win BOOLEAN                     -- TRUE if home team won, NULL until final
            );
        """)

        # Table 2: Stores the model's predictions before each game tipoff and grades them late
        cur.execute("""
            CREATE TABLE IF NOT EXISTS predictions(
                id SERIAL PRIMARY KEY,                            -- Auto-incrementing unique row ID
                game_id VARCHAR(20) REFERENCES games(game_id),    -- Foreign key linking to game table
                model_version VARCHAR(50) NOT NULL,               -- Tracks which model made the pick 
                home_win_prob FLOAT NOT NULL,                     -- Predicted probability (0.0 to 1.0)
                predicted_winner VARCHAR(10) NOT NULL,            -- 3-letter code of the predicted winner
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,   -- Auto-stamps when prediction is made
                is_correct BOOLEAN                                -- Fills in the next day when the game is done
            );
        """)

        # Table 3: Tracks how the model is performing over time (drift detection)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_metrics(
                id SERIAL PRIMARY KEY,                -- Auto-incrementing unique row ID
                eval_date DATE NOT NULL,              -- Date the evaluation was run
                model_version VARCHAR(50) NOT NULL,   -- Which model version was evaluated 
                rolling_accuracy FLOAT,               -- percent of recent gamses predicted correctly
                log_loss FLOAT,                       -- Penalizes confident wrong prediction
                brier_score FLOAT                     -- Measures probability caliberation (lower the better)
            );
        """)

        # Save/commit all three tables creation to the database perminantely
        conn.commit()
        print("Successfully created tables (or already exists) in Neon")

    except Exception as e:
        # If anything fails, undo partial changes so the database stays clean
        conn.rollback()
        print(f"Error creating table: {e}")
    
    finally:
        # Always close the cursor and connection so you don't leak database connections
        cur.close()
        conn.close()

# Only run init_db() when you execute this file directly (not if another file imports it)
if __name__ == "__main__":
    init_db()