import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import psycopg2
from psycopg2.extras import RealDictCursor 

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

app = FastAPI(title = "NBA MLOps Prediction Engine API")

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["GET"],
    allow_headers = ["*"],
)

def get_connection():
    return psycopg2.connect(DATABASE_URL, cursor_factory = RealDictCursor)

@app.get("/api/health")
def health_check():
    return {"status": "ok"}

@app.get("/api/predictions")
def get_predictions():
    # Return games alongside Champion (Random forest) and Challenger (Gradient boosting) predictions
    conn = get_connection()
    cur = conn.cursor()

    try:
        cur.execute(
            """
            SELECT g.game_id, g.game_date, g.home_team, g.away_team, g.home_win, p.model_version, p.home_win_prob, p.predicted_winner, p.is_correct
            From games g 
            JOIN predictions p ON g.game_id = p.game_id
            ORDER BY g.game_date DESC, g.game_id DESC, p.model_version ASC;
            """
        )

        return cur.fetchall()
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = str(e))
    
    finally:
        cur.close()
        conn.close()

@app.get("/api/metrics")
def get_metrics():
    # Return logged evaluation metrics (accuracy, log loss, Brier score) by model
    conn = get_connection()
    cur = conn.cursor()

    try:
        cur.execute(
            """
            SELECT *
            FROM model_metrics 
            ORDER BY eval_date DESC, model_version ASC;
            """
        )
        return cur.fetchall()
    
    except Exception as e:
        raise HTTPException(status_code = 500, detail = str(e))
    
    finally:
        cur.close()
        conn.close()