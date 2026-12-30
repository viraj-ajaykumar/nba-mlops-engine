# 🏀 NBA MLOps Prediction Engine

An automated, end-to-end Machine Learning Operations (MLOps) pipeline that ingests daily NBA slates, computes rolling team performance and Elo ratings, runs live **Champion vs. Challenger** win-probability models, grades completed games, and tracks rolling evaluation metrics on a live dashboard.

**Live Dashboard:** [frontend-sigma-mauve-90.vercel.app](https://frontend-sigma-mauve-90.vercel.app)

---

## Architecture & Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Data Ingestion** | Python, `nba_api` (`cdn.nba.com`), ESPN Scoreboard API | Syncs daily matchups and backfills final scores without cloud IP blocks |
| **Database** | Neon (Serverless PostgreSQL), `psycopg2` | Stores `games`, `predictions`, and `model_metrics` |
| **ML Pipeline** | Scikit-Learn, Pandas, NumPy, Joblib | Feature engineering, V2 model training, inference, and automated grading |
| **Orchestration** | GitHub Actions + `cron-job.org` (`workflow_dispatch`) | Triggers daily runs at 11:00 AM and 2:00 PM EST without GitHub cron delays |
| **Backend API** | FastAPI, Uvicorn (hosted on Render) | Serves `/api/predictions` and `/api/metrics` |
| **Frontend** | React, Vite, Tailwind CSS (hosted on Vercel) | Displays live leaderboard, daily picks, model splits, and graded outcomes |

---

## Model & Feature Engineering (V2)

Both models are trained on 4 seasons of NBA regular-season data (`2023-24` through `2026-27`) using a chronological 80/20 train/validation split to prevent data leakage. All rolling features are shifted by one game so predictions only use prior knowledge.

### Feature Set (12 Features)
* **Recent Form (10-Game Rolling):** `home_win_pct_10`, `away_win_pct_10`, `win_pct_diff`
* **Scoring Margin (10-Game Rolling):** `home_pts_diff_10`, `away_pts_diff_10`, `pts_diff_gap`
* **Schedule Fatigue (Rest Days, capped at 7):** `home_rest_days`, `away_rest_days`, `rest_diff`
* **Opponent-Adjusted Strength (Sequential Elo, K=20, Home Court +100):** `home_elo`, `away_elo`, `elo_diff`

### Validation Performance (Holdout Split)

| Model | Role | Validation Accuracy | Log Loss | Brier Score |
| :--- | :--- | :---: | :---: | :---: |
| **Random Forest (`rf_v2`)** | Champion | **69.1%** | **0.5816** | **0.1988** |
| **Gradient Boosting (`gb_v2`)** | Challenger | 68.0% | 0.5957 | 0.2048 |

---

## Key Engineering Solutions

* **Cloud-Safe Data Pipeline:** `stats.nba.com` blocks cloud runner IPs (causing timeouts on GitHub Actions). The production pipeline uses `cdn.nba.com` for live slates, ESPN's public scoreboard API for backfilling final scores, and computes all 12 inference features directly from Neon PostgreSQL.
* **Deterministic Scheduling:** GitHub Actions' native `schedule` trigger can experience multi-hour queuing delays on the free tier. The workflow is instead triggered externally via `cron-job.org` hitting GitHub's `workflow_dispatch` API at 11:00 AM and 2:00 PM EST.
* **Automated Champion/Challenger Evaluation:** Every run grades previously ungraded predictions once games go final, then logs rolling 50-game **Accuracy**, **Log Loss**, and **Brier Score** for both `rf_v2` and `gb_v2`.

---

## Project Structure

```text
NBA-mlops-engine/
├── .github/workflows/
│   └── daily_pipeline.yml   # Automated ingest + predict + grade workflow
├── backend/                 # FastAPI service deployed on Render
├── frontend/                # React + Vite + Tailwind dashboard deployed on Vercel
├── models/
│   ├── rf_v2.joblib         # Champion Random Forest model
│   └── gb_v2.joblib         # Challenger Gradient Boosting model
├── pipeline/
│   ├── train.py             # Historical data fetch, feature engineering & model training
│   ├── ingest.py            # Daily slate sync (NBA CDN) & score backfill (ESPN API)
│   └── predict.py           # Rolling feature computation, inference, grading & metrics
└── requirements.txt
```

---

## Local Setup

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/viraj-ajaykumar/nba-mlops-engine.git](https://github.com/viraj-ajaykumar/nba-mlops-engine.git)
cd nba-mlops-engine
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```env
DATABASE_URL=postgresql://<user>:<password>@<neon-host>/<dbname>?sslmode=require
```

### 3. Run the Pipeline Locally
```bash
# Train V2 models (saves to models/rf_v2.joblib and models/gb_v2.joblib)
python pipeline/train.py

# Sync today's games and backfill completed scores
python pipeline/ingest.py

# Generate predictions, grade finished games, and log rolling metrics
python pipeline/predict.py
```

### 4. Run the Frontend Locally
```bash
cd frontend
npm install
npm run dev
```
