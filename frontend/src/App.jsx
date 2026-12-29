import { use } from "react";
import { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function App() {
  const [predictions, setPredictions] = useState([]);
  const [metrics, setMetrics] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([
      fetch(`${API_BASE}/api/predictions`).then((r) => r.json()),
      fetch(`${API_BASE}/api/metrics`).then((r) => r.json()),
    ])
      .then(([predsData, metricsData]) => {
        setPredictions(predsData);
        setMetrics(metricsData);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  //Latest metric row per model
  const latestMetrics = {};
  for (const row of metrics) {
    if (!latestMetrics[row.model_version]){
      latestMetrics[row.model_version] = row;
    }
  }

  //Group predictions by game_id
  const gamesMap = {};
  for (const p of predictions){
    if (!gamesMap[p.game_id]){
      gamesMap[p.game_id] = { game_id: p.game_id, game_date: p.game_date, home_team: p.home_team, away_team: p.away_team, home_win: p.home_win, models: {}, };
    }
    gamesMap[p.game_id].models[p.model_version] = p;
  }

  const games = Object.values(gamesMap);

  if (loading){
    return (
      <div className = "min-h-screen bg-slate-950 text-slate-200 flex items-center justify-center">
        Loading NBA MLOps Engine...
      </div>
    );
  }

  if (error){
    return (
      <div className = "min-h-screen bg-slate-950 text-red-400 flex items-center justify-center">
        API Error: {error} (Is Uvicorn running on port 8000?)
      </div>
    );
  }

  return(
    <div className = "min-h-screen bg-slate-950 text-slate-100 p-6 md: p-10">
      <div className = "max-w-5xl mx-auto space-y-8">
        {/* Header */}
        <header className = "flex flex-col sm:flex-row sm:items-center sm:justify-between border-b border-slate-800 pb-5 gap-2">
          <div>
            <h1 className = "text-3xl font-bold tracking-tight">
              NBA MLOps Prediction Engine
            </h1>
            <p className = "text-slate-400 text-sm mt-1">
              Live Champion (Random Forest) vs. Challenger (Gradient Boosting) Pipeline
            </p>
          </div>
          <span className = "inline-flex items-center gap-2 text-xs font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 px-3 py-1.5 rounded-full w-ft">
            <span className = "h-2 w-2 rounded-full bg-emerald-400 animate-pulse"/>
              Automated via Github Actions
          </span>
        </header>

        {/* Champion vs Challeneger Metrics */}
        <section>
          <h2 className = "text-lg font-semibold text-slate-200 mb-3">
            Model Performance Leaderboard
          </h2>
          <div className = "grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              {key: "rf_v1", label: "Champion - Random Forest (rf_v1)" },
              {key: "gb_v1", label: "Challenger - Gradient Boosting (gb_v1)" },
            ].map(({key, label}) => {
              const m = latestMetrics[key];
              return (
                <div 
                  key = {key}
                  className = "bg-slate-900 border border-slate-800 rounded-xl p-5"
                >
                  <div className = "flex items-center justify-between mb-4">
                    <h3 className = "font-semibold text-slate-100"> {label} </h3>
                      <span className = "text-xs text-slate-400">
                        {m ? `Updated ${m.eval_date}` : "No data"}
                      </span>
                  </div>
                  <div className = "grid grid-cols-3 gap-3 text-center">
                    <div className = "bg-slate-950/70 rounded-lg p-3">
                    <p className = "text-xs text-slate-400"> Accuracy </p>
                    <p className = "text-xl font-bold text-indigo-400 mt-1">
                      {m ? `${(m.rolling_accuracy * 100).toFixed(1)}%`: "-"}
                    </p>
                    </div>
                    <div className = "bg-slate-950/70 rounded-lg p-3">
                    <p className = "text-xs text-slate-400"> Log Loss </p>
                    <p className = "text-xl font-bold text-slate-100 mt-1">
                      {m ? m.log_loss.toFixed(4): "-"}
                    </p>
                    </div>
                    <div className = "bg-slate-950/70 rounded-lg p-3">
                    <p className = "text-xs text-slate-400"> Brier Score </p>
                    <p className = "text-xl font-bold text-slate-100 mt-1">
                      {m ? m.brier_score.toFixed(4): "-"}
                    </p>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Games & Predictions Table */}
        <section>
          <h2 className = "text-lg font-semibold text-slate-200 mb-3">
            Prediction &amp; Results ({games.length} Games)
          </h2>
          <div className = "overflow-x-auto bg-slate-900 border border-slate-800 rounded-xl">
            <table className = "w-full text-left text-sm">
            <thead className="bg-slate-900/80 border-b border-slate-800 text-slate-400 uppercase text-xs">
              <tr>
                <th className="py-3 px-4">Date</th>
                <th className="py-3 px-4">Matchup</th>
                <th className="py-3 px-4">Champion (rf_v1)</th>
                <th className="py-3 px-4">Challenger (gb_v1)</th>
                <th className="py-3 px-4">Outcome</th>
              </tr>
            </thead>
              <tbody className = "divide-y divide-slate-800">
                {games.map((g) => {
                  const rf = g.models.rf_v1;
                  const gb = g.models.gb_v1;
                  const split = rf && gb && rf.predicted_winner != gb.predicted_winner;
                  const renderPick = (p) => {
                    if (!p) return "-";
                    const prob = (p.home_win_prob * 100).toFixed(1);
                    const badge = 
                      p.is_correct == true
                        ? "text-emerald-400"
                        : p.is_correct == false
                        ? "text-rose-400"
                        : "text-slate-300";
                    return (
                      <div>
                        <span className = {'font-semibold ${badge}'}>
                          {p.predicted_winner}
                        </span>
                        <span className = "text-xs text-slate-400 ml-2">
                          (Home {prob}%)
                        </span>
                      </div>
                    );
                  };

                  return(
                    <tr key = {g.game_id} className = "hover:bg-slate-800/40">
                      <td className = "py-3.5 px-4 text-slate-400 whitespace-nowrap">
                        {g.game_date}
                      </td>
                      <td className = "py-3.5 px-4 font-medium whitespace-nowrap">
                        {g.away_team} @ {g.home_team}
                        {split && (
                          <span className = "ml-2 text-[10px] uppercase font-semibold bg-amber-500/15 text-amber-400 px-2 py-0.5 rounded">
                            Split
                          </span>
                        )}
                      </td>
                      <td className = "py-3.5 px-4"> {renderPick(rf)} </td>
                      <td className = "py-3.5 px-4"> {renderPick(gb)} </td>
                      <td className = "py-3.5 px-4 whitespace-nowrap">
                        {g.home_win == null ? (
                          <span className = "text-xs bg-slate-800 text-slate-300 px-2.5 py-1 rounded-full">
                            Upcoming
                          </span>
                        ) : (
                          <span className = "text-xs bg-indigo-500/15 text-indigo-300 px-2.5 py-1 rounded-full font-medium">
                            Winner: {g.home_win ? g.home_team : g.away_team}
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}