# From Chess Ratings to Machine Learning: Forecasting World Cup 2026

Chess Elo already predicts football surprisingly well. This project asks the next question: **what does machine learning add on top of Elo?**

A gradient-boosting model sees Elo ratings plus everything else extractable from 49,000+ international matches — recent form, goal-scoring trends, rest days, head-to-head history, tournament importance, home advantage — and outputs a calibrated **win / draw / loss probability** for any matchup. It is graded **walk-forward** on four World Cups (2014, 2018, 2022, 2026): for each tournament it trains only on matches played before it, exactly the situation a real forecaster faces.

## Results (walk-forward, no leakage)

| World Cup | Matches | Elo acc (decisive) | ML acc (decisive) | Elo log loss | ML log loss |
|---|---|---|---|---|---|
| 2014 | 64 | 72.5% | **74.5%** | **0.929** | 0.934 |
| 2018 | 64 | **70.6%** | 66.7% | **0.980** | 0.985 |
| 2022 | 64 | **71.4%** | 65.3% | 1.078 | **1.068** |
| 2026 (live) | 88 | 86.2% | **87.7%** | 0.869 | **0.854** |

Three honest takeaways:

1. **Elo is a remarkably complete summary of team strength.** Form, goals, and rest add only a small edge — most of their signal is already inside the rating. Anyone claiming huge gains over Elo from public data alone is probably leaking the future into their features.
2. **What ML genuinely adds is a proper three-way probability.** Elo gives one expected score; the model gives separate win/draw/loss probabilities that are well calibrated (see `outputs/calibration.png` — when it says 70%, the favorite wins ~70% of the time). That is exactly what you need to compare against bookmaker odds.
3. **The model updates itself.** The dataset refreshes as World Cup 2026 knockout matches finish; one command re-trains everything on the newest results.

## Quick start

```bash
git clone https://github.com/<you>/wc-elo-ml.git
cd wc-elo-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                  # downloads live data, trains, evaluates, saves plots
python predict.py "Spain" "Argentina"        # neutral ground
python predict.py "France" "Brazil" --home   # France at home
python update.py                 # re-fetch newest results and retrain (run after each matchday)
```

Example output:

```
Spain  vs  Argentina  (neutral ground)
  Elo: 2227 vs 2216
  Spain                win   38.4%
  Draw                       25.8%
  Argentina            win   35.8%
```

## Project layout

```
data.py       download the live match archive (martj42/international_results)
elo.py        the chess rating engine: expected score + K-weighted updates
features.py   one chronological pass building 19 leak-free features per match
train.py      walk-forward evaluation on 4 World Cups + final model + plots
predict.py    CLI: win/draw/loss probabilities for any matchup, on current state
update.py     re-fetch results and retrain (the "self-learning" loop)
outputs/      model.joblib, team_state.json, calibration.png, results table
```

## Method notes

- **No look-ahead leakage.** Every feature is computed strictly before the match it describes, then the state updates with the result. Predictions never see their own outcome.
- **Elo construction** follows the World Football Elo Ratings convention: K from 20 (friendlies) to 55 (World Cup), 65-point home advantage, sub-linear goal-margin multiplier.
- **Model:** `HistGradientBoostingClassifier`, heavily regularized (depth 3, L2 = 5, min 80 samples/leaf) — with ~50k matches and noisy outcomes, restraint beats depth. Deep nets were considered and rejected: at this data size they only overfit.
- **What is *not* in the data:** injuries, lineups, squad chemistry. These do not exist in free public archives; claiming them would be dishonest. The right upgrade path is paid event data (Opta/StatsBomb) — the pipeline here is built so richer features slot straight into `features.py`.

## Disclaimer

Teaching project. Probabilities are model output, not betting advice.
