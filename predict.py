"""Predict any upcoming matchup with the trained model.

Usage:
    python predict.py "Spain" "Argentina"            # neutral ground (World Cup)
    python predict.py "France" "Brazil" --home       # first team at home

Run train.py (or update.py) first so outputs/model.joblib and
outputs/team_state.json reflect the latest results.
"""
import argparse
import json
from datetime import date

import numpy as np
import pandas as pd
import joblib

from elo import HOME_ADVANTAGE
from features import FEATURES


def team_features(state, home, away, neutral=True, k=55):
    elo_r = state["elo"]
    for t in (home, away):
        if t not in elo_r:
            raise SystemExit(f"Unknown team: {t!r} — use the exact name from the dataset.")

    def block(t):
        form = state["form"].get(t, [])
        return {
            "form5": float(np.mean(form[-5:])) if form else 0.5,
            "form10": float(np.mean(form)) if form else 0.5,
            "gf5": float(np.mean(state["gf"].get(t, []) or [1.0])),
            "ga5": float(np.mean(state["ga"].get(t, []) or [1.0])),
            "rest": min((date.today() - date.fromisoformat(
                state["last_date"][t])).days, 60) if t in state["last_date"] else 60,
            "played": state["played"].get(t, 0),
        }

    bh, ba = block(home), block(away)
    row = {
        "elo_home": elo_r[home], "elo_away": elo_r[away],
        "elo_gap": elo_r[home] - elo_r[away] + (0 if neutral else HOME_ADVANTAGE),
        "form5_home": bh["form5"], "form10_home": bh["form10"],
        "form5_away": ba["form5"], "form10_away": ba["form10"],
        "gf5_home": bh["gf5"], "ga5_home": bh["ga5"],
        "gf5_away": ba["gf5"], "ga5_away": ba["ga5"],
        "rest_home": bh["rest"], "rest_away": ba["rest"],
        "played_home": bh["played"], "played_away": ba["played"],
        "h2h_mean": 0.5, "h2h_n": 0,   # conservative: no head-to-head prior
        "neutral": int(neutral), "k_weight": k,
    }
    return pd.DataFrame([row])[FEATURES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("home"); ap.add_argument("away")
    ap.add_argument("--home", dest="home_adv", action="store_true",
                    help="first team plays at home (default: neutral ground)")
    args = ap.parse_args()

    model = joblib.load("outputs/model.joblib")
    with open("outputs/team_state.json") as f:
        state = json.load(f)

    X = team_features(state, args.home, args.away, neutral=not args.home_adv)
    p_away, p_draw, p_home = model.predict_proba(X)[0]
    print(f"\n{args.home}  vs  {args.away}"
          f"  ({'home ground' if args.home_adv else 'neutral ground'})")
    print(f"  Elo: {state['elo'][args.home]:.0f} vs {state['elo'][args.away]:.0f}")
    print(f"  {args.home:<20} win  {p_home:6.1%}")
    print(f"  {'Draw':<20}      {p_draw:6.1%}")
    print(f"  {args.away:<20} win  {p_away:6.1%}\n")


if __name__ == "__main__":
    main()
