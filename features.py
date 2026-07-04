"""Build the feature matrix with a single chronological pass.

Every feature for a match is computed strictly BEFORE that match is played,
then the state (Elo, form, goals, head-to-head) is updated with its result.
This guarantees walk-forward validity: no prediction ever sees its own outcome.

Features per match (home perspective):
  elo_home, elo_away, elo_gap      ratings + gap incl. home advantage
  form5 / form10 (each side)       mean points (1/0.5/0) over last 5 / 10 games
  gf5, ga5 (each side)             goals for / against per game, last 5
  rest_home, rest_away             days since last match (capped at 60)
  played_home, played_away         career matches (rating reliability proxy)
  h2h_mean, h2h_n                  home side's mean score vs this rival, count
  neutral, k_weight                venue flag and tournament importance
Target: 0 = away win, 1 = draw, 2 = home win.
"""
from collections import defaultdict, deque
import numpy as np
import pandas as pd

from elo import Elo, k_weight

FEATURES = ["elo_home", "elo_away", "elo_gap",
            "form5_home", "form10_home", "form5_away", "form10_away",
            "gf5_home", "ga5_home", "gf5_away", "ga5_away",
            "rest_home", "rest_away", "played_home", "played_away",
            "h2h_mean", "h2h_n", "neutral", "k_weight"]


def _mean(dq, default=0.5):
    return float(np.mean(dq)) if dq else default


def build_features(games: pd.DataFrame) -> tuple[pd.DataFrame, Elo, dict]:
    elo = Elo()
    form = defaultdict(lambda: deque(maxlen=10))     # points per game
    gf = defaultdict(lambda: deque(maxlen=5))        # goals for
    ga = defaultdict(lambda: deque(maxlen=5))        # goals against
    last_date = {}
    played = defaultdict(int)
    h2h = defaultdict(lambda: deque(maxlen=5))       # (home, away) -> home scores

    rows = []
    for m in games.itertuples(index=False):
        h, a, neutral = m.home_team, m.away_team, bool(m.neutral)
        rest_h = min((m.date - last_date[h]).days, 60) if h in last_date else 60
        rest_a = min((m.date - last_date[a]).days, 60) if a in last_date else 60
        pair = h2h[(h, a)]
        rev = h2h[(a, h)]
        h2h_scores = list(pair) + [1 - s for s in rev]

        rows.append({
            "date": m.date, "home_team": h, "away_team": a,
            "tournament": m.tournament,
            "elo_home": elo.R[h], "elo_away": elo.R[a],
            "elo_gap": elo.gap(h, a, neutral),
            "form5_home": _mean(list(form[h])[-5:]), "form10_home": _mean(form[h]),
            "form5_away": _mean(list(form[a])[-5:]), "form10_away": _mean(form[a]),
            "gf5_home": _mean(gf[h], 1.0), "ga5_home": _mean(ga[h], 1.0),
            "gf5_away": _mean(gf[a], 1.0), "ga5_away": _mean(ga[a], 1.0),
            "rest_home": rest_h, "rest_away": rest_a,
            "played_home": played[h], "played_away": played[a],
            "h2h_mean": float(np.mean(h2h_scores)) if h2h_scores else 0.5,
            "h2h_n": len(h2h_scores),
            "neutral": int(neutral), "k_weight": k_weight(m.tournament),
            "target": 2 if m.home_score > m.away_score
                      else (1 if m.home_score == m.away_score else 0),
        })

        # --- update state AFTER recording the pre-match features ---
        hs, as_ = int(m.home_score), int(m.away_score)
        pts_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        elo.update(h, a, hs, as_, m.tournament, neutral)
        form[h].append(pts_h); form[a].append(1 - pts_h)
        gf[h].append(hs); ga[h].append(as_)
        gf[a].append(as_); ga[a].append(hs)
        last_date[h] = m.date; last_date[a] = m.date
        played[h] += 1; played[a] += 1
        h2h[(h, a)].append(pts_h)

    feats = pd.DataFrame(rows)
    state = {"form": {t: list(d) for t, d in form.items()},
             "gf": {t: list(d) for t, d in gf.items()},
             "ga": {t: list(d) for t, d in ga.items()},
             "last_date": {t: str(d.date()) for t, d in last_date.items()},
             "played": dict(played)}
    return feats, elo, state
