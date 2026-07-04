"""Monte-Carlo simulation of the remaining World Cup 2026 bracket.

Reads bracket.json (edit it as results come in), simulates the knockout tree
N times using the trained model's win/draw/loss probabilities, and reports
each team's chance of reaching the quarterfinals, semifinals, final, and
winning the trophy.

Drawn knockout ties go to extra time / penalties: the tie is resolved by the
two teams' win probabilities renormalized against each other.

Home advantage: from the quarterfinals on, every venue is in the USA, so only
the United States gets the home flag in later rounds. Per-tie home flags for
the round of 16 are set in bracket.json.

Usage:
    python simulate.py            # 10,000 tournaments
    python simulate.py 50000      # more precision
"""
import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib

from predict import team_features

RNG = np.random.default_rng(42)
US_HOME_LATER_ROUNDS = "United States"   # only host left after the round of 16


def match_probs(model, state, a, b, home_flag):
    """(p_a_wins_tie, p_b_wins_tie) after resolving draws by renormalized win odds."""
    neutral = home_flag is None
    if home_flag == b:                    # model expects the home side first
        a, b = b, a
        X = team_features(state, a, b, neutral=False)
        p_away, p_draw, p_home = model.predict_proba(X)[0]
        swap = True
    else:
        X = team_features(state, a, b, neutral=neutral)
        p_away, p_draw, p_home = model.predict_proba(X)[0]
        swap = False
    # split the draw mass by relative strength (extra time + penalties)
    ph = p_home + p_draw * (p_home / (p_home + p_away))
    pa = 1.0 - ph
    return (pa, ph) if swap else (ph, pa)


def home_flag_for(a, b, round_name):
    if round_name == "R16":
        return None  # handled by bracket.json flags
    return US_HOME_LATER_ROUNDS if US_HOME_LATER_ROUNDS in (a, b) else None


def simulate(n_sims=10_000):
    model = joblib.load("outputs/model.joblib")
    with open("outputs/team_state.json") as f:
        state = json.load(f)
    with open("bracket.json") as f:
        bracket = json.load(f)

    # Pre-compute round-of-16 tie probabilities (they never change)
    r16 = bracket["round_of_16"]  # list of 8, in bracket order
    r16_p = []
    for tie in r16:
        if "winner" in tie:
            r16_p.append(None)
        else:
            flag = tie.get("home")
            r16_p.append(match_probs(model, state, tie["a"], tie["b"], flag))

    prob_cache = {}

    def tie_prob(a, b, rnd):
        key = (a, b, rnd)
        if key not in prob_cache:
            prob_cache[key] = match_probs(model, state, a, b,
                                          home_flag_for(a, b, rnd))
        return prob_cache[key]

    reach = {r: defaultdict(int) for r in ("QF", "SF", "Final", "Champion")}

    for _ in range(n_sims):
        # round of 16
        qf_teams = []
        for tie, p in zip(r16, r16_p):
            if p is None:
                qf_teams.append(tie["winner"])
            else:
                qf_teams.append(tie["a"] if RNG.random() < p[0] else tie["b"])
        for t in qf_teams:
            reach["QF"][t] += 1
        # QF pairs follow FIFA bracket: (0,1), (2,3), (4,5), (6,7)
        sf_teams = []
        for i in range(0, 8, 2):
            a, b = qf_teams[i], qf_teams[i + 1]
            p = tie_prob(a, b, "QF")
            sf_teams.append(a if RNG.random() < p[0] else b)
        for t in sf_teams:
            reach["SF"][t] += 1
        # SF: (0,1), (2,3)
        finalists = []
        for i in range(0, 4, 2):
            a, b = sf_teams[i], sf_teams[i + 1]
            p = tie_prob(a, b, "SF")
            finalists.append(a if RNG.random() < p[0] else b)
        for t in finalists:
            reach["Final"][t] += 1
        a, b = finalists
        p = tie_prob(a, b, "Final")
        reach["Champion"][a if RNG.random() < p[0] else b] += 1

    teams = sorted(reach["QF"], key=lambda t: -reach["Champion"][t])
    table = pd.DataFrame({
        "Team": teams,
        "Quarterfinal": [reach["QF"][t] / n_sims for t in teams],
        "Semifinal": [reach["SF"][t] / n_sims for t in teams],
        "Final": [reach["Final"][t] / n_sims for t in teams],
        "Champion": [reach["Champion"][t] / n_sims for t in teams],
    })
    for c in table.columns[1:]:
        table[c] = (table[c] * 100).round(1)
    table.to_csv("outputs/trophy_odds.csv", index=False)
    print(f"\n{n_sims:,} simulated tournaments\n")
    print(table.to_string(index=False))
    print("\nSaved to outputs/trophy_odds.csv")
    return table


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    simulate(n)
