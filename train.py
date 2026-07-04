"""Train the model and grade it walk-forward on four World Cups (2014-2026).

For each World Cup, the model is trained ONLY on matches played before that
tournament's first game, then tested on its matches — exactly the situation a
forecaster faces in real time. Baseline: pure Elo (pick the higher rating).

Outputs (in outputs/):
  results_by_worldcup.csv   accuracy + log loss per tournament, Elo vs ML
  calibration.png           reliability curve of the ML home-win probability
  model.joblib              final model trained on the full archive
  team_state.json           every team's current Elo / form / goals state
"""
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from data import load_matches
from features import build_features, FEATURES
from elo import expected_score

np.random.seed(42)
SEED = 42
WC_YEARS = ("2014", "2018", "2022", "2026")
TRAIN_FROM = "1980-01-01"  # modern era only; pre-1980 football is a different game


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.04, max_depth=3,
        l2_regularization=5.0, min_samples_leaf=80, random_state=SEED)


def grade_worldcup(feats: pd.DataFrame, year: str) -> dict:
    is_wc = (feats["tournament"] == "FIFA World Cup") & \
            (feats["date"].dt.year.astype(str) == year)
    test = feats[is_wc]
    train = feats[(feats["date"] < test["date"].min()) &
                  (feats["date"] >= TRAIN_FROM)]

    model = make_model()
    model.fit(train[FEATURES], train["target"])
    proba = model.predict_proba(test[FEATURES])  # columns: away, draw, home
    pick = proba.argmax(axis=1)
    y = test["target"].to_numpy()

    decisive = y != 1
    ml_acc_dec = (pick[decisive] == y[decisive]).mean()
    ml_acc_all = (pick == y).mean()
    ml_ll = log_loss(y, proba, labels=[0, 1, 2])

    # Elo baseline: favorite = positive rating gap; grade on decisive games
    gap = test["elo_gap"].to_numpy()
    elo_pick = np.where(gap >= 0, 2, 0)
    elo_acc_dec = (elo_pick[decisive] == y[decisive]).mean()
    # Elo 3-way log loss via a fixed draw share (its historical WC rate ~30%)
    p_home_raw = expected_score(gap)
    p_draw = 0.29 * np.ones_like(p_home_raw)
    p_home = p_home_raw * (1 - p_draw)
    p_away = (1 - p_home_raw) * (1 - p_draw)
    elo_ll = log_loss(y, np.column_stack([p_away, p_draw, p_home]),
                      labels=[0, 1, 2])

    return {"World Cup": year, "matches": len(test),
            "Elo acc (decisive)": round(float(elo_acc_dec), 3),
            "ML acc (decisive)": round(float(ml_acc_dec), 3),
            "ML acc (incl. draws)": round(float(ml_acc_all), 3),
            "Elo log loss": round(float(elo_ll), 3),
            "ML log loss": round(float(ml_ll), 3)}, test, proba


def calibration_plot(all_tests, all_probas, path):
    p_home = np.concatenate([p[:, 2] for p in all_probas])
    y_home = np.concatenate([(t["target"] == 2).to_numpy().astype(float)
                             for t in all_tests])
    edges = np.linspace(0, 1, 8)
    idx = np.clip(np.digitize(p_home, edges) - 1, 0, 6)
    xs, ys, ns = [], [], []
    for k in range(7):
        sel = idx == k
        if sel.sum() >= 10:
            xs.append(p_home[sel].mean()); ys.append(y_home[sel].mean())
            ns.append(int(sel.sum()))

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "--", color="#888", label="perfect calibration")
    ax.plot(xs, ys, "o-", color="#4FC3F7", lw=2, label="ML model")
    for x, yv, n in zip(xs, ys, ns):
        ax.annotate(f"{n}", (x, yv), textcoords="offset points",
                    xytext=(8, -4), fontsize=9, color="#aaa")
    ax.set_xlabel("Predicted home-win probability")
    ax.set_ylabel("Actual home-win rate")
    ax.set_title(f"Calibration — four World Cups ({len(p_home)} matches, walk-forward)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")


def main():
    games = load_matches()
    print(f"Matches: {len(games):,} | through: {games['date'].max().date()}")
    feats, elo, state = build_features(games)

    rows, tests, probas = [], [], []
    for year in WC_YEARS:
        r, test, proba = grade_worldcup(feats, year)
        rows.append(r); tests.append(test); probas.append(proba)
        print(r)

    table = pd.DataFrame(rows)
    table.to_csv("outputs/results_by_worldcup.csv", index=False)
    calibration_plot(tests, probas, "outputs/calibration.png")

    # final model on everything, for live prediction
    train = feats[feats["date"] >= TRAIN_FROM]
    final = make_model().fit(train[FEATURES], train["target"])
    joblib.dump(final, "outputs/model.joblib")
    state["elo"] = {t: round(r, 1) for t, r in elo.R.items()}
    with open("outputs/team_state.json", "w") as f:
        json.dump(state, f)
    print("\nSaved model, state, calibration plot and results table to outputs/")
    top = pd.Series(state["elo"]).sort_values(ascending=False).head(8)
    print("\nCurrent Elo top 8:\n", top.to_string())


if __name__ == "__main__":
    main()
