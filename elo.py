"""Elo rating engine — the chess formula applied to football.

Same construction as the classic World Football Elo Ratings:
expected = 1 / (1 + 10^(-gap/400)),  new = old + K * g * (actual - expected)
with K by tournament importance and g a sub-linear goal-margin multiplier.
"""
from collections import defaultdict

HOME_ADVANTAGE = 65  # rating points added to the home side on non-neutral grounds


def k_weight(tournament: str) -> float:
    """How much a single result is allowed to move a rating."""
    t = tournament.lower()
    if "friendly" in t:
        return 20
    if "qualification" in t:
        return 40
    if "world cup" in t or "euro" in t:
        return 55
    if any(w in t for w in ("copa", "african", "asian cup", "gold cup",
                            "nations league")):
        return 50
    return 30


def expected_score(gap: float) -> float:
    return 1.0 / (1.0 + 10 ** (-gap / 400.0))


def margin_multiplier(margin: int) -> float:
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11 + margin) / 8.0


class Elo:
    def __init__(self, start: float = 1500.0):
        self.R = defaultdict(lambda: start)

    def gap(self, home: str, away: str, neutral: bool) -> float:
        return self.R[home] - self.R[away] + (0 if neutral else HOME_ADVANTAGE)

    def update(self, home: str, away: str, home_goals: int, away_goals: int,
               tournament: str, neutral: bool) -> None:
        gap = self.gap(home, away, neutral)
        exp = expected_score(gap)
        actual = 1.0 if home_goals > away_goals else (0.5 if home_goals == away_goals else 0.0)
        move = k_weight(tournament) * margin_multiplier(abs(home_goals - away_goals)) * (actual - exp)
        self.R[home] += move
        self.R[away] -= move
