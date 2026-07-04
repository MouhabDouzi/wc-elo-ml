"""Load the full international football results archive (martj42), live from GitHub."""
import io
import requests
import pandas as pd

URL = ("https://raw.githubusercontent.com/martj42/international_results/"
       "master/results.csv")


def load_matches() -> pd.DataFrame:
    """Every men's international with a final score, oldest first."""
    raw = requests.get(URL, timeout=120).text
    df = pd.read_csv(io.StringIO(raw))
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(str).str.upper() == "TRUE"
    return df


if __name__ == "__main__":
    games = load_matches()
    print(f"Matches: {len(games):,} | through: {games['date'].max().date()}")
