"""Refresh the model with the newest results.

The dataset on GitHub is updated as World Cup 2026 matches finish. Running
this script re-downloads the archive, rebuilds every feature, retrains the
model, and rewrites the team state — so predict.py always reflects the latest
knockout results. Run it after each matchday.
"""
from train import main

if __name__ == "__main__":
    main()
