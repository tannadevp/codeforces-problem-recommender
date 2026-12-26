"""Summarize practice outcomes in similar solved-difficulty bands."""
from pathlib import Path
import pandas as pd
from src import difficulty
from src.coach import proficiency


def summarize():
    data = pd.read_csv(Path(__file__).resolve().parents[1]/"data/submissions_metadata.csv",
                       usecols=["handle","contestId","problemIndex","creationTime","verdict"])
    data["problemId"] = data.contestId.astype("Int64").astype(str) + data.problemIndex
    data["accepted"] = data.verdict.eq("OK")
    data = data.rename(columns={"creationTime":"time"}).sort_values("time")
    problems = difficulty.catalog().dropna(subset=["rating"])
    rows = []
    for _,events in data.groupby("handle"):
        solved = events[events.accepted].problemId.unique()
        ratings = problems[problems.problemId.isin(solved[-30:])].rating
        if len(ratings) < 5:
            continue
        band = round(ratings.median()/200)*200
        stats = proficiency(events,problems,band)
        rows.append(stats[stats.attempted >= 5].assign(band=band))
    return pd.concat(rows).reset_index().groupby(["band","tags"]).agg(
        peers=("success","size"), peer_success=("success","mean")).query("peers >= 5")


if __name__ == "__main__":
    summarize().round(4).to_csv(Path(__file__).resolve().parents[1] / "artifacts/peers.csv")
