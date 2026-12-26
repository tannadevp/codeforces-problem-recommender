"""Explicitly refresh the contest and problem snapshots used for training."""
import time
import pandas as pd
from src.api import fetch
from src.difficulty import ROOT


def refresh():
    contests = pd.DataFrame(fetch("contest.list", gym="false")).rename(
        columns={"id":"contestId", "type":"contestType", "startTimeSeconds":"start"})
    time.sleep(2.1)
    problems = pd.DataFrame(fetch("problemset.problems")["problems"]).rename(
        columns={"index":"problemIndex", "name":"problemName"})
    problems = problems[["contestId","problemIndex","problemName","type","rating","tags"]].copy()
    if problems.empty or problems.duplicated(["contestId","problemIndex"]).any():
        raise ValueError("Unexpected problem catalog")
    problems["tags"] = problems.tags.map(";".join)
    contests = contests.loc[contests.contestId.isin(problems.contestId),
                            ["contestId","name","contestType","start"]]
    if contests.empty or contests.contestId.duplicated().any():
        raise ValueError("Unexpected contest catalog")
    for name, frame in (("contests",contests), ("problemset",problems)):
        target = ROOT / "data" / (name + ".csv")
        temporary = target.with_suffix(".csv.tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(target)


if __name__ == "__main__":
    refresh()
