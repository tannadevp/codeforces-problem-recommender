"""Estimate topic proficiency from unique attempts and comparable difficulty."""
import pandas as pd


def history(submissions):
    rows = []
    for sub in submissions:
        problem = sub["problem"]
        if problem.get("contestId") and problem.get("index"):
            rows.append((str(problem["contestId"]) + problem["index"].upper(),
                         sub.get("verdict") == "OK", sub["creationTimeSeconds"]))
    return pd.DataFrame(rows, columns=["problemId", "accepted", "time"])


def proficiency(events, problems, rating):
    attempts = events.sort_values("time").groupby("problemId").agg(
        solved=("accepted", "max"), first=("accepted", "first"),
        tries=("accepted", "size"), last=("time", "max"))
    # Compare problems within the same difficulty band, shrinking sparse estimates.
    joined = problems[problems.rating.between(rating-300, rating+300)].join(
        attempts, on="problemId", how="inner").explode("tags")
    stats = joined.groupby("tags").agg(attempted=("solved", "size"),
        solved=("solved", "sum"), first_pass=("first", "mean"),
        submissions=("tries", "sum"), last=("last", "max"))
    stats["success"] = stats.solved / stats.attempted
    stats["weakness"] = ((stats.attempted - stats.solved)
                         + .25 * (stats.solved - stats.first_pass * stats.attempted)
                         ) / (stats.attempted + 5)
    return stats.sort_values("weakness", ascending=False)

