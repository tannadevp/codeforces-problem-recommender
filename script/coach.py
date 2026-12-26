"""Estimate topic proficiency from unique attempts and comparable difficulty."""
import pandas as pd


def history(submissions):
    rows = []
    for sub in submissions:
        if not isinstance(sub, dict) or sub.get("verdict") in (None,"TESTING","SKIPPED"):
            continue
        problem = sub.get("problem") or {}
        if problem.get("contestId") and problem.get("index"):
            rows.append((str(problem["contestId"]) + problem["index"].upper(),
                         sub.get("verdict") == "OK", sub["creationTimeSeconds"]))
    return pd.DataFrame(rows, columns=["problemId", "accepted", "time"])


def proficiency(events, problems, rating):
    events = events.astype({"accepted": bool})
    events = events.sort_values("time").copy()
    # Stop counting retries after the first acceptance.
    events["prior"] = events.groupby("problemId").accepted.cumsum() - events.accepted.astype(int)
    attempts = events[events.prior == 0].groupby("problemId").agg(
        solved=("accepted", "max"), first=("accepted", "first"),
        tries=("accepted", "size"), last=("time", "max"))
    joined = problems[problems.rating.between(rating-300, rating+300)].join(
        attempts, on="problemId", how="inner").explode("tags")
    joined["solved_rating"] = joined.rating.where(joined.solved)
    joined["failed_rating"] = joined.rating.where(~joined.solved)
    joined["tries_to_ac"] = joined.tries.where(joined.solved)
    # A failure at an easier level provides stronger evidence than a stretch attempt.
    joined["difficulty_weight"] = (rating + 300 - joined.rating) / 600
    joined["evidence"] = ((~joined.solved).astype(float)
                          * (.5 + .5*joined.difficulty_weight)
                          + .25*(~joined.first & joined.solved).astype(float))
    stats = joined.groupby("tags").agg(
        attempted=("solved","size"), solved=("solved","sum"),
        first_pass=("first","mean"), submissions=("tries","sum"),
        last=("last","max"), avg_tries=("tries_to_ac","mean"),
        solved_rating=("solved_rating","mean"), failed_rating=("failed_rating","mean"),
        evidence=("evidence","sum"))
    stats["success"] = stats.solved / stats.attempted
    stats["confidence"] = stats.attempted / (stats.attempted + 5)
    stats["weakness"] = stats.pop("evidence") / (stats.attempted + 5)
    return stats.sort_values("weakness", ascending=False)
