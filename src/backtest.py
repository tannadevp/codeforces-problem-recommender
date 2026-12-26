"""Chronological replay. Historical ratings are proxied by recent solved difficulty."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from src import coach
from src import difficulty
from src.recommender import recommend


def metrics(ids, truth, problems, rating):
    hits = np.array([pid in truth for pid in ids])
    discounts = 1 / np.log2(np.arange(2,12))
    items = problems.loc[ids]
    distances = [1-len(a & b)/max(1,len(a | b)) for a,b in combinations(map(set,items.tags),2)]
    return dict(precision5=hits[:5].sum()/5, recall10=hits.sum()/len(truth),
                hit10=int(hits.any()), empty=int(not ids),
                ndcg10=hits @ discounts[:len(ids)] / discounts[:len(truth)].sum(),
                diversity=np.mean(distances) if distances else np.nan,
                rating_gap=(items.rating-rating).abs().mean())


def replay():
    catalog = difficulty.catalog().dropna(subset=["rating","start"]).set_index("problemId",drop=False).rename_axis(None)
    features = catalog.tags.str.join(";").str.get_dummies(";")
    events = pd.read_csv(Path(__file__).resolve().parents[1]/"data/submissions_metadata.csv",
                         usecols=["handle","contestId","problemIndex","verdict","creationTime"])
    events["problemId"] = events.contestId.astype("Int64").astype(str) + events.problemIndex
    events["accepted"] = events.verdict.eq("OK")
    events = events.rename(columns={"creationTime":"time"}).sort_values("time")
    events = events[events.problemId.isin(catalog.index)]
    accepted = events[events.accepted].drop_duplicates(["handle","problemId"])
    rows, coverage = [], {}
    for handle, group in events.groupby("handle"):
        split = group.time.iloc[int(.8*len(group))]
        past = group[group.time < split]
        solved = past[past.accepted].problemId.unique()
        if len(solved) < 5:
            continue
        rating = catalog.loc[solved[-30:]].rating.median()
        available = catalog[catalog.start < split].copy()
        eligible = available[available.rating.between(rating-200,rating+200)
                             & ~available.index.isin(solved)]
        truth = set(group.loc[group.accepted & (group.time >= split),"problemId"]) & set(eligible.index)
        if not truth:
            continue
        stats = coach.proficiency(past, available, rating)
        x = features.loc[available.index]
        popularity = accepted[accepted.time < split].problemId.value_counts()
        picks = {"random":list(eligible.sample(min(10,len(eligible)),random_state=42).index),
                 "popular":list(popularity.reindex(eligible.index,fill_value=0).nlargest(10).index)}
        # Reproduce the former global 100-neighbor cutoff with corrected IDs.
        legacy = x.assign(count=x.sum(axis=1), letter=available.problemIndex.str[0].map(ord))
        center = legacy[legacy.index.isin(solved)].mean()
        near = ((legacy-center)**2).sum(axis=1).nsmallest(100).index
        picks["legacy"] = list(near[near.isin(eligible.index)][:10])
        for method in ["fit","similarity","need","hybrid"]:
            picks[method] = list(recommend(solved,rating,available,x,stats,k=10,method=method).index)
        for method,ids in picks.items():
            coverage.setdefault(method,set()).update(ids)
            rows.append(dict(method=method, **metrics(ids,truth,catalog,rating)))
    report = pd.DataFrame(rows).groupby("method").mean()
    report["users"] = len(rows)//len(report)
    report["coverage"] = [len(coverage[m])/len(catalog) for m in report.index]
    return report.round(5)


if __name__ == "__main__":
    report = replay()
    print(report.to_string())
    report.to_csv(Path(__file__).resolve().parents[1] / "reports/recommendations.csv")
