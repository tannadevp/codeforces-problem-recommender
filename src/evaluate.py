"""Report out-of-contest and forward validation with train-only baselines."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from src import difficulty as d


def summarize(group):
    err = group.pred - group.rating
    return dict(n=len(err), mae=err.abs().mean(), rmse=np.sqrt((err**2).mean()),
                r2=r2_score(group.rating, group.pred) if len(err)>1 else np.nan,
                **{f"within_{n}": (err.abs() <= n).mean() for n in (100,200,300)})


def evaluate(train, test, split):
    median = train.rating.median()
    lookup = train.groupby(["division","letter"]).rating.median()
    baseline = test.join(lookup.rename("base"), on=["division","letter"]).base.fillna(median)
    predicted = d.train(train).predict(d.records(test))
    return pd.concat([test.assign(pred=pred, model=name, split=split)
                      for name,pred in [("median",median),("division_letter",baseline),
                                        ("xgboost",predicted)]])


if __name__ == "__main__":
    data = d.catalog().dropna(subset=["rating","start"]).copy()
    data["letter"] = data.problemIndex.str[0]
    data["bucket"] = data.rating // 400 * 400
    folds = GroupKFold(5).split(data, groups=data.contestId)
    results = [evaluate(data.iloc[i], data.iloc[j], "grouped") for i,j in folds]
    cutoff = data.start.quantile(.8)
    results.append(evaluate(data[data.start < cutoff], data[data.start >= cutoff], "future"))
    all_rows = pd.concat(results)
    out = []
    for (split,model), rows in all_rows.groupby(["split","model"]):
        out.append(dict(split=split,model=model,by="all",value="all",**summarize(rows)))
        if model == "xgboost":
            for col in ["bucket","division","problemIndex","tags"]:
                for key,g in rows.explode(col).groupby(col):
                    out.append(dict(split=split,model=model,by=col,value=key,**summarize(g)))
    report = pd.DataFrame(out).round(4)
    report.to_csv(Path(__file__).resolve().parents[1] / "reports/regression.csv", index=False)
    print(report[report.by=="all"].to_string(index=False))
