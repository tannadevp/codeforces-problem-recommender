"""Train and serve contest-aware difficulty estimates."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/difficulty.joblib"


def catalog():
    data = pd.read_csv(ROOT / "data/problemset.csv").merge(
        pd.read_csv(ROOT / "data/contests.csv"), how="left", on="contestId",
        validate="many_to_one")
    data["problemIndex"] = data.problemIndex.str.upper()
    data["problemId"] = data.contestId.astype(str) + data.problemIndex
    if not data.problemId.is_unique:
        raise ValueError("Duplicate problem identifiers")
    data["tags"] = data.tags.fillna("").map(lambda s: s.split(";") if s else [])
    data["ratingSource"] = data.rating.isna().map({True: "predicted", False: "official"})
    data["division"] = data.name.str.findall(r"(?i)div\.?\s*(\d)").str.join("+").fillna("")
    data["year"] = pd.to_datetime(data.start, unit="s").dt.year.fillna(0)
    data["size"] = data.groupby("contestId").problemId.transform("size")
    return data


def records(data):
    rows = []
    for p in data.itertuples():
        letter = ord(p.problemIndex[0]) - ord("A")
        suffix = p.problemIndex[1:]
        rows.append(dict({"tag_" + tag: 1 for tag in p.tags},
                         letter=letter, version=int(suffix) if suffix.isdigit() else 0,
                         position=letter / p.size, size=p.size, year=p.year,
                         division=p.division or "unknown", tags=len(p.tags),
                         kind=str(p.contestType)))
    return rows


def train(data):
    model = make_pipeline(DictVectorizer(sparse=False),
                          XGBRegressor(n_estimators=300, learning_rate=.1,
                                       n_jobs=4, random_state=42))
    return model.fit(records(data), data.rating)


def load():
    data = catalog()
    missing = data.rating.isna()
    if missing.any():
        data.loc[missing, "rating"] = joblib.load(MODEL).predict(records(data[missing]))
    return data


if __name__ == "__main__":
    data = catalog()
    joblib.dump(train(data.dropna(subset=["rating"])), MODEL, compress=3)
