import pandas as pd
import numpy as np
import joblib
import requests
from sklearn.neighbors import NearestNeighbors


#loading the dataset and preprocessing
def load_problems():
    data = pd.read_csv('problemset.csv')
    data['rating'] = data['rating'].apply(lambda x: int(x) if not pd.isna(x) else np.nan)
    data['problemIndex'] = data['problemIndex'].str[0].str.upper()
    data['problemIndexEncoded'] = data['problemIndex'].apply(lambda x: ord(x) - ord('A') if pd.notna(x) else -1)

    train = data[data['rating'].notna()].copy()
    train["tags"] = train["tags"].fillna("").str.split(";")
    train['ratingSource'] = 'official'
    train['num_tags'] = train['tags'].apply(len)
    train["problemId"] = train["contestId"].astype(int).astype(str) + train["problemIndex"].astype(str)

    test = data[data['rating'].isna()].copy()
    test['tags'] = test['tags'].fillna("").str.split(';')
    test['ratingSource'] = 'predicted'
    test['num_tags'] = test['tags'].apply(len)
    test['problemId'] = test['contestId'].astype(int).astype(str) + test['problemIndex'].astype(str)
    
    return train, test

#loading the models
def load_artifacts():
    xgb = joblib.load('rating_predictions_model.pkl')
    mlb = joblib.load('tag_encoder.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    return xgb, mlb, feature_columns


#defining X, y ans train/test set
def build_features(train, mlb, feature_columns):
    tag_features = mlb.transform(train['tags'])
    tag_df = pd.DataFrame(tag_features, columns=mlb.classes_, index=train.index)

    X = tag_df.copy()
    X['num_tags'] = train['num_tags']
    X['problemIndexEncoded'] = train['problemIndexEncoded']
    X = X[feature_columns]

    return X

#predicting the ratings of the problems whose ratings are not known
def add_predicted_ratings(train, test, xgb, mlb, feature_columns):
    X_train = build_features(train, mlb, feature_columns)
    X_test = build_features(test, mlb, feature_columns)

    test = test.copy()
    test['rating'] = xgb.predict(X_test)

    all_problems = pd.concat([train, test], ignore_index=False)
    X_all = pd.concat([X_train, X_test])

    return all_problems, X_all

#knn model to find the problems
def fit_knn(X, n_neighbors=100):
    knn_model = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
    knn_model.fit(X.values)
    return knn_model

#fetching the current rating of the user using Codeforces API
def get_current_rating(handle):
    url = f"https://codeforces.com/api/user.info?handles={handle}"
    try:
        response = requests.get(url, timeout=5)
        result = response.json()
    except requests.RequestException:
        return None, "couldn't connect to codeforces"

    if result["status"] != "OK":
        return None, "Could not find that handle on Codeforces."

    user = result["result"][0]
    if "rating" in user:
        return user["rating"], None
    else:
        return 800, "This handle has no contest rating yet, using 800 as a default."

#fetching the solved problems so that it doesn't get recommended using Codeforces API
def get_solved_problems(handle):
    url = f"https://codeforces.com/api/user.status?handle={handle}"
    response = requests.get(url)
    result = response.json()

    if result["status"] != "OK":
        return [], "Could not fetch submissions for this handle."

    solved = set()
    for submission in result["result"]:
        if submission.get("verdict") == "OK":
            problem = submission["problem"]
            contest_id = problem.get("contestId")
            index = problem.get("index")
            if contest_id is not None and index is not None:
                short_index = index[0].upper()
                solved.add(str(contest_id) + short_index)

    return list(solved), None

#recommendation function
def recommend(handle, solved_problems, problems_df, X, model, k=5, window=200):
    solved = problems_df["problemId"].isin(solved_problems)

    if solved.sum() == 0:
        return None

    solved_rows = X.loc[solved]
    profile = solved_rows.mean(axis=0).values.reshape(1, -1)

    distances, indices = model.kneighbors(profile, n_neighbors=100)
    candidates = problems_df.iloc[indices[0]].copy()
    candidates["distance"] = distances[0]
    candidates = candidates[~candidates["problemId"].isin(solved_problems)]

    user_rating, warning = get_current_rating(handle)
    if user_rating is None:
        return None

    lower = user_rating - window
    upper = user_rating + window
    candidates = candidates[(candidates["rating"] >= lower) & (candidates["rating"] <= upper)]

    if len(candidates) == 0:
        return None

    candidates = candidates.sort_values("distance")
    candidates = candidates.head(k)
    candidates["url"] = "https://codeforces.com/problemset/problem/" + candidates["contestId"].astype(str) + "/" + candidates["problemIndex"]

    return candidates[["problemId", "ratingSource", "rating", "tags", "distance", "url"]]


def predict_difficulty(tags, problem_index, xgb, mlb, feature_columns):
    tag_row = mlb.transform([tags])
    tag_df = pd.DataFrame(tag_row, columns=mlb.classes_)

    row = tag_df.copy()
    row["num_tags"] = len(tags)
    row["problemIndexEncoded"] = ord(problem_index.upper()) - ord("A")
    row = row[feature_columns]

    prediction = xgb.predict(row)[0]
    return prediction