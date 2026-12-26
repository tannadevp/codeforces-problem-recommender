import pandas as pd
import numpy as np
import joblib
import requests



#loading the dataset and preprocessing
def load_problems():
    data = pd.read_csv('problemset.csv')
    data['rating'] = data['rating'].apply(lambda x: int(x) if not pd.isna(x) else np.nan)
    data['problemIndex'] = data['problemIndex'].str.upper()
    data['problemIndexEncoded'] = data['problemIndex'].apply(lambda x: ord(x[0]) - ord('A') if pd.notna(x) else -1)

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
                full_index = index.upper()
                solved.add(str(contest_id) + full_index)

    return list(solved), None

def recommend(solved_ids, rating, problems, features, k=5, window=200):
    solved = problems.problemId.isin(solved_ids)
    eligible = ~solved & problems.rating.between(rating-window, rating+window)
    pool = problems.loc[eligible].copy()
    profile = features.loc[solved].mean().fillna(0)
    pool["distance"] = np.linalg.norm(features.loc[eligible] - profile, axis=1)
    result = pool.nsmallest(k, "distance").copy()
    result["url"] = ("https://codeforces.com/problemset/problem/"
                     + result.contestId.astype(str) + "/" + result.problemIndex)
    return result
