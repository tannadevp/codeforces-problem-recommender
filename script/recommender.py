import numpy as np
import requests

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

def get_submissions(handle):
    return requests.get("https://codeforces.com/api/user.status",
                        params={"handle": handle}, timeout=15).json()["result"]


def recommend(solved_ids, rating, problems, features, stats, k=5, window=200):
    solved = problems.problemId.isin(solved_ids)
    eligible = ~solved & problems.rating.between(rating-window, rating+window)
    pool = problems.loc[eligible].copy()
    profile = features.loc[solved].mean().fillna(0)
    pool["distance"] = np.linalg.norm(features.loc[eligible] - profile, axis=1)
    weaknesses = stats.weakness.to_dict()
    pool["need"] = pool.tags.apply(lambda tags: max((weaknesses.get(t, 0) for t in tags), default=0))
    pool["score"] = .5 * pool.need + .5 / (1 + pool.distance)
    result = pool.nlargest(k, "score").copy()
    result["url"] = ("https://codeforces.com/problemset/problem/"
                     + result.contestId.astype(str) + "/" + result.problemIndex)
    return result
