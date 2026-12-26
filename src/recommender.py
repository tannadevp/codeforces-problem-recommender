import numpy as np


def recommend(solved_ids, rating, problems, features, stats, k=5, window=200,
              mode="Improve weaknesses", attempted=(), method="hybrid"):
    """Rank eligible problems by topic cosine and independent bounded signals."""
    solved = problems.problemId.isin(solved_ids)
    eligible = ~solved & problems.rating.between(rating-window, rating+window)
    target = rating
    if mode == "Rating push":
        eligible &= problems.rating.gt(rating)
        target += window / 2
    elif mode == "Revision":
        eligible &= problems.problemId.isin(attempted)
    pool = problems.loc[eligible].copy()
    if pool.empty:
        return pool
    profile = features.loc[solved].mean().fillna(0).to_numpy()
    vectors = features.loc[eligible].to_numpy(dtype=float)
    norm = np.linalg.norm(vectors, axis=1) * np.linalg.norm(profile)
    pool["similarity"] = (vectors @ profile) / np.maximum(norm, 1e-10)
    weights = stats.weakness.reindex(features.columns, fill_value=0).to_numpy()
    pool["need"] = (vectors * weights).max(axis=1) if len(weights) else 0.
    pool["fit"] = (1 - (pool.rating-target).abs()/max(window,1)).clip(0,1)
    pool["novelty"] = 1 - pool.similarity
    if method == "hybrid":
        relevance = {"Improve weaknesses": .65*pool.need + .35*pool.similarity,
                     "Rating push": pool.similarity, "Revision": pool.need,
                     "Explore topics": pool.novelty * (vectors.sum(axis=1)>0)}[mode]
        pool["score"] = .65*relevance + .35*pool.fit
    else:
        pool["score"] = pool[method]
    if method == "hybrid":
        # Penalize repeated topic sets, keeping the full pool available for short lists.
        values = pool.score.to_numpy(copy=True)
        chosen = []
        totals = vectors.sum(axis=1)
        overlap = np.zeros(len(pool))
        for _ in range(min(k, len(pool))):
            i = int(np.argmax(values - .08 * overlap))
            chosen.append(i)
            values[i] = -np.inf
            shared = vectors @ vectors[i]
            overlap = np.maximum(overlap, shared / np.maximum(totals + totals[i] - shared, 1))
        result = pool.iloc[chosen].copy()
    else:
        result = pool.sort_values(["score","problemId"], ascending=[False,True]).head(k).copy()
    result["url"] = ("https://codeforces.com/problemset/problem/"
                     + result.contestId.astype(str) + "/" + result.problemIndex)
    return result
