# [Codeforces Problem Recommender](https://codeforces-problem-recommender-kyek5ckuutpmehroqnnndc.streamlit.app/)

## Problem statement

Codeforces problems are tagged with topics (dp, graphs, greedy, etc.) but a meaningful chunk of the problem set has no official difficulty rating at all. Separately, a competitive programmer picking what to practice next is usually left browsing the problem set manually by rating and tag, with no tool that ties "what have I already solved" to "what should I try next."

This project addresses both with two models sharing one feature space:

1. **Difficulty prediction (XGBoost)** — estimate a rating for problems, including ones Codeforces hasn't officially rated.
2. **Practice recommendation (KNN)** — given a handle's solved problems, suggest similar unsolved problems at an appropriate difficulty, using both official and predicted ratings.

## Datasets

- **`problemset.csv`** — every problem on Codeforces (contest ID, index, name, tags, official rating where it exists), pulled from `codeforces.com/api/problemset.problems`. ~11,000 rated problems, ~300 unrated at time of collection.
- **Submission history** — used two ways:
  - Offline, during model exploration: bulk-scraped for a list of handles (`handles.py` parses a saved leaderboard page, `fetching_submissions.py` pulls each handle's submissions via `user.status`).
  - Live, in the deployed app: fetched on demand per handle via the Codeforces API, so the recommender works for any handle without needing a pre-scraped dataset.

## Feature engineering

- Tags are multi-label encoded with `MultiLabelBinarizer` (38 distinct tags → 38 binary columns).
- `num_tags` — count of tags on a problem.
- `problemIndexEncoded` — the problem's letter (A, B, C...) mapped to an integer, since later letters in a contest are consistently harder.
- 40 features total, shared identically between the difficulty model and the recommender.

## Difficulty prediction: model selection

Four regressors were compared using an 80/20 train/test split plus 5-fold cross-validation, so the choice is based on measured generalization, not a guess:

| Model | Train R² | Test R² | CV R² |
|---|---|---|---|
| Random Forest | 0.84 | 0.58 | 0.60 |
| **XGBoost** | 0.76 | **0.64** | **0.65** |
| LightGBM | 0.74 | 0.63 | 0.64 |
| HistGradientBoosting | *(re-verify — see note below)* | | |

**XGBoost was chosen.** Random Forest scores higher on train R² but lower on both test and CV R². This is a sign it's overfitting more. XGBoost's smaller gap between train and test performance means it generalizes better, despite a lower training score. That gap, not the raw leaderboard position, is the actual justification.

Final XGBoost test performance:
- RMSE ≈ 432
- MAE ≈ 334
- R² ≈ 0.64

An R² of 0.64 means tag and index features explain most, but not all, of what makes a problem difficult. Some of it — a tricky constructive insight, a subtle edge case — isn't visible from tags alone. That ceiling is a property of the feature set, not something to paper over.

## Practice recommendation:KNN

The recommender:
1. Represents a user as the **average feature vector of the problems they've already solved** (same 40-dim space as the difficulty model).
2. Uses `NearestNeighbors` to find the closest unsolved problems to that profile.
3. Filters candidates to a rating window around the user's current Codeforces rating (fetched live via the API).

**Relation between the two models:** XGBoost's predicted ratings are computed for the ~300 officially-unrated problems and merged into the same candidate pool the recommender draws from — official rating where it exists, predicted rating where it doesn't. Recommended problems are labeled with a `ratingSource` (`official` or `predicted`) so this is visible rather than hidden.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Required alongside `app.py`: `problemset.csv`, `rating_predictions_model.pkl`, `tag_encoder.pkl`, `feature_columns.pkl`.

