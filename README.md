# CodeClimb

[Open CodeClimb on Streamlit](https://codeforces-problem-recommender-kyek5ckuutpmehroqnnndc.streamlit.app/)

Enter a Codeforces handle to get up to five unsolved problems, a reason for each pick, and a topic breakdown. Recommendations default to official ratings. Turn that filter off to include problems with estimated difficulty.

| Practice goal | How it selects problems |
| --- | --- |
| Improve weaknesses | Prioritize topics with failed attempts near your level |
| Rating push | Look up to 200 points above your rating, aiming for +100 |
| Revision | Revisit attempted problems without an accepted submission |
| Explore topics | Favor tags less similar to your solved history |

<details>
<summary>Preview with synthetic submission history</summary>

**CodeClimb practice plan** | Improve weaknesses | Target rating 1400

| Problem | Rating | Why practice it? |
| --- | ---: | --- |
| [534B - Covered Path](https://codeforces.com/problemset/problem/534/B) | 1400 | You solved 3 of 7 dynamic programming problems near your level. |
| [1929C - Sasha and the Casino](https://codeforces.com/problemset/problem/1929/C) | 1400 | You solved 12 of 18 greedy problems near your level. |
</details>

## Run locally

Use Python 3.14 from the repository root. On Windows PowerShell run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Linux or macOS use `source .venv/bin/activate` for activation. The saved model and snapshots support offline tests. Live searches need access to the [Codeforces API](https://codeforces.com/apiHelp). User history is cached in memory for five minutes. Unrated handles start at 800.

## How it works

```mermaid
flowchart LR
    A[Contest and problem snapshots] --> B[XGBoost difficulty estimates]
    A --> C[Eligible unsolved problems]
    B -->|Optional| C
    D[Live submission history] --> E[Topic proficiency and solved profile]
    D --> C
    E --> F[Rank and diversify]
    C --> F
    F --> G[Practice plan]
```

Each problem keeps its full contest ID and index, including suffixes like D1 and D2. The coach filters the whole catalog to unsolved problems within 200 points before scoring. Cosine similarity uses binary tags. Difficulty fit is calculated separately. The default ranking gives 65% to topic relevance and 35% to difficulty fit, with a small penalty for overlapping tag sets.

Topic statistics count distinct attempts within 300 rating points. Failures on easier problems carry more weight. Solving after retries adds a smaller penalty. Five extra observations in the denominator reduce the effect of small samples. These weights are heuristics. Peer charts compare against groups by recent median solved difficulty, with at least five users per displayed topic. The comparison is descriptive and does not affect ranking.

## Evaluation

The snapshot contains 11,311 problems, including 305 without official ratings. The training pipeline uses tags, contest division and type, year, contest size, position, letter and problem version. It fits the encoder inside each training fold.

| Evaluation | Model | MAE | RÂ² | Within 200 |
| --- | --- | ---: | ---: | ---: |
| Five folds grouped by contest | XGBoost | 198.3 | 0.854 | 62.7% |
| Five folds grouped by contest | Division and letter median | 237.5 | 0.776 | 63.5% |
| Latest 2,203 rated problems by contest start | XGBoost | 203.7 | 0.855 | 64.4% |
| Same time split | Division and letter median | 231.4 | 0.819 | 65.1% |

XGBoost improves mean error, while the simple baseline puts slightly more predictions within 200 points. Unrated problems may differ from the rated holdout. See [errors by bucket, division, tag and index](reports/regression.csv).

### Historical recommendation replay

The submission snapshot covers 199 handles. Each chronological split uses the first 80% of submissions for the profile. We require five prior distinct solves and at least one eligible future solve. This leaves 180 users. Historical rating is approximated by median difficulty of the last 30 distinct solves. Candidates use the contest start cutoff and the current snapshot of official ratings and tags. Popularity counts distinct solvers before each cutoff.

| Method | Hit rate at 10 | Recall at 10 | NDCG at 10 |
| --- | ---: | ---: | ---: |
| Popularity | 32.8% | 5.72% | 0.0798 |
| Hybrid coach | 15.6% | 1.35% | 0.0224 |
| Cosine similarity | 10.6% | 0.74% | 0.0140 |
| Random eligible | 8.3% | 0.49% | 0.0105 |
| Former 100-neighbor cutoff with corrected IDs | 5.0% | 0.66% | 0.0090 |

Popularity predicts future choices best here. Historical solves reflect exposure and personal preferences. This test cannot establish learning gains, real-world empty-result rates or performance for new users. [Full results](reports/recommendations.csv) include rating distance, diversity, precision and coverage. Future work should measure practice completion and subsequent topic performance.

## Reproduce

Run these commands from the project root. Training overwrites the saved model. Evaluation and peer aggregation overwrite their reports. The replay and peer report require your own `data/submissions_metadata.csv` containing `handle`, `contestId`, `problemIndex`, `verdict` and `creationTime` (Unix seconds). Raw user histories are excluded from this repository. The published evaluation tables and aggregate peer statistics are included.

```sh
python -m unittest discover -s tests -v
python -m src.difficulty
python -m src.evaluate
# Optional, requires the private submission CSV
python -m src.backtest
python -m src.peers
```

The optional `python -m src.refresh` command replaces the problem and contest snapshots via the API. Rerun training and evaluation afterward. Only load model files from trusted sources.

## Repository layout

- app.py runs the Streamlit dashboard. src/ contains ranking, coaching, API access, training and evaluation.
- data/ holds the problem and contest catalogs. artifacts/ holds the runtime model and peer aggregates.
- reports/ contains evaluation tables. tests/ contains offline regression and dashboard tests.
