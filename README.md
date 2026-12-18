# Recommendation Engine (MovieLens 100K)

Compare collaborative filtering and content-based recommendation models on ranking quality using a consistent evaluation protocol.

## Business Question

How do collaborative filtering and content-based models compare on ranking quality?

## Data

- **MovieLens 100K** (GroupLens): 100,000 ratings, 943 users, 1,682 movies.
- Source: https://grouplens.org/datasets/movielens/100k/ (downloaded by `src/download_data.py`).

## Evaluation protocol (consistent across models)

- **Split:** leave-last-out per user (latest timestamp held out as test; 1 per user).
- **Candidates:** all items not seen by the user in training.
- **Metrics:** Recall@K and NDCG@K (K=5,10).
- Train/test: 99,057 / 940 interactions (940 users evaluated).

## Results

| Model | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity baseline | 0.0340 | 0.0204 | 0.0500 | 0.0254 |
| Content-based (genres) | 0.0117 | 0.0069 | 0.0213 | 0.0099 |
| Item-item CF (cosine) | 0.0383 | 0.0225 | 0.0606 | 0.0295 |
| Matrix factorization (TruncatedSVD, 50) | 0.0479 | 0.0273 | 0.0830 | 0.0385 |

**Takeaway:** Matrix factorization ranks the held-out item highest overall; item-item CF also beats the popularity baseline. Genre-only content-based underperforms on this ranking task because genre vectors are coarse.

## Visual

![Ranking metrics](figures/ranking_metrics.png)

## Cold-start snapshot (train)

- Users with <5 / <10 ratings: 0 / 0 (MovieLens 100K is dense by construction; min 20 ratings/user)
- Items with <5 / <10 ratings: 331 / 535 out of 1,679
- **Implication:** user cold-start is limited here, but item cold-start is real (long tail). Content/metadata models help for new items; CF/MF need interactions.

## Project Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/raw/ml-100k/        # downloaded MovieLens files (not committed raw zip)
├── src/
│   ├── download_data.py
│   └── recommend.py
├── outputs/
│   ├── metrics_summary.csv
│   ├── metrics_summary.json
│   ├── evaluation_summary.md
│   └── sample_recommendations.json
├── figures/
│   └── ranking_metrics.png
├── docs/
│   ├── data_dictionary.md
│   └── methodology.md
└── reports/
    └── cold_start.md
```

## How to Run

```bash
py -3 -m pip install -r requirements.txt
py -3 src/download_data.py
py -3 src/recommend.py
```

## Limitations & Next Steps

- Leave-last-out evaluates next-item retrieval, not rating prediction or long-term satisfaction.
- TruncatedSVD is a simple MF baseline (not implicit-feedback-optimized ALS/BPR).
- Content model uses genres only; richer metadata (tags, cast, text) would improve it.
- Next steps: hyperparameter tuning, implicit-feedback models (ALS/BPR), hybrid ranking, and beyond-accuracy metrics (diversity/novelty).
