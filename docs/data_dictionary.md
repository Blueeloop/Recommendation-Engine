# Data Dictionary

## Source (MovieLens 100K)
- `u.data`: user_id, item_id, rating (1-5), timestamp
- `u.item`: item_id, title, release_date, video_release_date, imdb_url, 19 genre flags

## Outputs
- `outputs/metrics_summary.csv/json` — Recall@K/NDCG@K per model
- `outputs/sample_recommendations.json` — sample top-10 lists for a demo user
- `outputs/evaluation_summary.md` — human-readable summary
