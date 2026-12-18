# Methodology

## Models
- **Popularity baseline:** rank unseen items by global rating count (mean-rating tiebreak).
- **Content-based (genres):** cosine similarity over 19-dim movie genre vectors; user score = history-weighted similarity.
- **Item-item collaborative filtering:** cosine similarity over item-user rating vectors from the training matrix.
- **Matrix factorization:** TruncatedSVD (50 components) on the user-item rating matrix; score = user factor dot item factor.

## Split & metrics
- Leave-last-out per user by timestamp (one held-out item per user).
- Test restricted to users/items present in training (no leakage).
- Recall@K and NDCG@K for K in {5,10}, averaged over users.

## Notes
- Same candidate set and split for every model.
- Seen items masked before ranking.
