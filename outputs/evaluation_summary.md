# Recommendation engine evaluation

- Dataset: MovieLens 100K (943 users, 1679 items, 99057 train / 940 test interactions)
- Split: leave-last-out per user (timestamp)

## Ranking metrics
- content_based_genres @5: Recall=0.0117, NDCG=0.0069
- content_based_genres @10: Recall=0.0213, NDCG=0.0099
- item_item_cf @5: Recall=0.0383, NDCG=0.0225
- item_item_cf @10: Recall=0.0606, NDCG=0.0295
- matrix_factorization_svd @5: Recall=0.0479, NDCG=0.0273
- matrix_factorization_svd @10: Recall=0.0830, NDCG=0.0385
- popularity @5: Recall=0.0340, NDCG=0.0204
- popularity @10: Recall=0.0500, NDCG=0.0254

## Cold-start snapshot (train)
- users_with_lt_5_ratings_train: 0
- users_with_lt_10_ratings_train: 0
- items_with_lt_5_ratings_train: 331
- items_with_lt_10_ratings_train: 535
- total_users: 943
- total_items: 1679
