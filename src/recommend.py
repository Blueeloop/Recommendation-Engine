from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ml-100k"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
SEED = 20261204
K_LIST = [5, 10]


def load_data():
    cols = ["user_id", "item_id", "rating", "timestamp"]
    ratings = pd.read_csv(RAW / "u.data", sep="\t", names=cols)
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
        "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    item_cols = ["item_id", "title", "release_date", "video_release_date", "imdb_url"] + genre_cols
    items = pd.read_csv(RAW / "u.item", sep="|", names=item_cols, encoding="latin-1")
    return ratings, items, genre_cols


def leave_last_out(ratings: pd.DataFrame):
    ratings = ratings.sort_values(["user_id", "timestamp", "item_id"])
    last_idx = ratings.groupby("user_id").tail(1).index
    test = ratings.loc[last_idx].copy()
    train = ratings.drop(index=last_idx).copy()
    valid_users = set(train["user_id"])
    valid_items = set(train["item_id"])
    test = test[test["user_id"].isin(valid_users) & test["item_id"].isin(valid_items)].copy()
    return train, test


def make_mappings(train):
    users = np.sort(train["user_id"].unique())
    items = np.sort(train["item_id"].unique())
    u2i = {u: i for i, u in enumerate(users)}
    it2i = {it: i for i, it in enumerate(items)}
    i2it = {i: it for it, i in it2i.items()}
    return users, items, u2i, it2i, i2it


def build_matrix(train, u2i, it2i, n_users, n_items):
    rows = train["user_id"].map(u2i).values
    cols = train["item_id"].map(it2i).values
    data = train["rating"].astype(float).values
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))


def popularity_model(train, n_items, it2i):
    pop = train.groupby("item_id").agg(count=("rating", "size"), mean=("rating", "mean")).reset_index()
    pop["score"] = pop["count"] + 0.001 * pop["mean"]
    scores = np.zeros(n_items)
    for _, r in pop.iterrows():
        scores[it2i[r["item_id"]]] = r["score"]
    return scores


def item_item_model(train_matrix: sparse.csr_matrix):
    item_user = train_matrix.T.tocsr()
    sim = cosine_similarity(item_user, dense_output=False)
    sim.setdiag(0)
    sim.eliminate_zeros()
    return sim


def content_model(items, genre_cols, it2i, n_items):
    mat = np.zeros((n_items, len(genre_cols)), dtype=float)
    genre_df = items.set_index("item_id")[genre_cols]
    for item_id, idx in it2i.items():
        if item_id in genre_df.index:
            mat[idx] = genre_df.loc[item_id].values.astype(float)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sim = cosine_similarity(sparse.csr_matrix(mat), dense_output=False)
    sim.setdiag(0)
    sim.eliminate_zeros()
    return sim


def score_from_sim(user_row: sparse.csr_matrix, sim: sparse.csr_matrix):
    return user_row.dot(sim).toarray().ravel()


def mf_model(train_matrix: sparse.csr_matrix, n_components=50):
    svd = TruncatedSVD(n_components=n_components, random_state=SEED)
    user_factors = svd.fit_transform(train_matrix)
    item_factors = svd.components_.T
    return user_factors, item_factors


def recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    return len(set(rec_k) & set(relevant)) / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    rec_k = recommended[:k]
    dcg = 0.0
    for i, item in enumerate(rec_k):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(model_name, score_fn, train_matrix, test, u2i, it2i):
    rows = []
    train_coo = train_matrix.tocoo()
    seen_items = {uidx: set() for uidx in range(train_matrix.shape[0])}
    for uidx, iidx in zip(train_coo.row, train_coo.col):
        seen_items[uidx].add(iidx)

    test_by_user = test.groupby("user_id")["item_id"].apply(list).to_dict()
    for user_id, relevant_items in test_by_user.items():
        if user_id not in u2i:
            continue
        uidx = u2i[user_id]
        relevant_idx = [it2i[i] for i in relevant_items if i in it2i]
        if not relevant_idx:
            continue
        scores = score_fn(uidx).copy()
        if seen_items.get(uidx):
            scores[list(seen_items[uidx])] = -np.inf
        ranked_items = np.argsort(-scores).tolist()
        for k in K_LIST:
            rows.append({
                "model": model_name,
                "user_id": user_id,
                "k": k,
                "recall": recall_at_k(ranked_items, relevant_idx, k),
                "ndcg": ndcg_at_k(ranked_items, relevant_idx, k),
            })
    return pd.DataFrame(rows)


def sample_recommendations(user_id, score_fn, u2i, i2it, train_matrix, items, n=10):
    uidx = u2i[user_id]
    scores = score_fn(uidx).copy()
    seen = train_matrix[uidx].indices
    scores[seen] = -np.inf
    top = np.argsort(-scores)[:n]
    title_map = dict(zip(items["item_id"], items["title"]))
    rec = []
    for rank, idx in enumerate(top, 1):
        iid = i2it[idx]
        rec.append({"rank": rank, "item_id": int(iid), "title": title_map.get(iid, str(iid)), "score": float(scores[idx])})
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    ratings, items, genre_cols = load_data()
    train, test = leave_last_out(ratings)
    users, item_ids, u2i, it2i, i2it = make_mappings(train)
    n_users, n_items = len(users), len(item_ids)
    train_matrix = build_matrix(train, u2i, it2i, n_users, n_items)

    pop_scores = popularity_model(train, n_items, it2i)

    def pop_fn(uidx):
        return pop_scores

    sim_cf = item_item_model(train_matrix)

    def ii_fn(uidx):
        return score_from_sim(train_matrix[uidx], sim_cf)

    sim_content = content_model(items, genre_cols, it2i, n_items)

    def content_fn(uidx):
        return score_from_sim(train_matrix[uidx], sim_content)

    user_f, item_f = mf_model(train_matrix, n_components=50)

    def mf_fn(uidx):
        return user_f[uidx].dot(item_f.T)

    model_fns = [
        ("popularity", pop_fn),
        ("content_based_genres", content_fn),
        ("item_item_cf", ii_fn),
        ("matrix_factorization_svd", mf_fn),
    ]

    results = []
    for name, fn in model_fns:
        print("evaluating", name)
        results.append(evaluate(name, fn, train_matrix, test, u2i, it2i))
    all_res = pd.concat(results, ignore_index=True)
    summary = (
        all_res.groupby(["model", "k"], as_index=False)
        .agg(recall=("recall", "mean"), ndcg=("ndcg", "mean"), users=("user_id", "nunique"))
    )
    summary.to_csv(OUT / "metrics_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, metric, title in [(axes[0], "recall", "Recall@K (leave-last-out)"), (axes[1], "ndcg", "NDCG@K (leave-last-out)")]:
        for model, g in summary.groupby("model"):
            ax.plot(g["k"], g[metric], marker="o", label=model)
        ax.set_xlabel("K")
        ax.set_ylabel(metric.upper())
        ax.set_title(title)
        ax.set_xticks(K_LIST)
        ax.legend(frameon=False, fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "ranking_metrics.png", dpi=160)
    plt.close(fig)

    demo_user = int(test["user_id"].value_counts().index[0])
    samples = {}
    for name, fn in model_fns:
        samples[name] = sample_recommendations(demo_user, fn, u2i, i2it, train_matrix, items, n=10)
    (OUT / "sample_recommendations.json").write_text(
        json.dumps({"demo_user_id": demo_user, "recommendations": samples}, indent=2), encoding="utf-8"
    )

    user_counts = train["user_id"].value_counts()
    item_counts = train["item_id"].value_counts()
    cold = {
        "users_with_lt_5_ratings_train": int((user_counts < 5).sum()),
        "users_with_lt_10_ratings_train": int((user_counts < 10).sum()),
        "items_with_lt_5_ratings_train": int((item_counts < 5).sum()),
        "items_with_lt_10_ratings_train": int((item_counts < 10).sum()),
        "total_users": int(train["user_id"].nunique()),
        "total_items": int(train["item_id"].nunique()),
    }

    metrics = {
        "dataset": "MovieLens 100K",
        "split": "leave-last-out per user (by timestamp); test users/items restricted to those seen in train",
        "n_ratings_train": int(len(train)),
        "n_ratings_test": int(len(test)),
        "n_users": n_users,
        "n_items": n_items,
        "models": summary.to_dict(orient="records"),
        "cold_start": cold,
        "notes": [
            "Popularity baseline recommends globally popular unseen items.",
            "Content-based model uses cosine similarity over movie genre vectors, scored by user history.",
            "Item-item CF uses cosine similarity over item-user rating vectors.",
            "Matrix factorization uses TruncatedSVD (50 components) on the user-item rating matrix.",
            "Evaluation uses Recall@K and NDCG@K on the held-out last interaction per user (consistent protocol across models).",
        ],
    }
    (OUT / "metrics_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    lines = [
        "# Recommendation engine evaluation",
        "",
        f"- Dataset: MovieLens 100K ({n_users} users, {n_items} items, {len(train)} train / {len(test)} test interactions)",
        "- Split: leave-last-out per user (timestamp)",
        "",
        "## Ranking metrics",
    ]
    for _, r in summary.iterrows():
        lines.append(f"- {r['model']} @{int(r['k'])}: Recall={r['recall']:.4f}, NDCG={r['ndcg']:.4f}")
    lines += ["", "## Cold-start snapshot (train)"]
    for k, v in cold.items():
        lines.append(f"- {k}: {v}")
    (OUT / "evaluation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(summary.to_string(index=False))
    print("cold_start", cold)


if __name__ == "__main__":
    main()
