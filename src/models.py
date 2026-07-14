"""Candidate models 1-5: popularity baselines, CF (item-kNN, ALS), content-based.

Every model returns {user_id: [item_id, ...]} (top-10) for the requested users and
draws recommendations from the shared candidate pool, so the comparison is fair.
Personalized models fall back to city popularity for cold users.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from . import common


def _rank_city_fallback(hist, cutoff, users, user_city, pool, k=10):
    """Per-city decayed-popularity top-k with global fallback."""
    pool_set = set(pool)
    city_pop = common.decayed_popularity(hist, cutoff, by_city=True)
    glob = [i for i in common.decayed_popularity(hist, cutoff).index if i in pool_set][:k]
    by_city = {}
    for city in user_city.dropna().unique():
        if city in city_pop.index.get_level_values(0):
            ranked = [i for i in city_pop.loc[city].index if i in pool_set][:k]
            by_city[city] = ranked + [i for i in glob if i not in ranked][: k - len(ranked)]
    return {u: by_city.get(user_city.get(u), glob) for u in users}, glob


def global_pop(hist, cutoff, users, user_city, pool, k=10):
    pool_set = set(pool)
    top = [i for i in common.decayed_popularity(hist, cutoff).index if i in pool_set][:k]
    return {u: top for u in users}


def city_pop(hist, cutoff, users, user_city, pool, k=10):
    recs, _ = _rank_city_fallback(hist, cutoff, users, user_city, pool, k)
    return recs


def _ui_matrix(hist, cutoff):
    """Time-decayed, status-weighted user-item sparse matrix."""
    cut = pd.Timestamp(cutoff)
    days = (cut - hist["reservation_time"]).dt.total_seconds() / 86400.0
    w = hist["weight"] * np.power(0.5, days / (common.HALF_LIFE_DAYS * 2))
    uids = hist["user_id"].astype("category")
    iids = hist["item_id"].astype("category")
    mat = sp.csr_matrix(
        (w.to_numpy(), (uids.cat.codes, iids.cat.codes)),
        shape=(len(uids.cat.categories), len(iids.cat.categories)),
    )
    return mat, list(uids.cat.categories), list(iids.cat.categories)


def item_knn(hist, cutoff, users, user_city, pool, k=10):
    mat, u_index, i_index = _ui_matrix(hist, cutoff)
    fallback, _ = _rank_city_fallback(hist, cutoff, users, user_city, pool, k)
    item_norm = normalize(mat.T.tocsr())            # items x users
    sim = (item_norm @ item_norm.T).toarray()       # ~2k x 2k
    np.fill_diagonal(sim, 0.0)
    uid_pos = {u: j for j, u in enumerate(u_index)}
    iid_pos = {i: j for j, i in enumerate(i_index)}
    pool_idx = np.array([iid_pos[i] for i in pool if i in iid_pos])
    pool_ids = np.array([i for i in pool if i in iid_pos])
    recs = {}
    for u in users:
        j = uid_pos.get(u)
        row = mat[j] if j is not None else None
        if row is None or row.nnz == 0:
            recs[u] = fallback[u]
            continue
        scores = row @ sim[:, pool_idx]             # 1 x pool
        scores = np.asarray(scores).ravel()
        seen = set(i_index[c] for c in row.indices)
        order = np.argsort(-scores)
        top = [pool_ids[o] for o in order if scores[o] > 0 and pool_ids[o] not in seen][:k]
        recs[u] = top + [i for i in fallback[u] if i not in top][: k - len(top)]
    return recs


def als(hist, cutoff, users, user_city, pool, k=10, factors=64, reg=0.05, iters=30, alpha=40.0):
    import implicit

    mat, u_index, i_index = _ui_matrix(hist, cutoff)
    fallback, _ = _rank_city_fallback(hist, cutoff, users, user_city, pool, k)
    model = implicit.als.AlternatingLeastSquares(
        factors=factors, regularization=reg, iterations=iters, random_state=42
    )
    model.fit(mat * alpha, show_progress=False)
    uid_pos = {u: j for j, u in enumerate(u_index)}
    iid_pos = {i: j for j, i in enumerate(i_index)}
    pool_idx = np.array([iid_pos[i] for i in pool if i in iid_pos])
    pool_ids = np.array([i for i in pool if i in iid_pos])
    item_f = model.item_factors[pool_idx]
    recs = {}
    for u in users:
        j = uid_pos.get(u)
        if j is None or mat[j].nnz == 0:
            recs[u] = fallback[u]
            continue
        scores = model.user_factors[j] @ item_f.T
        seen = set(i_index[c] for c in mat[j].indices)
        order = np.argsort(-scores)
        top = [pool_ids[o] for o in order if pool_ids[o] not in seen][:k]
        recs[u] = top + [i for i in fallback[u] if i not in top][: k - len(top)]
    return recs


def content_tfidf(hist, cutoff, users, user_city, pool, events, k=10):
    """Multilingual (RU/KZ) TF-IDF over event texts; user profile = decayed mean of
    consumed item vectors; cosine scoring over the candidate pool."""
    fallback, _ = _rank_city_fallback(hist, cutoff, users, user_city, pool, k)
    known = [i for i in set(hist.item_id) | set(pool) if i in events.index]
    vec = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(events.loc[known, "text"])
    X = normalize(X)
    pos = {i: j for j, i in enumerate(known)}
    pool_known = [i for i in pool if i in pos]
    Xp = X[[pos[i] for i in pool_known]]
    cut = pd.Timestamp(cutoff)
    recs = {}
    hist_by_user = dict(tuple(hist.groupby("user_id")[["item_id", "reservation_time", "weight"]]))
    for u in users:
        h = hist_by_user.get(u)
        if h is None:
            recs[u] = fallback[u]
            continue
        h = h[h.item_id.isin(pos)]
        if h.empty:
            recs[u] = fallback[u]
            continue
        days = (cut - h["reservation_time"]).dt.total_seconds() / 86400.0
        w = (h["weight"] * np.power(0.5, days / 45.0)).to_numpy()
        prof = sp.csr_matrix(w / w.sum()) @ X[[pos[i] for i in h.item_id]]
        scores = np.asarray((Xp @ prof.T).todense()).ravel()
        seen = set(h.item_id)
        order = np.argsort(-scores)
        top = [pool_known[o] for o in order if scores[o] > 0 and pool_known[o] not in seen][:k]
        recs[u] = top + [i for i in fallback[u] if i not in top][: k - len(top)]
    return recs
