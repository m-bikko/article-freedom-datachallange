"""Model 6: two-stage hybrid — multi-source candidate generation + LightGBM LambdaRank.

Stage 1 (candidates): per user, union of city-popularity top-N, item-kNN neighbours of
the user's history and content-similar items.
Stage 2 (ranking): LambdaRank over ~20 features mixing recency-weighted popularity,
geography, demographics, CF and multilingual content similarity.

Training labels come from sliding monthly folds strictly before the evaluation month,
so there is no temporal leakage.
"""
from __future__ import annotations

import re

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from . import calendar_kz, common

def _safe_mode(s: pd.Series):
    m = s.dropna().mode()
    return m.iat[0] if len(m) else np.nan


N_CITY_CAND = 50
N_KNN_CAND = 30
N_CONTENT_CAND = 30


class FoldContext:
    """Precomputes every signal needed to score (user, item) pairs at one cutoff."""

    def __init__(self, hist: pd.DataFrame, cutoff: str, events: pd.DataFrame, users_table: pd.DataFrame,
                 weather_ctx: dict | None = None, use_calendar: bool = False,
                 catalog_new: list[str] | None = None):
        self.cut = pd.Timestamp(cutoff)
        self.hist = hist
        self.events = events
        self.users_table = users_table
        # oracle next-month catalog items with zero history ("schedule" experiment)
        self.catalog_new = [i for i in (catalog_new or []) if i in events.index]
        self._init_weather(hist, weather_ctx)
        self.use_calendar = use_calendar
        if use_calendar:
            self.cal_month = calendar_kz.month_features(self.cut)
            self.item_hol_share = calendar_kz.item_holiday_share(hist)
        self.pool = common.candidate_pool(hist, cutoff)
        self.pool_set = set(self.pool)

        # --- popularity signals
        self.pop_decay = common.decayed_popularity(hist, cutoff)
        self.pop_decay_city = common.decayed_popularity(hist, cutoff, by_city=True)
        paid = hist[hist.sale_status == "PAID"]
        self.pop3 = paid[paid.reservation_time >= self.cut - pd.Timedelta(days=3)]["item_id"].value_counts()
        self.pop7 = paid[paid.reservation_time >= self.cut - pd.Timedelta(days=7)]["item_id"].value_counts()
        self.pop14 = paid[paid.reservation_time >= self.cut - pd.Timedelta(days=14)]["item_id"].value_counts()
        self.pop30 = paid[paid.reservation_time >= self.cut - pd.Timedelta(days=30)]["item_id"].value_counts()
        prev_week = paid[(paid.reservation_time >= self.cut - pd.Timedelta(days=14))
                         & (paid.reservation_time < self.cut - pd.Timedelta(days=7))]["item_id"].value_counts()
        self.pop7_prev = prev_week
        self.glob_rank_pos = {i: r for r, i in enumerate(self.pop_decay.index)}

        # --- item stats
        g = hist.groupby("item_id")["reservation_time"]
        self.item_first = g.min()
        self.item_last = g.max()
        self.item_nu = hist.groupby("item_id")["user_id"].nunique()
        self.item_city = hist.groupby("item_id")["city"].agg(_safe_mode)

        # --- CF: item-item cosine on the decayed user-item matrix
        days = (self.cut - hist["reservation_time"]).dt.total_seconds() / 86400.0
        w = hist["weight"] * np.power(0.5, days / (common.HALF_LIFE_DAYS * 2))
        uc = hist["user_id"].astype("category")
        ic = hist["item_id"].astype("category")
        self.mat = sp.csr_matrix(
            (w.to_numpy(), (uc.cat.codes, ic.cat.codes)),
            shape=(len(uc.cat.categories), len(ic.cat.categories)),
        )
        self.u_pos = {u: j for j, u in enumerate(uc.cat.categories)}
        self.i_pos = {i: j for j, i in enumerate(ic.cat.categories)}
        self.i_index = list(ic.cat.categories)
        item_norm = normalize(self.mat.T.tocsr())
        self.sim = (item_norm @ item_norm.T).toarray()
        np.fill_diagonal(self.sim, 0.0)

        # --- content: TF-IDF over pool + history items (+ oracle catalog items)
        known = [i for i in set(hist.item_id) | self.pool_set | set(self.catalog_new)
                 if i in events.index]
        vec = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.X = normalize(vec.fit_transform(events.loc[known, "text"]))
        self.t_pos = {i: j for j, i in enumerate(known)}

        # --- per-user history and profiles
        self.hist_by_user = dict(tuple(hist.groupby("user_id")))
        cat_hist = hist.merge(events[["film_genre"]], left_on="item_id", right_index=True, how="left")
        self.user_cats = cat_hist.groupby("user_id")["event_category"].agg(lambda s: s.value_counts(normalize=True).to_dict())
        self.user_genres = cat_hist.dropna(subset=["film_genre"]).groupby("user_id")["film_genre"].agg(
            lambda s: s.str.lower().value_counts(normalize=True).to_dict()
        )
        self.item_cat = hist.groupby("item_id")["event_category"].agg(_safe_mode)

        # city-ranked candidate lists
        self.city_rank = {}
        glob = [i for i in self.pop_decay.index if i in self.pool_set]
        for city in users_table["city"].dropna().unique():
            if city in self.pop_decay_city.index.get_level_values(0):
                ranked = [i for i in self.pop_decay_city.loc[city].index if i in self.pool_set]
                self.city_rank[city] = ranked + [i for i in glob if i not in set(ranked)]
            else:
                self.city_rank[city] = glob
        self.glob_rank = glob

    # ---------------------------------------------------------------- weather
    def _init_weather(self, hist: pd.DataFrame, weather_ctx: dict | None):
        """Booking-day weather aggregates per item/user + target-month normals."""
        self.wx = weather_ctx
        if weather_ctx is None:
            return
        daily = weather_ctx["daily"]
        joined = hist[["user_id", "item_id", "city", "reservation_time"]].copy()
        keys = pd.MultiIndex.from_arrays(
            [joined["city"], joined["reservation_time"].dt.normalize()]
        )
        joined["b_temp"] = daily["temp"].reindex(keys).to_numpy()
        joined["b_bad"] = daily["bad"].reindex(keys).to_numpy()
        gi = joined.groupby("item_id")
        self.item_wx_temp = gi["b_temp"].mean()
        self.item_wx_bad = gi["b_bad"].mean()
        gu = joined.groupby("user_id")
        self.user_wx_temp = gu["b_temp"].mean()
        clim = weather_ctx["clim"]
        month = self.cut.month
        prev_month = (self.cut - pd.offsets.MonthBegin(1)).month
        self.clim_now = {c: clim.loc[(c, month)] for c in clim.index.get_level_values(0).unique()}
        self.clim_prev = {c: clim.loc[(c, prev_month)] for c in clim.index.get_level_values(0).unique()}

    def _calendar_feats(self, it) -> dict:
        if not self.use_calendar:
            return {}
        return {**self.cal_month, "item_hol_share": float(self.item_hol_share.get(it, np.nan))}

    def _schedule_feats(self, it) -> dict:
        if not self.catalog_new:
            return {}
        year = self.events["film_year"].get(it, np.nan)
        return {
            "is_new": 0.0 if it in self.item_first.index else 1.0,
            "kz_film": float(self.events["kz_film"].get(it, 0.0)),
            "year_delta": float(self.cut.year - year) if pd.notna(year) else np.nan,
        }

    def _weather_feats(self, user: str, city, it) -> dict:
        if self.wx is None:
            return {}
        cn = self.clim_now.get(city)
        cp = self.clim_prev.get(city)
        clim_temp = float(cn["clim_temp"]) if cn is not None else np.nan
        item_temp = float(self.item_wx_temp.get(it, np.nan))
        return {
            "clim_temp": clim_temp,
            "clim_snow_share": float(cn["clim_snow_share"]) if cn is not None else np.nan,
            "clim_bad_share": float(cn["clim_bad_share"]) if cn is not None else np.nan,
            "clim_temp_delta": clim_temp - float(cp["clim_temp"]) if cn is not None and cp is not None else np.nan,
            "item_wx_temp": item_temp,
            "item_wx_bad": float(self.item_wx_bad.get(it, np.nan)),
            "temp_gap": abs(item_temp - clim_temp) if not (np.isnan(item_temp) or np.isnan(clim_temp)) else np.nan,
            "u_wx_temp": float(self.user_wx_temp.get(user, np.nan)),
        }

    # ---------------------------------------------------------------- helpers
    def _user_profile_vec(self, h: pd.DataFrame):
        h = h[h.item_id.isin(self.t_pos)]
        if h.empty:
            return None, set()
        days = (self.cut - h["reservation_time"]).dt.total_seconds() / 86400.0
        w = (h["weight"] * np.power(0.5, days / 45.0)).to_numpy()
        prof = sp.csr_matrix(w / w.sum()) @ self.X[[self.t_pos[i] for i in h.item_id]]
        return prof, set(h.item_id)

    def candidates_for(self, user: str) -> list[str]:
        city = self.users_table["city"].get(user)
        cands = list(self.city_rank.get(city, self.glob_rank)[:N_CITY_CAND])
        h = self.hist_by_user.get(user)
        if h is not None:
            seen = set(h.item_id)
            # kNN candidates
            j = self.u_pos.get(user)
            if j is not None and self.mat[j].nnz > 0:
                pool_idx = np.array([self.i_pos[i] for i in self.pool if i in self.i_pos])
                pool_ids = np.array([i for i in self.pool if i in self.i_pos])
                scores = np.asarray(self.mat[j] @ self.sim[:, pool_idx]).ravel()
                order = np.argsort(-scores)
                cands += [pool_ids[o] for o in order[:N_KNN_CAND] if scores[o] > 0]
            # content candidates
            prof, seen_t = self._user_profile_vec(h)
            if prof is not None:
                pool_known = [i for i in self.pool if i in self.t_pos]
                Xp = self.X[[self.t_pos[i] for i in pool_known]]
                scores = np.asarray((Xp @ prof.T).todense()).ravel()
                order = np.argsort(-scores)
                cands += [pool_known[o] for o in order[:N_CONTENT_CAND] if scores[o] > 0]
            cands = [c for c in dict.fromkeys(cands) if c not in seen]
        else:
            cands = list(dict.fromkeys(cands))
        if self.catalog_new:
            cands += [c for c in self.catalog_new if c not in set(cands)]
        return cands

    def features(self, user: str, items: list[str]) -> pd.DataFrame:
        city = self.users_table["city"].get(user)
        gender = self.users_table["gender"].get(user)
        age = self.users_table["age"].get(user)
        h = self.hist_by_user.get(user)
        n_inter = 0 if h is None else len(h)
        days_last = 999.0 if h is None else (self.cut - h["reservation_time"].max()).total_seconds() / 86400.0

        # cross signals
        knn_scores = {}
        j = self.u_pos.get(user)
        if j is not None and self.mat[j].nnz > 0:
            idx = [self.i_pos[i] for i in items if i in self.i_pos]
            ids = [i for i in items if i in self.i_pos]
            s = np.asarray(self.mat[j] @ self.sim[:, idx]).ravel()
            knn_scores = dict(zip(ids, s))
        content_scores = {}
        if h is not None:
            prof, _ = self._user_profile_vec(h)
            if prof is not None:
                ids = [i for i in items if i in self.t_pos]
                Xp = self.X[[self.t_pos[i] for i in ids]]
                s = np.asarray((Xp @ prof.T).todense()).ravel()
                content_scores = dict(zip(ids, s))

        ucats = self.user_cats.get(user, {})
        ugenres = self.user_genres.get(user, {})
        ev = self.events
        rows = []
        for it in items:
            genre = str(ev["film_genre"].get(it, "")).lower()
            fcsk = str(ev["film_fcsk"].get(it, ""))
            m = re.search(r"\d+", fcsk)
            city_score = 0.0
            if city is not None and (city, it) in self.pop_decay_city.index:
                city_score = float(self.pop_decay_city.loc[(city, it)])
            p3 = float(self.pop3.get(it, 0)); p7 = float(self.pop7.get(it, 0))
            p14 = float(self.pop14.get(it, 0)); p30 = float(self.pop30.get(it, 0))
            p7prev = float(self.pop7_prev.get(it, 0))
            rows.append({
                "pop_decay": float(self.pop_decay.get(it, 0.0)),
                "pop_decay_city": city_score,
                "pop_rank": float(self.glob_rank_pos.get(it, 9999)),
                "pop3": p3,
                "pop7": p7,
                "pop30": p30,
                "trend_7_30": p7 / (p30 + 1.0),
                "accel": p7 - p7prev,
                "share_recent": p14 / (float(self.item_nu.get(it, 0)) + 1.0),
                "cat_code": CAT_CODES.get(self.item_cat.get(it), -1),
                "item_age_d": (self.cut - self.item_first[it]).total_seconds() / 86400.0 if it in self.item_first.index else -1.0,
                "item_last_d": (self.cut - self.item_last[it]).total_seconds() / 86400.0 if it in self.item_last.index else -1.0,
                "item_nu": float(self.item_nu.get(it, 0)),
                "city_match": 1.0 if self.item_city.get(it) == city else 0.0,
                "duration": float(ev["film_duration"].get(it, np.nan)),
                "fcsk_age": float(m.group()) if m else np.nan,
                "knn": float(knn_scores.get(it, 0.0)),
                "content": float(content_scores.get(it, 0.0)),
                "cat_aff": float(ucats.get(self.item_cat.get(it), 0.0)),
                "genre_aff": float(ugenres.get(genre, 0.0)),
                "u_n_inter": float(n_inter),
                "u_days_last": float(days_last),
                "u_age": float(age) if pd.notna(age) else np.nan,
                "u_gender": {"MALE": 0, "FEMALE": 1}.get(gender, -1),
                **self._weather_feats(user, city, it),
                **self._calendar_feats(it),
                **self._schedule_feats(it),
            })
        return pd.DataFrame(rows, index=items)


CAT_CODES = {
    "Фильм": 0, "Театральное представление": 1, "Концерт": 2,
    "Спортивное мероприятие": 3, "Цирковое представление": 4, "Детям": 5,
    "Развлечения": 6, "Мастер-класс": 7, "Музей": 8, "Тур": 9, "Разное": 10,
}

FEATS = ["pop_decay", "pop_decay_city", "pop_rank", "pop3", "pop7", "pop30",
         "trend_7_30", "accel", "share_recent", "cat_code", "item_age_d",
         "item_last_d", "item_nu", "city_match", "duration", "fcsk_age",
         "knn", "content", "cat_aff", "genre_aff",
         "u_n_inter", "u_days_last", "u_age", "u_gender"]
WEATHER_FEATS = ["clim_temp", "clim_snow_share", "clim_bad_share", "clim_temp_delta",
                 "item_wx_temp", "item_wx_bad", "temp_gap", "u_wx_temp"]
CAL_FEATS = ["cal_holiday_days", "cal_has_major", "cal_delta", "item_hol_share"]
SCHED_FEATS = ["is_new", "kz_film", "year_delta"]
CATEGORICAL = ["cat_code", "u_gender"]


def _fold_dataset(df, cutoff, events, users_table, max_cand=80, n_rand_neg=40, seed=42,
                  weather_ctx=None, use_calendar=False, use_schedule=False):
    hist, gt = common.temporal_split(df, cutoff)
    catalog_new = None
    if use_schedule:
        catalog_new = sorted(common.month_catalog(df, cutoff) - set(hist.item_id))
    ctx = FoldContext(hist, cutoff, events, users_table, weather_ctx=weather_ctx,
                      use_calendar=use_calendar, catalog_new=catalog_new)
    rng = np.random.default_rng(seed)
    pool_arr = np.array(ctx.pool)
    X_parts, y_parts, groups = [], [], []
    cand_cap = max_cand + len(ctx.catalog_new)
    for u, actual in gt.items():
        cands = ctx.candidates_for(u)[:cand_cap]
        # positives from the pool must be present as training signal; random pool
        # negatives are added so tail items appear with both labels — otherwise the
        # ranker learns the inverted "unpopular => relevant" rule (sampling bias)
        pos_in_pool = [i for i in actual if i in ctx.pool_set]
        rand_neg = pool_arr[rng.choice(len(pool_arr), min(n_rand_neg, len(pool_arr)), replace=False)]
        cands = list(dict.fromkeys(cands + pos_in_pool + list(rand_neg)))
        if not cands:
            continue
        f = ctx.features(u, cands)
        y = np.array([1 if i in set(actual) else 0 for i in cands])
        if y.sum() == 0:
            continue
        X_parts.append(f)
        y_parts.append(y)
        groups.append(len(cands))
    return pd.concat(X_parts), np.concatenate(y_parts), groups


def hybrid_lgbm(df, eval_cutoff, events, users_table, train_cutoffs, users, k=10,
                weather_ctx=None, use_calendar=False, use_schedule=False):
    feats = (FEATS + (WEATHER_FEATS if weather_ctx is not None else [])
             + (CAL_FEATS if use_calendar else [])
             + (SCHED_FEATS if use_schedule else []))
    X_tr, y_tr, g_tr = [], [], []
    for c in train_cutoffs:
        X, y, g = _fold_dataset(df, c, events, users_table, weather_ctx=weather_ctx,
                                use_calendar=use_calendar, use_schedule=use_schedule)
        X_tr.append(X)
        y_tr.append(y)
        g_tr += g
    X_tr = pd.concat(X_tr)[feats]
    y_tr = np.concatenate(y_tr)

    ranker = lgb.LGBMRanker(
        objective="lambdarank", metric="map", eval_at=[10],
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
        random_state=42, verbose=-1,
    )
    ranker.fit(X_tr, y_tr, group=g_tr, categorical_feature=CATEGORICAL)

    hist, _ = common.temporal_split(df, eval_cutoff)
    catalog_new = None
    if use_schedule:
        catalog_new = sorted(common.month_catalog(df, eval_cutoff) - set(hist.item_id))
    ctx = FoldContext(hist, eval_cutoff, events, users_table, weather_ctx=weather_ctx,
                      use_calendar=use_calendar, catalog_new=catalog_new)
    recs, recs_rrf = {}, {}
    rrf_k = 20.0
    cand_cap = 120 + len(ctx.catalog_new)
    for u in users:
        cands = ctx.candidates_for(u)[:cand_cap]
        if not cands:
            recs[u] = recs_rrf[u] = ctx.glob_rank[:k]
            continue
        f = ctx.features(u, cands)[feats]
        scores = ranker.predict(f)
        order = np.argsort(-scores)
        recs[u] = [cands[o] for o in order[:k]]
        # RRF blend of the learned ranking with a popularity prior: robust to months
        # where raw momentum persists (holiday holdovers) and the churn rule misfires
        pop_scores = f["pop_decay_city"].to_numpy() * 1000 + f["pop_decay"].to_numpy()
        r_model = np.empty(len(cands)); r_model[order] = np.arange(len(cands))
        pop_order = np.argsort(-pop_scores)
        r_pop = np.empty(len(cands)); r_pop[pop_order] = np.arange(len(cands))
        rrf = 1.0 / (rrf_k + r_model) + 1.0 / (rrf_k + r_pop)
        blend_order = np.argsort(-rrf)
        recs_rrf[u] = [cands[o] for o in blend_order[:k]]
    return recs, recs_rrf, ranker
