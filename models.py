# Четыре способа составить список: популярное, текст, SVD и ALS.

import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from surprise import SVD, Dataset, Reader

REL_THRESHOLD = 4.0


def _top_from_scores(scores, k):
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    if not np.any(valid):
        return []
    # при равном счете берем меньший номер, чтобы список не менялся от запуска к запуску
    index = np.arange(len(scores))
    key = np.where(valid, -scores, np.inf)
    order = np.lexsort((index, key))
    chosen = [int(i) for i in order if valid[i]]
    return chosen[:k]


def recommend_popular(train, users, k):
    """Чем чаще фильм оценивали в обучении, тем он выше. Средняя оценка только разрывает ничью."""
    grouped = train.groupby("movieId")["rating"].agg(["size", "mean"])
    grouped["score"] = grouped["size"] + grouped["mean"] / 100.0
    grouped = grouped.sort_values("score", ascending=False)
    ranking = [int(mid) for mid in grouped.index]
    score_of = {int(mid): float(sc) for mid, sc in grouped["score"].items()}
    seen = train.groupby("userId")["movieId"].agg(lambda s: set(int(x) for x in s)).to_dict()
    out = {}
    for uid in users:
        banned = seen.get(int(uid), set())
        picked = []
        for mid in ranking:
            if mid in banned:
                continue
            picked.append((mid, score_of[mid]))
            if len(picked) == k:
                break
        out[int(uid)] = picked
    return out


def _movie_text(title, genres):
    title = "" if pd.isna(title) else str(title)
    # год в скобках — не вкус человека. Иначе модель рекомендует «все фильмы 1999 года»
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title)
    genres = "" if pd.isna(genres) else str(genres)
    if genres == "(no genres listed)":
        genres = ""
    # дефис в Sci-Fi и Film-Noir иначе разрежет жанр на два слова
    genres = genres.replace("|", " ").replace("-", "")
    return f"{title} {genres}".strip()


def recommend_content(train, movies, users, k):
    """Профиль — среднее по фильмам с оценкой 4 и выше. Ищем близкие по косинусу."""
    item_ids = np.array(sorted(int(x) for x in train["movieId"].unique()))
    i_map = {int(mid): i for i, mid in enumerate(item_ids)}
    text_by_id = {
        int(mid): _movie_text(title, genres)
        for mid, title, genres in zip(movies["movieId"], movies["title"], movies["genres"])
    }
    texts = [text_by_id.get(int(mid), "") for mid in item_ids]
    # «the» и слова из одной буквы только шумят. Редкое слово из одного названия тоже убираю.
    tfidf = TfidfVectorizer(
        max_features=10000,
        min_df=2,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    matrix = normalize(tfidf.fit_transform(texts), norm="l2", axis=1)

    liked = train[train["rating"] >= REL_THRESHOLD]
    like_idx = {}
    like_w = {}
    for uid, group in liked.groupby("userId"):
        cols = [i_map[int(m)] for m in group["movieId"] if int(m) in i_map]
        weights = [float(r) for m, r in zip(group["movieId"], group["rating"]) if int(m) in i_map]
        like_idx[int(uid)] = np.array(cols, dtype=int)
        like_w[int(uid)] = np.array(weights, dtype=float)

    # если человек ни разу не поставил 4, берем все его оценки, иначе профиль пустой
    fallback_idx = {}
    fallback_w = {}
    for uid, group in train.groupby("userId"):
        uid = int(uid)
        if uid in like_idx:
            continue
        cols = [i_map[int(m)] for m in group["movieId"]]
        weights = [float(r) for r in group["rating"]]
        fallback_idx[uid] = np.array(cols, dtype=int)
        fallback_w[uid] = np.array(weights, dtype=float)

    seen = train.groupby("userId")["movieId"].agg(lambda s: set(int(x) for x in s)).to_dict()
    out = {}
    for uid in users:
        uid = int(uid)
        if uid in like_idx:
            cols, weights = like_idx[uid], like_w[uid]
        else:
            cols, weights = fallback_idx[uid], fallback_w[uid]
        profile = np.asarray(matrix[cols].T.dot(weights)).ravel()
        norm = np.linalg.norm(profile)
        if norm == 0:
            out[uid] = []
            continue
        profile /= norm
        scores = np.asarray(matrix.dot(profile)).ravel()
        banned = [i_map[mid] for mid in seen.get(uid, set()) if mid in i_map]
        scores[banned] = -np.inf
        chosen = _top_from_scores(scores, k)
        out[uid] = [(int(item_ids[i]), float(scores[i])) for i in chosen]
    return out


def recommend_svd(train, users, k):
    """SVD по явным оценкам. В список попадает прогноз, а не сам факт просмотра."""
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(train[["userId", "movieId", "rating"]], reader)
    trainset = data.build_full_trainset()
    algo = SVD(n_factors=50, n_epochs=20, random_state=42)
    algo.fit(trainset)

    # сверяем быстрый счет с обычным predict, чтобы не перепутать формулу
    raw_u = int(train.iloc[0]["userId"])
    raw_i = int(train.iloc[0]["movieId"])
    manual = _svd_pair_score(algo, trainset, raw_u, raw_i)
    packed = algo.predict(raw_u, raw_i).est
    if abs(max(0.5, min(5.0, manual)) - packed) > 1e-4:
        raise RuntimeError("Быстрый счет SVD не совпал с surprise")

    n_items = trainset.n_items
    raw_items = np.array([int(trainset.to_raw_iid(i)) for i in range(n_items)])
    out = {}
    for uid in users:
        uid = int(uid)
        inner_u = trainset.to_inner_uid(uid)
        scores = _svd_user_scores(algo, trainset, inner_u)
        seen = [iid for iid, _ in trainset.ur[inner_u]]
        scores[seen] = -np.inf
        chosen = _top_from_scores(scores, k)
        out[uid] = [(int(raw_items[i]), float(scores[i])) for i in chosen]
    return out


def _svd_user_scores(algo, trainset, inner_u):
    return (
        trainset.global_mean
        + algo.bu[inner_u]
        + algo.bi
        + algo.qi @ algo.pu[inner_u]
    )


def _svd_pair_score(algo, trainset, raw_u, raw_i):
    inner_u = trainset.to_inner_uid(raw_u)
    inner_i = trainset.to_inner_iid(raw_i)
    return float(
        trainset.global_mean
        + algo.bu[inner_u]
        + algo.bi[inner_i]
        + np.dot(algo.qi[inner_i], algo.pu[inner_u])
    )


def recommend_als(train, users, k):
    """Оценка 4 и выше становится положительным сигналом. Дальше обычный ALS."""
    user_ids = np.array(sorted(int(x) for x in train["userId"].unique()))
    item_ids = np.array(sorted(int(x) for x in train["movieId"].unique()))
    u_map = {int(uid): i for i, uid in enumerate(user_ids)}
    i_map = {int(mid): i for i, mid in enumerate(item_ids)}

    liked = train[train["rating"] >= REL_THRESHOLD]
    rows = [u_map[int(u)] for u in liked["userId"]]
    cols = [i_map[int(m)] for m in liked["movieId"]]
    # сама оценка говорит, насколько сигнал сильный
    vals = liked["rating"].to_numpy(dtype=np.float32)
    matrix = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)))

    from implicit.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(
        factors=64,
        regularization=0.05,
        iterations=15,
        random_state=42,
        alpha=40.0,
        use_gpu=False,
        num_threads=1,
    )
    model.fit(matrix, show_progress=False)

    seen = train.groupby("userId")["movieId"].agg(lambda s: set(int(x) for x in s)).to_dict()
    user_factors = np.asarray(model.user_factors)
    item_factors = np.asarray(model.item_factors)
    out = {}
    for uid in users:
        uid = int(uid)
        scores = item_factors @ user_factors[u_map[uid]]
        banned = [i_map[mid] for mid in seen.get(uid, set()) if mid in i_map]
        scores[banned] = -np.inf
        chosen = _top_from_scores(scores, k)
        out[uid] = [(int(item_ids[i]), float(scores[i])) for i in chosen]
    return out


def recommend(name, train, movies, users, k):
    if name == "popular":
        return recommend_popular(train, users, k)
    if name == "content":
        return recommend_content(train, movies, users, k)
    if name == "svd":
        return recommend_svd(train, users, k)
    if name == "als":
        return recommend_als(train, users, k)
    raise ValueError(f"Неизвестная модель: {name}")
