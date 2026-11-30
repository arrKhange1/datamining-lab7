# Загрузка MovieLens, картинки по данным и разбиение по времени.

import os
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-lab7")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REL_THRESHOLD = 4.0
# Короткая история и активные пользователи. В MovieLens нет людей с нулем оценок:
# в набор брали только тех, у кого оценок хотя бы 20.
SHORT_MAX = 30
ACTIVE_MIN = 100


def _style_plots():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    )


def dataset_dir(root):
    return Path(root) / "data" / "ml-latest-small"


def ensure_dataset(root):
    folder = dataset_dir(root)
    if (folder / "ratings.csv").exists():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    zip_path = folder.parent / "ml-latest-small.zip"
    print("Скачиваю MovieLens ml-latest-small...")
    urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(folder.parent)
    return folder


def load_tables(root):
    folder = ensure_dataset(root)
    ratings = pd.read_csv(folder / "ratings.csv")
    movies = pd.read_csv(folder / "movies.csv")
    tags = pd.read_csv(folder / "tags.csv")
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["timestamp"] = ratings["timestamp"].astype(int)
    movies["movieId"] = movies["movieId"].astype(int)
    tags["movieId"] = tags["movieId"].astype(int)
    # одна и та же пара пользователь-фильм иногда могла бы встретиться дважды
    ratings = (
        ratings.sort_values("timestamp")
        .drop_duplicates(["userId", "movieId"], keep="last")
        .reset_index(drop=True)
    )
    return ratings, movies, tags


def split_by_user_time(ratings, test_frac=0.2, min_train=5):
    """Последние 20% оценок каждого пользователя уходят в проверку.

    Режем по времени внутри истории человека, а не перемешиваем строки.
    Тогда более поздняя оценка не учит модель предсказывать более раннюю.
    """
    ordered = ratings.sort_values(["userId", "timestamp"], kind="mergesort")
    train_parts = []
    test_parts = []
    for _, group in ordered.groupby("userId", sort=False):
        n = len(group)
        n_test = max(1, int(np.floor(n * test_frac)))
        if n - n_test < min_train:
            n_test = max(1, n - min_train)
        train_parts.append(group.iloc[:-n_test])
        test_parts.append(group.iloc[-n_test:])
    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    _assert_time_order(train, test)
    return train, test


def split_global_time(ratings, quantile=0.8):
    """Один порог на весь набор: все, что позже, считается будущим."""
    cutoff = float(ratings["timestamp"].quantile(quantile))
    train = ratings[ratings["timestamp"] < cutoff].copy()
    test = ratings[ratings["timestamp"] >= cutoff].copy()
    return train, test, cutoff


def _assert_time_order(train, test):
    tr_max = train.groupby("userId")["timestamp"].max()
    te_min = test.groupby("userId")["timestamp"].min()
    both = tr_max.index.intersection(te_min.index)
    if len(both) and bool((tr_max.loc[both] > te_min.loc[both]).any()):
        raise RuntimeError("В обучении есть оценка позже проверочной")
    train_pairs = set(zip(train["userId"], train["movieId"]))
    test_pairs = set(zip(test["userId"], test["movieId"]))
    if train_pairs & test_pairs:
        raise RuntimeError("Одна и та же оценка попала и в обучение, и в проверку")


def user_segment(n_train):
    if n_train < SHORT_MAX:
        return "short"
    if n_train >= ACTIVE_MIN:
        return "active"
    return "middle"


def ratings_by_user(frame):
    out = {}
    for uid, group in frame.groupby("userId"):
        out[int(uid)] = {
            int(mid): float(rating)
            for mid, rating in zip(group["movieId"], group["rating"])
        }
    return out


def genre_map(movies):
    result = {}
    for mid, raw in zip(movies["movieId"], movies["genres"]):
        if not isinstance(raw, str) or raw == "(no genres listed)":
            result[int(mid)] = set()
        else:
            result[int(mid)] = set(raw.split("|"))
    return result


def movie_titles(movies):
    return {
        int(mid): {"title": title, "genres": genres}
        for mid, title, genres in zip(movies["movieId"], movies["title"], movies["genres"])
    }


def describe_data(ratings, movies, tags, train, test):
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size()
    span_days = (
        ratings.groupby("userId")["timestamp"].agg(lambda s: (s.max() - s.min()) / 86400)
    )
    n_users = int(ratings["userId"].nunique())
    n_catalog = int(movies["movieId"].nunique())
    n_rated = int(ratings["movieId"].nunique())
    counts = per_movie.sort_values(ascending=False)
    top_n = max(1, int(round(0.1 * len(counts))))
    train_movies = set(train["movieId"])
    rel_test = test[test["rating"] >= REL_THRESHOLD]
    unreachable = int((~rel_test["movieId"].isin(train_movies)).sum())
    train_counts = train.groupby("userId").size()
    test_pos_users = set(rel_test["userId"])
    eval_users = [int(uid) for uid in train_counts.index if int(uid) in test_pos_users]
    seg_counts = {"short": 0, "middle": 0, "active": 0}
    for uid in eval_users:
        seg_counts[user_segment(int(train_counts.loc[uid]))] += 1
    tr_max = train.groupby("userId")["timestamp"].max()
    te_min = test.groupby("userId")["timestamp"].min()
    same_second = int((tr_max.loc[te_min.index] == te_min).sum())
    t_min = pd.to_datetime(int(ratings["timestamp"].min()), unit="s")
    t_max = pd.to_datetime(int(ratings["timestamp"].max()), unit="s")
    return {
        "n_ratings": int(len(ratings)),
        "n_users": n_users,
        "n_catalog": n_catalog,
        "n_rated": n_rated,
        "n_tags": int(len(tags)),
        "n_tagged_movies": int(tags["movieId"].nunique()),
        "sparsity": float(1 - len(ratings) / (n_users * n_rated)),
        "rating_mean": float(ratings["rating"].mean()),
        "rating_median": float(ratings["rating"].median()),
        "ratings_per_user_min": int(per_user.min()),
        "ratings_per_user_median": float(per_user.median()),
        "ratings_per_user_mean": float(per_user.mean()),
        "ratings_per_user_max": int(per_user.max()),
        "ratings_per_movie_median": float(per_movie.median()),
        "ratings_per_movie_max": int(per_movie.max()),
        "time_min": str(t_min.date()),
        "time_max": str(t_max.date()),
        "users_within_one_day": int((span_days < 1).sum()),
        "users_over_a_year": int((span_days > 365).sum()),
        "top10pct_movies_rating_share": float(counts.iloc[:top_n].sum() / counts.sum()),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_train_movies": int(train["movieId"].nunique()),
        "n_eval_users": len(eval_users),
        "n_test_without_positive": int(test["userId"].nunique() - len(eval_users)),
        "segments": seg_counts,
        "same_second_boundary": same_second,
        "unreachable_relevant": unreachable,
        "relevant_test": int(len(rel_test)),
        "mean_relevant_per_eval_user": float(len(rel_test) / max(len(eval_users), 1)),
    }


def save_eda_plots(ratings, folder):
    _style_plots()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    values = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
    counts = [int((ratings["rating"] == v).sum()) for v in values]
    ax.bar([str(v) for v in values], counts, color="#3d5a80")
    ax.set_xlabel("Оценка")
    ax.set_ylabel("Число оценок")
    ax.set_title("Как распределены оценки")
    fig.tight_layout()
    fig.savefig(folder / "ratings.png", dpi=140)
    plt.close(fig)

    per_user = ratings.groupby("userId").size()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(per_user.clip(upper=400), bins=30, color="#3d5a80", edgecolor="white")
    ax.set_xlabel("Оценок у пользователя (все, что больше 400, собрано в последний столбец)")
    ax.set_ylabel("Число пользователей")
    ax.set_title("Кто сколько фильмов оценил")
    fig.tight_layout()
    fig.savefig(folder / "activity.png", dpi=140)
    plt.close(fig)

    per_movie = ratings.groupby("movieId").size().sort_values(ascending=False).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(np.arange(1, len(per_movie) + 1), per_movie, color="#c44536", linewidth=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("Фильм по убыванию числа оценок")
    ax.set_ylabel("Число оценок")
    ax.set_title("У большинства фильмов оценок мало")
    fig.tight_layout()
    fig.savefig(folder / "long_tail.png", dpi=140)
    plt.close(fig)
