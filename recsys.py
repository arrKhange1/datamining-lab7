#!/usr/bin/env python3
# Лабораторная 7. Сравнение рекомендаций на MovieLens.
# python recsys.py --dataset movielens --model all --k 10 --evaluate --output results

import argparse
import json
from pathlib import Path

import pandas as pd

from data_prep import (
    ACTIVE_MIN,
    SHORT_MAX,
    describe_data,
    genre_map,
    load_tables,
    movie_titles,
    ratings_by_user,
    save_eda_plots,
    split_by_user_time,
    split_global_time,
    user_segment,
)
from metrics import MODEL_ORDER, evaluate
from models import recommend

KS = (5, 10, 20)


def parse_args():
    parser = argparse.ArgumentParser(description="Рекомендации фильмов на MovieLens")
    parser.add_argument("--dataset", default="movielens", choices=["movielens"])
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", "popular", "content", "svd", "als"],
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="results")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Посчитать метрики. Для --model all метрики считаются всегда.",
    )
    parser.add_argument("--data-root", default=".")
    return parser.parse_args()


def models_for_run(name, do_eval):
    if name == "all":
        return list(MODEL_ORDER)
    # без бейзлайна сравнение неполное, поэтому при оценке он добавляется сам
    if do_eval and name != "popular":
        return ["popular", name]
    return [name]


def eval_user_ids(train, test):
    test_by_user = ratings_by_user(test)
    train_counts = {int(uid): int(n) for uid, n in train.groupby("userId").size().items()}
    users = []
    for uid, pairs in test_by_user.items():
        if uid not in train_counts:
            continue
        if any(rating >= 4 for rating in pairs.values()):
            users.append(uid)
    return users, test_by_user, train_counts


def fit_models(names, train, movies, users, k):
    recs = {}
    for name in names:
        print(f"Обучаю {name}...")
        recs[name] = recommend(name, train, movies, users, k)
    return recs


def popular_top_ids(train, n=100):
    counts = train.groupby("movieId").size().sort_values(ascending=False)
    return set(int(mid) for mid in counts.head(n).index)


def pick_examples(train, test_by_user, train_counts, genres, users):
    liked = train[train["rating"] >= 4]

    def focus(uid):
        mids = liked.loc[liked["userId"] == uid, "movieId"]
        bag = []
        for mid in mids:
            bag.extend(genres.get(int(mid), set()))
        if not bag:
            return None, 0.0, 0
        counts = pd.Series(bag).value_counts()
        top_genre = str(counts.index[0])
        share = float(counts.iloc[0] / counts.sum())
        return top_genre, share, int(len(mids))

    active = []
    short = []
    for uid in users:
        genre, share, n_likes = focus(uid)
        if genre is None:
            continue
        n_rel = sum(1 for rating in test_by_user[uid].values() if rating >= 4)
        row = (share, n_likes, n_rel, genre, uid)
        if train_counts[uid] >= ACTIVE_MIN and n_likes >= 8:
            active.append(row)
        if train_counts[uid] < SHORT_MAX and n_likes >= 5 and n_rel >= 2:
            short.append(row)

    def choose(rows, skip_drama):
        pool = rows
        if skip_drama:
            narrow = [row for row in rows if row[3] != "Drama"]
            if narrow:
                pool = narrow
        # сначала самый узкий вкус, при равенстве меньший id
        pool = sorted(pool, key=lambda row: (-row[0], row[4]))
        return pool[0][4] if pool else None

    focused = choose(active, skip_drama=True)
    beginner = choose(short, skip_drama=True)
    return focused, beginner


def history_rows(train, titles, uid, limit=8):
    group = train[train["userId"] == uid].sort_values("timestamp")
    liked = group[group["rating"] >= 4].tail(limit)
    rows = []
    for _, rec in liked.iterrows():
        mid = int(rec["movieId"])
        info = titles.get(mid, {})
        rows.append(
            {
                "movieId": mid,
                "title": info.get("title", str(mid)),
                "genres": info.get("genres", ""),
                "rating": float(rec["rating"]),
            }
        )
    return rows


def rec_rows(pairs, titles, test_pairs, limit):
    rows = []
    for mid, score in pairs[:limit]:
        info = titles.get(mid, {})
        rating = test_pairs.get(mid)
        rows.append(
            {
                "movieId": int(mid),
                "title": info.get("title", str(mid)),
                "genres": info.get("genres", ""),
                "score": round(float(score), 4),
                "in_test": rating is not None,
                "test_rating": None if rating is None else float(rating),
            }
        )
    return rows


def build_example(uid, train, test_by_user, train_counts, genres, titles, recs, k):
    liked = train[(train["userId"] == uid) & (train["rating"] >= 4)]
    bag = []
    for mid in liked["movieId"]:
        bag.extend(genres.get(int(mid), set()))
    top_genres = []
    if bag:
        counts = pd.Series(bag).value_counts()
        top_genres = [
            {"genre": str(name), "share": round(float(val / counts.sum()), 3)}
            for name, val in counts.head(3).items()
        ]
    lists = {}
    for name, user_recs in recs.items():
        lists[name] = rec_rows(user_recs.get(uid, []), titles, test_by_user[uid], k)
    return {
        "userId": int(uid),
        "segment": user_segment(train_counts[uid]),
        "train_ratings": int(train_counts[uid]),
        "top_genres": top_genres,
        "history": history_rows(train, titles, uid),
        "recs": lists,
    }


def sample_users(users, train_counts, focused, beginner, limit=12):
    short = [uid for uid in users if user_segment(train_counts[uid]) == "short"]
    active = [uid for uid in users if user_segment(train_counts[uid]) == "active"]
    picked = []
    for pool in (short, active):
        for uid in pool:
            if uid in (focused, beginner) or uid in picked:
                continue
            picked.append(uid)
            if len([x for x in picked if user_segment(train_counts[x]) == user_segment(train_counts[pool[0]])]) >= limit // 2:
                break
    return picked[:limit]


def save_recs_json(path, k, examples, sample, titles, recs, test_by_user, train_counts):
    sample_rows = []
    for uid in sample:
        lists = {}
        for name, user_recs in recs.items():
            lists[name] = rec_rows(user_recs.get(uid, []), titles, test_by_user.get(uid, {}), k)
        sample_rows.append(
            {
                "userId": int(uid),
                "segment": user_segment(train_counts[uid]),
                "train_ratings": int(train_counts[uid]),
                "recs": lists,
            }
        )
    payload = {
        "dataset": "movielens",
        "k": int(k),
        "examples": examples,
        "sample": sample_rows,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_result_plots(per_model, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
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
    labels = {"popular": "популярное", "content": "контент", "svd": "SVD", "als": "ALS"}
    colors = {"popular": "#7f8c8d", "content": "#2980b9", "svd": "#1e8449", "als": "#d35400"}
    names = [name for name in MODEL_ORDER if name in per_model]

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    import numpy as np

    x = np.arange(len(names))
    width = 0.36
    prec = [per_model[name]["all"][10]["precision"] for name in names]
    ndcg = [per_model[name]["all"][10]["ndcg"] for name in names]
    ax.bar(x - width / 2, prec, width, label="Precision@10", color="#3d5a80")
    ax.bar(x + width / 2, ndcg, width, label="NDCG@10", color="#e09f3e")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[name] for name in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Значение")
    ax.set_title("Качество на всех пользователях, K = 10")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "metrics.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    cov = [per_model[name]["all"][10]["coverage"] for name in names]
    ax.bar([labels[name] for name in names], cov, color=[colors[name] for name in names])
    ax.set_ylim(0, max(cov + [0.01]) * 1.25)
    ax.set_ylabel("Доля каталога")
    ax.set_title("Какая часть каталога вообще попадает в списки")
    fig.tight_layout()
    fig.savefig(folder / "coverage.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = np.arange(len(names))
    short = [per_model[name]["short"][10]["ndcg"] for name in names]
    active = [per_model[name]["active"][10]["ndcg"] for name in names]
    ax.bar(x - width / 2, short, width, label="мало истории", color="#5c6b73")
    ax.bar(x + width / 2, active, width, label="активные", color="#1e8449")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[name] for name in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("NDCG@10")
    ax.set_title("Одна и та же модель на разных пользователях")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "segments.png", dpi=140)
    plt.close(fig)


def print_table(per_model, k=10):
    print(f"\nМетрики @ {k}, среднее по пользователям")
    header = f"{'модель':<10}{'группа':<10}{'P':>8}{'R':>8}{'MAP':>8}{'NDCG':>8}{'покрыт.':>9}{'разн.':>8}"
    print(header)
    for name in MODEL_ORDER:
        if name not in per_model:
            continue
        for segment in ("all", "short", "active"):
            pack = per_model[name][segment][k]
            print(
                f"{name:<10}{segment:<10}"
                f"{pack['precision']:8.3f}{pack['recall']:8.3f}{pack['map']:8.3f}"
                f"{pack['ndcg']:8.3f}{pack['coverage']:9.3f}{pack['diversity']:8.3f}"
            )


def run_split(train, test, movies, genres, model_names, k_rec, ks, with_examples):
    users, test_by_user, train_counts = eval_user_ids(train, test)
    print(f"Пользователей в оценке: {len(users)}")
    recs = fit_models(model_names, train, movies, users, k_rec)
    titles = movie_titles(movies)
    catalog = set(int(x) for x in train["movieId"].unique())
    pop_top = popular_top_ids(train, 100)
    rows, per_model, eval_users = evaluate(
        recs,
        test_by_user,
        train_counts,
        lambda uid: user_segment(train_counts[uid]),
        catalog,
        genres,
        pop_top,
        ks,
    )
    examples = []
    sample = []
    if with_examples and set(MODEL_ORDER).issubset(recs.keys()):
        focused, beginner = pick_examples(train, test_by_user, train_counts, genres, eval_users)
        for uid in (focused, beginner):
            if uid is None:
                continue
            examples.append(
                build_example(uid, train, test_by_user, train_counts, genres, titles, recs, 5)
            )
        sample = sample_users(eval_users, train_counts, focused, beginner)
    return {
        "rows": rows,
        "per_model": per_model,
        "recs": recs,
        "examples": examples,
        "sample": sample,
        "titles": titles,
        "test_by_user": test_by_user,
        "train_counts": train_counts,
        "n_users": len(eval_users),
    }


def slim_metrics(per_model, ks):
    # в json не тащим лишнее, только то, что нужно отчету
    out = {}
    for name, segments in per_model.items():
        out[name] = {}
        for segment, by_k in segments.items():
            out[name][segment] = {}
            for k, pack in by_k.items():
                if int(k) not in ks and int(k) not in (5, 10, 20):
                    continue
                out[name][segment][str(k)] = pack
    return out


def main():
    args = parse_args()
    if args.k < 1:
        raise SystemExit("K должен быть хотя бы 1")
    root = Path(args.data_root)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    do_eval = args.evaluate or args.model == "all"
    names = models_for_run(args.model, do_eval)

    print("Читаю MovieLens...")
    ratings, movies, tags = load_tables(root)
    train, test = split_by_user_time(ratings)
    genres = genre_map(movies)
    stats = describe_data(ratings, movies, tags, train, test)
    save_eda_plots(ratings, out / "figures")
    print(
        f"Оценок {stats['n_ratings']}, пользователей {stats['n_users']}, "
        f"разреженность {stats['sparsity']:.3f}"
    )
    print(f"Обучение {stats['n_train']}, проверка {stats['n_test']}")

    k_rec = max(args.k, max(KS))
    ks = tuple(sorted(set(KS) | {args.k}))
    main_run = run_split(train, test, movies, genres, names, k_rec, ks, with_examples=True)
    if do_eval:
        print_table(main_run["per_model"], k=10)
        rows = pd.DataFrame(main_run["rows"])
        rows = rows.sort_values(["model", "segment", "metric", "k"])
        rows.to_csv(out / "metrics.csv", index=False)
        save_result_plots(main_run["per_model"], out / "figures")

        print("Считаю контрольный разрез одним порогом по времени...")
        g_train, g_test, cutoff = split_global_time(ratings, 0.8)
        g_run = run_split(
            g_train, g_test, movies, genres, names, k_rec, (10,), with_examples=False
        )
        print_table(g_run["per_model"], k=10)
        global_stats = {
            "cutoff": str(pd.to_datetime(int(cutoff), unit="s")),
            "n_train": int(len(g_train)),
            "n_test": int(len(g_test)),
            "n_users": g_run["n_users"],
            "metrics": slim_metrics(g_run["per_model"], (10,)),
        }
    else:
        global_stats = None

    if main_run["examples"] or main_run["sample"]:
        save_recs_json(
            out / "recs.json",
            args.k,
            main_run["examples"],
            main_run["sample"],
            main_run["titles"],
            main_run["recs"],
            main_run["test_by_user"],
            main_run["train_counts"],
        )

    summary = {
        "dataset": "ml-latest-small",
        "k": args.k,
        "models": names,
        "split": "последние 20% оценок каждого пользователя по времени",
        "relevance": "оценка 4 и выше",
        "short_max": SHORT_MAX,
        "active_min": ACTIVE_MIN,
        "eda": stats,
        "metrics": slim_metrics(main_run["per_model"], ks) if do_eval else {},
        "global_split": global_stats,
        "examples": main_run["examples"],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово, файлы в {out}")


if __name__ == "__main__":
    main()
