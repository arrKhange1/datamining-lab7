# Precision, Recall, MAP, NDCG и еще покрытие с разнообразием.

import numpy as np

REL_THRESHOLD = 4.0

MODEL_ORDER = ["popular", "content", "svd", "als"]
SEGMENT_ORDER = ["all", "short", "active", "middle"]


def _check_formulas():
    from sklearn.metrics import ndcg_score

    ranked = [1, 2, 3, 4]
    relevant = {1, 3}
    if abs(precision_at(ranked, relevant, 4) - 0.5) > 1e-9:
        raise RuntimeError("Precision считается не так")
    if abs(recall_at(ranked, relevant, 4) - 1.0) > 1e-9:
        raise RuntimeError("Recall считается не так")
    # попадания на местах 1 и 3: (1 + 2/3) / 2
    if abs(average_precision(ranked, relevant, 4) - (1 + 2 / 3) / 2) > 1e-9:
        raise RuntimeError("MAP считается не так")

    # тот же счет, что у sklearn, на списке без ничьих
    y_true = np.array([[5.0, 4.0, 0.0, 0.0]])
    y_score = np.array([[0.2, 3.0, 1.0, 0.1]])
    # по убыванию score: оценка 4, потом 0, потом 5, потом 0
    order = [11, 12, 10, 13]
    graded = {10: 5.0, 11: 4.0, 12: 0.0, 13: 0.0}
    mine = ndcg_at(order, graded, 4)
    theirs = float(ndcg_score(y_true, y_score, k=4, ignore_ties=True))
    if abs(mine - theirs) > 1e-6:
        raise RuntimeError(f"NDCG не совпал со sklearn: {mine} против {theirs}")


def precision_at(ranked, relevant, k):
    if k <= 0:
        return 0.0
    hits = sum(1 for mid in ranked[:k] if mid in relevant)
    return hits / k


def recall_at(ranked, relevant, k):
    if not relevant:
        return 0.0
    hits = sum(1 for mid in ranked[:k] if mid in relevant)
    return hits / len(relevant)


def average_precision(ranked, relevant, k):
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for i, mid in enumerate(ranked[:k], start=1):
        if mid in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def _dcg(rels):
    # как в sklearn: выигрыш — это сама оценка, скидка 1 / log2(позиция + 1)
    if not rels:
        return 0.0
    rels = np.asarray(rels, dtype=float)
    discounts = 1.0 / np.log2(np.arange(1, len(rels) + 1) + 1)
    return float(np.sum(rels * discounts))


def ndcg_at(ranked, graded, k):
    rels = [graded.get(mid, 0.0) for mid in ranked[:k]]
    ideal_vals = sorted((v for v in graded.values() if v > 0), reverse=True)[:k]
    ideal = _dcg(ideal_vals)
    if ideal == 0:
        return 0.0
    return _dcg(rels) / ideal


def _jaccard_distance(left, right):
    if not left and not right:
        return 0.0
    union = len(left | right)
    if union == 0:
        return 0.0
    return 1.0 - len(left & right) / union


def list_diversity(movie_ids, genres):
    sets = [genres.get(mid, set()) for mid in movie_ids]
    if len(sets) < 2:
        return 0.0
    dists = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            dists.append(_jaccard_distance(sets[i], sets[j]))
    return float(np.mean(dists))


def evaluate(recs_by_model, test_by_user, train_counts, segment_of, catalog_ids, genres, pop_top, ks):
    """Считаем метрики по одним и тем же пользователям для каждой модели."""
    _check_formulas()
    eval_users = []
    graded = {}
    relevant = {}
    for uid, pairs in test_by_user.items():
        if uid not in train_counts:
            continue
        rel = {mid for mid, rating in pairs.items() if rating >= REL_THRESHOLD}
        if not rel:
            continue
        grades = {mid: rating for mid, rating in pairs.items() if rating >= REL_THRESHOLD}
        eval_users.append(uid)
        relevant[uid] = rel
        graded[uid] = grades

    rows = []
    per_model = {}
    for model, recs in recs_by_model.items():
        missing = [uid for uid in eval_users if uid not in recs]
        if missing:
            raise RuntimeError(f"У модели {model} нет списка для {len(missing)} пользователей")
        per_model[model] = {}
        for segment in SEGMENT_ORDER:
            if segment == "all":
                users = eval_users
            else:
                users = [uid for uid in eval_users if segment_of(uid) == segment]
            per_model[model][segment] = {}
            for k in ks:
                pack = _metrics_for_users(
                    users, recs, relevant, graded, catalog_ids, genres, pop_top, k
                )
                per_model[model][segment][int(k)] = pack
                for metric, value in pack.items():
                    rows.append(
                        {
                            "model": model,
                            "segment": segment,
                            "metric": metric,
                            "k": int(k),
                            "value": round(float(value), 6),
                        }
                    )
    return rows, per_model, eval_users


def _metrics_for_users(users, recs, relevant, graded, catalog_ids, genres, pop_top, k):
    if not users:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "map": 0.0,
            "ndcg": 0.0,
            "coverage": 0.0,
            "diversity": 0.0,
            "top100_share": 0.0,
            "users": 0.0,
        }
    precision = []
    recall = []
    ap = []
    ndcg = []
    diversity = []
    pop_share = []
    covered = set()
    for uid in users:
        ranked = [mid for mid, _ in recs[uid]]
        precision.append(precision_at(ranked, relevant[uid], k))
        recall.append(recall_at(ranked, relevant[uid], k))
        ap.append(average_precision(ranked, relevant[uid], k))
        ndcg.append(ndcg_at(ranked, graded[uid], k))
        head = ranked[:k]
        diversity.append(list_diversity(head, genres))
        if head:
            pop_share.append(sum(1 for mid in head if mid in pop_top) / len(head))
        else:
            pop_share.append(0.0)
        covered.update(head)
    catalog = max(len(catalog_ids), 1)
    return {
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
        "map": float(np.mean(ap)),
        "ndcg": float(np.mean(ndcg)),
        "coverage": len(covered) / catalog,
        "diversity": float(np.mean(diversity)),
        "top100_share": float(np.mean(pop_share)),
        "users": float(len(users)),
    }
