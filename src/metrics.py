from collections.abc import Hashable, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics import roc_auc_score


APNormalization = Literal["min_k", "all_relevant"]
RelevanceMode = Literal["feedback", "all_interactions"]
RelevantItems = dict[Hashable, dict[Hashable, float]]
DEFAULT_TAIL_FRACTION = 0.8


def _validate_columns(
    frame: pd.DataFrame, name: str, columns: tuple[str, ...]
) -> None:
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"{name}: отсутствует обязательный столбец {column}.")
        values = frame[column]
        if isinstance(values, pd.DataFrame):
            raise ValueError(f"{name}: столбец {column} повторяется.")
        if values.isna().any():
            raise ValueError(f"{name}: столбец {column} содержит пропуски.")


def _relevant_items(ground_truth: pd.DataFrame, relevance_mode: RelevanceMode) -> RelevantItems:
    _validate_columns(ground_truth, "ground_truth", ("user_id", "item_id"))
    if ground_truth.empty:
        raise ValueError("ground_truth должен содержать хотя бы одну пару user_id и item_id.")

    if relevance_mode == "all_interactions":
        items_by_user = ground_truth.groupby("user_id", sort=False, observed=True)["item_id"]
        return {user_id: dict.fromkeys(items, 1.0) for user_id, items in items_by_user}
    if relevance_mode != "feedback":
        raise ValueError("relevance_mode должен быть feedback или all_interactions.")

    _validate_columns(ground_truth, "ground_truth", ("relevance_binary", "relevance_graded"))
    binary = ground_truth["relevance_binary"]
    graded = ground_truth["relevance_graded"]
    if not binary.isin([0, 1]).all():
        raise ValueError("ground_truth: relevance_binary должен содержать только 0 и 1.")
    if (
        not pd.api.types.is_numeric_dtype(graded)
        or pd.api.types.is_complex_dtype(graded)
        or not np.isfinite(graded).all()
        or graded.lt(0).any()
    ):
        raise ValueError("ground_truth: relevance_graded должен содержать конечные неотрицательные числа.")
    if not binary.eq(1).eq(graded.gt(0)).all():
        raise ValueError("ground_truth: relevance_binary должен быть равен 1 при relevance_graded > 0.")

    positives = ground_truth.loc[binary.eq(1), ["user_id", "item_id", "relevance_graded"]]
    unique_pairs = positives.groupby(["user_id", "item_id"], sort=False, observed=True, as_index=False).max()
    return {
        user_id: dict(zip(pairs["item_id"], pairs["relevance_graded"], strict=True))
        for user_id, pairs in unique_pairs.groupby("user_id", sort=False, observed=True)
    }


def _top_recommendations(recommendations: pd.DataFrame, k: int) -> pd.DataFrame:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k должен быть положительным целым числом.")
    _validate_columns(recommendations, "recommendations", ("user_id", "recs"))
    if recommendations.duplicated(["user_id", "recs"]).any():
        raise ValueError("recommendations содержит повторяющиеся пары user_id и recs.")
    return recommendations.groupby("user_id", sort=False, observed=True).head(int(k))


def _ranking_metrics(
    top: pd.DataFrame, relevant: RelevantItems, k: int, ap_normalization: APNormalization
) -> dict[str, float]:
    if ap_normalization not in ("min_k", "all_relevant"):
        raise ValueError("ap_normalization должен быть min_k или all_relevant.")

    totals = dict.fromkeys(("Precision", "Recall", "HitRate", "MAP", "DCG", "NDCG", "MRR"), 0.0)
    if not relevant:
        return totals

    recommendations_by_user = top.groupby("user_id", sort=False, observed=True)["recs"]
    longest_ranking = 0 if top.empty else int(recommendations_by_user.size().max())
    max_relevant_count = max(map(len, relevant.values()))
    max_rank = min(k, max(longest_ranking, max_relevant_count))
    discounts = 1 / np.log2(np.arange(2, max_rank + 2))
    for user_id, items in recommendations_by_user:
        relevant_items = relevant.get(user_id)
        if not relevant_items:
            continue
        gains = np.fromiter((relevant_items.get(item_id, 0) for item_id in items), dtype=float, count=len(items))
        hit_positions = np.flatnonzero(gains)
        hits = len(hit_positions)
        if hits == 0:
            continue

        relevant_count = len(relevant_items)
        ideal_hits = min(k, relevant_count)
        ap_denominator = ideal_hits if ap_normalization == "min_k" else relevant_count
        ranks = hit_positions + 1
        dcg = gains @ discounts[:len(gains)]
        ideal_gains = sorted(relevant_items.values(), reverse=True)[:ideal_hits]
        ideal_dcg = np.dot(ideal_gains, discounts[:ideal_hits])
        totals["Precision"] += hits / k
        totals["Recall"] += hits / relevant_count
        totals["HitRate"] += 1
        totals["MAP"] += (np.arange(1, hits + 1) / ranks).sum() / ap_denominator
        totals["DCG"] += dcg
        totals["NDCG"] += dcg / ideal_dcg
        totals["MRR"] += 1 / ranks[0]

    return {name: float(total / len(relevant)) for name, total in totals.items()}


def _evaluate_ranking(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int,
    ap_normalization: APNormalization = "min_k",
    relevance_mode: RelevanceMode = "feedback",
) -> dict[str, float]:
    relevant = _relevant_items(ground_truth, relevance_mode)
    top = _top_recommendations(recommendations, k)
    return _ranking_metrics(top, relevant, k, ap_normalization)


def precision_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, relevance_mode=relevance_mode)["Precision"]


def recall_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, relevance_mode=relevance_mode)["Recall"]


def hit_rate_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, relevance_mode=relevance_mode)["HitRate"]


def average_precision_at_k(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int = 10,
    ap_normalization: APNormalization = "min_k",
    *,
    relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, ap_normalization, relevance_mode)["MAP"]


def mean_average_precision_at_k(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    k: int = 10,
    ap_normalization: APNormalization = "min_k",
    *,
    relevance_mode: RelevanceMode = "feedback",
) -> float:
    return average_precision_at_k(
        recommendations, ground_truth, k, ap_normalization, relevance_mode=relevance_mode
    )


def dcg_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, relevance_mode=relevance_mode)["DCG"]


def ndcg_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, relevance_mode=relevance_mode)["NDCG"]


def reciprocal_rank_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return _evaluate_ranking(recommendations, ground_truth, k, relevance_mode=relevance_mode)["MRR"]


def mean_reciprocal_rank_at_k(
    recommendations: pd.DataFrame, ground_truth: pd.DataFrame, k: int = 10,
    *, relevance_mode: RelevanceMode = "feedback",
) -> float:
    return reciprocal_rank_at_k(recommendations, ground_truth, k, relevance_mode=relevance_mode)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _roc_auc(scores: pd.DataFrame, relevant: RelevantItems) -> float:
    _validate_columns(scores, "scores", ("user_id", "item_id", "score"))
    score_dtype = scores["score"].dtype
    if (
        not pd.api.types.is_numeric_dtype(score_dtype)
        or pd.api.types.is_complex_dtype(score_dtype)
        or not np.isfinite(scores["score"].to_numpy()).all()
    ):
        raise ValueError("scores: столбец score должен содержать конечные действительные числа.")

    user_aucs: list[float] = []
    for user_id, candidates in scores.groupby("user_id", sort=False, observed=True):
        if not candidates["item_id"].is_unique:
            raise ValueError(f"scores: повторяющиеся item_id для user_id={user_id}.")
        if user_id not in relevant:
            continue
        labels = candidates["item_id"].isin(relevant[user_id])
        positives = int(labels.sum())
        negatives = len(labels) - positives
        if positives == 0 or negatives == 0:
            continue
        user_aucs.append(float(roc_auc_score(labels, candidates["score"])))
    return _mean(user_aucs)


def roc_auc(
    scores: pd.DataFrame, ground_truth: pd.DataFrame, *, relevance_mode: RelevanceMode = "feedback"
) -> float:
    return _roc_auc(scores, _relevant_items(ground_truth, relevance_mode))


def _catalog_metrics(
    recommendations: pd.DataFrame, top: pd.DataFrame, train: pd.DataFrame, tail_fraction: float
) -> dict[str, float]:
    if not 0 < tail_fraction <= 1:
        raise ValueError("tail_fraction должен быть больше 0 и не больше 1.")
    _validate_columns(train, "train", ("user_id", "item_id"))
    if train.empty:
        raise ValueError("train должен содержать хотя бы один item_id.")

    popularity = train.groupby("item_id", sort=False, observed=True)["user_id"].nunique()
    all_recommended_items = pd.Index(recommendations["recs"].unique())
    unknown_items = all_recommended_items.difference(popularity.index, sort=False)
    if len(unknown_items):
        raise ValueError(f"В train отсутствуют рекомендованные item_id: {unknown_items[:5].tolist()}.")

    recommended_items = pd.Index(top["recs"].unique())
    recommended_popularity = top["recs"].map(popularity)
    average_popularity = recommended_popularity.groupby(top["user_id"], observed=True).mean().mean()
    novelty = -np.log2(recommended_popularity / popularity.sum())

    tail_size = max(1, int(len(popularity) * tail_fraction))
    tail = popularity.sort_index().sort_values(kind="stable").index[:tail_size]
    return {
        "Coverage": len(recommended_items) / len(popularity),
        "Novelty": float(novelty.groupby(top["user_id"], observed=True).mean().mean()),
        "AveragePopularity": float(average_popularity),
        "PopularityBias": float(average_popularity / popularity.mean()),
        "LongTailCoverage": len(recommended_items.intersection(tail)) / tail_size,
    }


def coverage_at_k(recommendations: pd.DataFrame, train: pd.DataFrame, k: int = 10) -> float:
    top = _top_recommendations(recommendations, k)
    return _catalog_metrics(recommendations, top, train, DEFAULT_TAIL_FRACTION)["Coverage"]


def novelty_at_k(recommendations: pd.DataFrame, train: pd.DataFrame, k: int = 10) -> float:
    top = _top_recommendations(recommendations, k)
    return _catalog_metrics(recommendations, top, train, DEFAULT_TAIL_FRACTION)["Novelty"]


def average_popularity_at_k(
    recommendations: pd.DataFrame, train: pd.DataFrame, k: int = 10
) -> float:
    top = _top_recommendations(recommendations, k)
    return _catalog_metrics(recommendations, top, train, DEFAULT_TAIL_FRACTION)["AveragePopularity"]


def popularity_bias_at_k(
    recommendations: pd.DataFrame, train: pd.DataFrame, k: int = 10
) -> float:
    top = _top_recommendations(recommendations, k)
    return _catalog_metrics(recommendations, top, train, DEFAULT_TAIL_FRACTION)["PopularityBias"]


def long_tail_coverage_at_k(
    recommendations: pd.DataFrame,
    train: pd.DataFrame,
    k: int = 10,
    tail_fraction: float = DEFAULT_TAIL_FRACTION,
) -> float:
    top = _top_recommendations(recommendations, k)
    return _catalog_metrics(recommendations, top, train, tail_fraction)["LongTailCoverage"]


def _diversity(top: pd.DataFrame, item_embeddings: pd.DataFrame) -> float:
    if not item_embeddings.index.is_unique or item_embeddings.index.hasnans:
        raise ValueError("item_embeddings: индекс item_id должен быть уникальным и без пропусков.")
    if not len(item_embeddings.columns) or any(
        not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype)
        for dtype in item_embeddings.dtypes
    ):
        raise ValueError("item_embeddings должен содержать столбцы с действительными числами.")

    embeddings = item_embeddings.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(embeddings).all():
        raise ValueError("item_embeddings должен содержать конечные значения.")
    scales = np.max(np.abs(embeddings), axis=1)
    nonzero = scales > 0
    vectors = embeddings[nonzero] / scales[nonzero, None]
    embedding_items = item_embeddings.index[nonzero]

    user_diversities: list[float] = []
    for _, items in top.groupby("user_id", sort=False, observed=True)["recs"]:
        positions = embedding_items.get_indexer(items)
        user_vectors = vectors[positions[positions >= 0]]
        if len(user_vectors) < 2:
            continue
        user_diversities.append(float(pdist(user_vectors, metric="cosine").mean()))
    return _mean(user_diversities)


def diversity_at_k(
    recommendations: pd.DataFrame, item_embeddings: pd.DataFrame, k: int = 10
) -> float:
    return _diversity(_top_recommendations(recommendations, k), item_embeddings)


def _serendipity(
    top: pd.DataFrame,
    relevant: RelevantItems,
    baseline_recommendations: Sequence[Hashable],
    k: int,
) -> float:
    baseline = pd.Index(baseline_recommendations, tupleize_cols=False)
    if not baseline.is_unique or baseline.hasnans:
        raise ValueError("baseline_recommendations должен содержать уникальные item_id без пропусков.")
    baseline_items = set(baseline[:k])
    if not relevant:
        return 0.0
    useful_unexpected = 0
    for user_id, items in top.groupby("user_id", sort=False, observed=True)["recs"]:
        useful_items = set(items).intersection(relevant.get(user_id, {}))
        useful_unexpected += len(useful_items.difference(baseline_items))
    return useful_unexpected / (k * len(relevant))


def serendipity_at_k(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    baseline_recommendations: Sequence[Hashable],
    k: int = 10,
    *,
    relevance_mode: RelevanceMode = "feedback",
) -> float:
    relevant = _relevant_items(ground_truth, relevance_mode)
    top = _top_recommendations(recommendations, k)
    return _serendipity(top, relevant, baseline_recommendations, k)


def evaluate(
    recommendations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    train: pd.DataFrame | None = None,
    k: int = 10,
    ap_normalization: APNormalization = "min_k",
    item_embeddings: pd.DataFrame | None = None,
    baseline_recommendations: Sequence[Hashable] | None = None,
    scores: pd.DataFrame | None = None,
    relevance_mode: RelevanceMode = "feedback",
) -> dict[str, float]:
    relevant = _relevant_items(ground_truth, relevance_mode)
    top = _top_recommendations(recommendations, k)
    ranking = _ranking_metrics(top, relevant, k, ap_normalization)
    names = ("MAP", "NDCG", "Precision", "Recall", "HitRate", "MRR")
    results = {f"{name}@{k}": ranking[name] for name in names}

    if train is not None:
        catalog = _catalog_metrics(recommendations, top, train, DEFAULT_TAIL_FRACTION)
        results.update({f"{name}@{k}": score for name, score in catalog.items()})
    if item_embeddings is not None:
        results[f"Diversity@{k}"] = _diversity(top, item_embeddings)
    if baseline_recommendations is not None:
        results[f"Serendipity@{k}"] = _serendipity(top, relevant, baseline_recommendations, k)
    if scores is not None:
        results["ROC-AUC"] = _roc_auc(scores, relevant)
    return results
