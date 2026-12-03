from collections.abc import Callable, Sequence

import pandas as pd

from src.metrics import APNormalization, evaluate
from src.models import baselines


ORIGINAL_TOP_POP = "TopPop VK"
FILTERED_TOP_POP = "Filtered TopPop"


def evaluate_feedback(
    recommendations: pd.DataFrame,
    truth: pd.DataFrame,
    catalog: pd.DataFrame | None = None,
    *,
    k: int,
    ap_normalization: APNormalization,
) -> dict[str, float]:
    scores = evaluate(recommendations, truth, train=catalog, k=k, ap_normalization=ap_normalization)
    names = {
        f"{metric}@{k}": f"{metric}@{k}_binary"
        for metric in ("MAP", "Precision", "Recall", "HitRate", "MRR")
    }
    names[f"NDCG@{k}"] = f"NDCG@{k}_graded"
    return {names.get(metric, metric): value for metric, value in scores.items()}


def evaluate_validation(
    recommendations: pd.DataFrame,
    *,
    truth: pd.DataFrame,
    interactions: pd.DataFrame,
    catalog: pd.DataFrame,
    k: int,
    ap_normalization: APNormalization,
) -> dict[str, float]:
    scores = evaluate_feedback(recommendations, truth, catalog, k=k, ap_normalization=ap_normalization)
    all_scores = evaluate(
        recommendations, interactions, k=k, ap_normalization=ap_normalization,
        relevance_mode="all_interactions",
    )
    for metric in ("MAP", "NDCG", "Recall"):
        scores[f"{metric}@{k}_all"] = all_scores[f"{metric}@{k}"]
    return scores


def reference_configurations(
    random_state: int,
    context_columns: Sequence[str],
    segment_alphas: Sequence[float],
) -> dict[str, tuple[Callable[..., pd.DataFrame], dict[str, object]]]:
    configurations = {
        "Random": (baselines.random_recommender, {"random_state": random_state}),
        ORIGINAL_TOP_POP: (baselines.top_pop, {"filter_seen": False}),
        FILTERED_TOP_POP: (baselines.top_pop, {"filter_seen": True}),
    }
    for weighting in ("watchtime", "relevance_binary", "relevance_graded"):
        configurations[f"Weighted TopPop · {weighting}"] = (
            baselines.weighted_top_pop, {"weighting": weighting},
        )
    for context in context_columns:
        configurations[f"Segment TopPop · {context}"] = (baselines.segment_top_pop, {"context_col": context})
        configurations[f"Weighted Segment TopPop · {context}"] = (
            baselines.weighted_segment_top_pop, {"context_col": context},
        )
    for alpha in segment_alphas:
        if alpha:
            configurations[f"Weighted Segment TopPop · place · α={alpha}"] = (
                baselines.weighted_segment_top_pop, {"context_col": "place", "alpha": alpha},
            )
    return configurations


def quantile_segments(values: pd.Series) -> pd.Series:
    bins = pd.qcut(values, q=4, duplicates="drop")
    count = len(bins.cat.categories)
    if count <= 1:
        return pd.Series("Единая группа", index=values.index)
    return bins.cat.rename_categories([f"Группа {index}" for index in range(1, count + 1)])


def model_comparison(
    baselines: pd.DataFrame,
    item_results: pd.DataFrame,
    user_results: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    map_metric = f"MAP@{k}_binary"
    metrics = [map_metric, f"NDCG@{k}_graded", f"Recall@{k}_binary", f"Coverage@{k}"]
    baseline = baselines.set_index("model")
    weighted = baseline.loc[baseline.index.str.startswith("Weighted TopPop · ")]
    rows = {
        "TopPop": baseline.loc[ORIGINAL_TOP_POP, metrics],
        "TopPop с фильтром": baseline.loc[FILTERED_TOP_POP, metrics],
        "Взвешенный TopPop": weighted.loc[weighted[map_metric].idxmax(), metrics],
        "ItemKNN": item_results.loc[item_results[map_metric].idxmax(), metrics],
        "UserKNN": user_results.loc[user_results[map_metric].idxmax(), metrics],
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Модель")
