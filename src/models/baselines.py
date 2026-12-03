from collections.abc import Hashable, Iterable, Mapping
from itertools import chain

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from src.relevance import POSITIVE_WEIGHTS, _positive_scores, _validate_watchtime, get_relevance


PAIR_COLUMNS = ("user_id", "item_id")
CONTEXT_COLUMNS = ("place", "platform", "agent")
DEFAULT_COEFFICIENTS = {
    "base": 1.0,
    "log_watchtime": 0.5,
    "like": 3.0,
    "share": 5.0,
    "bookmark": 5.0,
    "click_on_author": 1.0,
    "open_comments": 1.0,
}
GRADED_RELEVANCE_COEFFICIENTS = {
    **POSITIVE_WEIGHTS,
    "dislike": -5,
}


def _validate_columns(
    interactions: pd.DataFrame, columns: Iterable[str], source: str = "train"
) -> None:
    for column in columns:
        if column not in interactions.columns:
            raise ValueError(f"В {source} отсутствует столбец {column}.")
        if interactions[column].isna().any():
            raise ValueError(f"В {source} столбец {column} содержит пропуски.")


def _validate_input(train: pd.DataFrame, k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k должен быть положительным целым числом.")
    _validate_columns(train, PAIR_COLUMNS)


def _validate_context(train: pd.DataFrame, context_col: str) -> None:
    if context_col not in CONTEXT_COLUMNS:
        raise ValueError("context_col должен быть одним из place, platform, agent.")
    _validate_columns(train, (context_col,))


def _validate_alpha(alpha: float) -> None:
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha должен быть конечным неотрицательным числом.")


def _catalog(train: pd.DataFrame) -> pd.Index:
    return pd.Index(train["item_id"].unique()).sort_values()


def _seen_items(train: pd.DataFrame) -> dict[Hashable, set[Hashable]]:
    return train.groupby("user_id", observed=True, sort=False)["item_id"].agg(set).to_dict()


def _global_popularity(train: pd.DataFrame) -> pd.Series:
    return train.groupby("item_id", sort=True, observed=True).size()


def _rank_items(scores: pd.Series) -> list[Hashable]:
    return scores.sort_index().sort_values(ascending=False, kind="stable").index.tolist()


def _select_items(
    ranking: Iterable[Hashable],
    seen_items: set[Hashable],
    k: int,
    fallback: Iterable[Hashable] = (),
) -> list[Hashable]:
    selected: list[Hashable] = []
    selected_items: set[Hashable] = set()
    for item_id in chain(ranking, fallback):
        if item_id in seen_items or item_id in selected_items:
            continue
        selected.append(item_id)
        selected_items.add(item_id)
        if len(selected) == k:
            break
    return selected


def _recommend_from_rankings(
    train: pd.DataFrame,
    user_ids: Iterable[Hashable],
    k: int,
    ranking: Iterable[Hashable],
    filter_seen: bool,
    fallback: Iterable[Hashable] = (),
    user_rankings: Mapping[Hashable, Iterable[Hashable]] | None = None,
) -> pd.DataFrame:
    rows: list[tuple[Hashable, Hashable]] = []
    histories = _seen_items(train) if filter_seen else {}
    for user_id in dict.fromkeys(user_ids):
        user_ranking = ranking if user_rankings is None else user_rankings.get(user_id, ranking)
        items = _select_items(user_ranking, histories.get(user_id, set()), k, fallback)
        rows.extend((user_id, item_id) for item_id in items)
    return pd.DataFrame(rows, columns=["user_id", "recs"])


def random_recommender(
    train: pd.DataFrame,
    user_ids: Iterable[Hashable],
    k: int = 10,
    filter_seen: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    _validate_input(train, k)
    catalog = _catalog(train).tolist()
    histories = _seen_items(train) if filter_seen else {}
    generator = np.random.default_rng(random_state)
    rows: list[tuple[Hashable, Hashable]] = []
    for user_id in dict.fromkeys(user_ids):
        seen_items = histories.get(user_id, set())
        available = [item_id for item_id in catalog if item_id not in seen_items]
        positions = generator.choice(len(available), size=min(k, len(available)), replace=False)
        rows.extend((user_id, available[position]) for position in positions)
    return pd.DataFrame(rows, columns=["user_id", "recs"])


def top_pop(
    train: pd.DataFrame, user_ids: Iterable[Hashable], k: int = 10, filter_seen: bool = True
) -> pd.DataFrame:
    _validate_input(train, k)
    if filter_seen:
        ranking = _rank_items(_global_popularity(train))
    else:
        original_counts = train.groupby("item_id", as_index=False)["user_id"].count()
        ranking = original_counts.sort_values("user_id", ascending=False)["item_id"].tolist()
    return _recommend_from_rankings(train, user_ids, k, ranking, filter_seen)


def top_liked(
    train: pd.DataFrame, user_ids: Iterable[Hashable], k: int = 10, filter_seen: bool = True
) -> pd.DataFrame:
    _validate_input(train, k)
    _validate_columns(train, ("like",))
    statistics = train.groupby("item_id", observed=True)["like"].agg(likes="sum", views="size")
    ranking = statistics.sort_values(
        ["likes", "views", "item_id"], ascending=[False, False, True]
    ).index.tolist()
    return _recommend_from_rankings(train, user_ids, k, ranking, filter_seen)


def top_like_rate(
    train: pd.DataFrame,
    user_ids: Iterable[Hashable],
    k: int = 10,
    filter_seen: bool = True,
    alpha: float = 100,
) -> pd.DataFrame:
    _validate_input(train, k)
    _validate_columns(train, ("like",))
    _validate_alpha(alpha)
    statistics = train.groupby("item_id", observed=True)["like"].agg(likes="sum", views="size")
    global_like_rate = train["like"].mean()
    scores = (statistics["likes"] + alpha * global_like_rate) / (statistics["views"] + alpha)
    return _recommend_from_rankings(train, user_ids, k, _rank_items(scores), filter_seen)


def top_watch_time(
    train: pd.DataFrame, user_ids: Iterable[Hashable], k: int = 10, filter_seen: bool = True
) -> pd.DataFrame:
    _validate_input(train, k)
    _validate_columns(train, ("timespent",))
    scores = train.groupby("item_id", observed=True)["timespent"].mean()
    return _recommend_from_rankings(train, user_ids, k, _rank_items(scores), filter_seen)


def _resolve_coefficients(
    defaults: Mapping[str, float], coefficients: Mapping[str, float] | None
) -> dict[str, float]:
    overrides = {} if coefficients is None else coefficients
    if unknown := overrides.keys() - defaults.keys():
        raise ValueError(f"Неизвестные коэффициенты: {sorted(unknown)}.")
    values = {**defaults, **overrides}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Коэффициенты должны быть конечными числами.")
    return values


def _legacy_relevance_weights(
    train: pd.DataFrame, coefficients: Mapping[str, float] | None
) -> pd.Series:
    values = _resolve_coefficients(GRADED_RELEVANCE_COEFFICIENTS, coefficients)
    dislike_weight = values.pop("dislike")
    _validate_columns(train, ("dislike",))
    scores = _positive_scores(train, train, values) + dislike_weight * train["dislike"].astype(int)
    return scores.rename("weight")


def get_interaction_weights(
    train: pd.DataFrame,
    weighting: str = "binary",
    coefficients: Mapping[str, float] | None = None,
) -> pd.Series:
    weightings = {
        "binary", "watchtime", "log_watchtime", "positive", "combined",
        "combined_without_dislikes", "log_watchtime_without_dislikes", "graded_relevance",
        "relevance_binary", "relevance_graded",
    }
    if weighting not in weightings:
        raise ValueError(f"Неизвестный способ взвешивания: {weighting}.")
    if weighting == "binary":
        return pd.Series(1, index=train.index, name="weight")
    if weighting == "positive":
        reaction_columns = ["like", "share", "bookmark"]
        _validate_columns(train, reaction_columns)
        return train[reaction_columns].astype(int).sum(axis=1).rename("weight")

    if weighting == "graded_relevance":
        return _legacy_relevance_weights(train, coefficients)
    if weighting in ("relevance_binary", "relevance_graded"):
        return get_relevance(train, train)[weighting].rename("weight")
    _validate_watchtime(train, "train")
    if weighting == "watchtime":
        return train["timespent"].rename("weight")

    log_watchtime = np.log1p(train["timespent"])
    weights = log_watchtime
    if weighting.startswith("combined"):
        reaction_columns = ["like", "share", "bookmark", "click_on_author", "open_comments"]
        _validate_columns(train, reaction_columns)
        values = _resolve_coefficients(DEFAULT_COEFFICIENTS, coefficients)
        weights = values["base"] + values["log_watchtime"] * log_watchtime
        for column in reaction_columns:
            weights += values[column] * train[column].astype(int)
    if weighting.endswith("_without_dislikes"):
        _validate_columns(train, ("dislike",))
        weights = weights.mask(train["dislike"].astype(bool), 0)
    return weights.rename("weight")


def weighted_top_pop(
    train: pd.DataFrame,
    user_ids: Iterable[Hashable],
    k: int = 10,
    filter_seen: bool = True,
    weighting: str = "binary",
    coefficients: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    _validate_input(train, k)
    weights = get_interaction_weights(train, weighting, coefficients)
    scores = weights.groupby(train["item_id"], observed=True).sum()
    ranking = _rank_items(scores[scores > 0])
    fallback = _rank_items(_global_popularity(train))
    return _recommend_from_rankings(train, user_ids, k, ranking, filter_seen, fallback)


def _user_context_counts(train: pd.DataFrame, context_col: str) -> pd.Series:
    return train.groupby(["user_id", context_col], observed=True).size()


def main_context_by_user(train: pd.DataFrame, context_col: str = "place") -> pd.DataFrame:
    _validate_columns(train, ("user_id",))
    _validate_context(train, context_col)
    counts = _user_context_counts(train, context_col)
    totals = counts.groupby(level="user_id").transform("sum")
    return (
        counts.rename("interactions")
        .to_frame()
        .assign(context_share=counts / totals)
        .reset_index()
        .sort_values(["interactions", context_col], ascending=[False, True])
        .drop_duplicates("user_id")
        .set_index("user_id")[[context_col, "context_share"]]
    )


def segment_top_pop(
    train: pd.DataFrame,
    user_ids: Iterable[Hashable],
    k: int = 10,
    filter_seen: bool = True,
    context_col: str = "place",
) -> pd.DataFrame:
    _validate_input(train, k)
    user_context = main_context_by_user(train, context_col)[context_col]
    counts = train.groupby([context_col, "item_id"], observed=True).size().rename("views")
    context_rankings = (
        counts.reset_index()
        .sort_values(["views", "item_id"], ascending=[False, True])
        .groupby(context_col, observed=True)["item_id"]
        .agg(list)
    )
    user_rankings = {user_id: context_rankings[context] for user_id, context in user_context.items()}
    fallback = _rank_items(_global_popularity(train))
    return _recommend_from_rankings(
        train, user_ids, k, (), filter_seen, fallback, user_rankings
    )


def _context_item_probabilities(
    train: pd.DataFrame, context_col: str, catalog: pd.Index, alpha: float
) -> pd.DataFrame:
    counts = (
        train.groupby([context_col, "item_id"], observed=True).size()
        .unstack(fill_value=0)
        .reindex(columns=catalog, fill_value=0)
        .astype(np.float32)
    )
    context_totals = counts.sum(axis=1)
    if alpha:
        item_totals = counts.sum(axis=0)
        global_probabilities = item_totals / item_totals.sum()
        counts += np.float32(alpha) * global_probabilities
    return counts.div(context_totals + np.float32(alpha), axis=0)


def weighted_segment_top_pop(
    train: pd.DataFrame,
    user_ids: Iterable[Hashable],
    k: int = 10,
    filter_seen: bool = True,
    context_col: str = "place",
    alpha: float = 0,
    batch_size: int = 256,
) -> pd.DataFrame:
    _validate_input(train, k)
    _validate_context(train, context_col)
    _validate_alpha(alpha)
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size должен быть положительным целым числом.")

    users = list(dict.fromkeys(user_ids))
    if train.empty or not users:
        return pd.DataFrame(columns=["user_id", "recs"])

    catalog = _catalog(train)
    items = catalog.tolist()
    item_positions = {item_id: position for position, item_id in enumerate(items)}
    fallback = _rank_items(_global_popularity(train))
    histories = _seen_items(train) if filter_seen else {}

    context_item = _context_item_probabilities(train, context_col, catalog, alpha)
    context_counts = (
        _user_context_counts(train, context_col).unstack(fill_value=0)
        .reindex(columns=context_item.index, fill_value=0)
    )
    user_context = normalize(
        csr_matrix(context_counts.to_numpy(dtype=np.float32)), norm="l1", copy=False
    )
    context_item_values = context_item.to_numpy(dtype=np.float32)
    user_positions = context_counts.index.get_indexer(users)

    rows: list[tuple[Hashable, Hashable]] = []
    for start in range(0, len(users), batch_size):
        batch_positions = user_positions[start:start + batch_size]
        scores = iter(user_context[batch_positions[batch_positions >= 0]] @ context_item_values)
        for user_id, position in zip(users[start:start + batch_size], batch_positions):
            seen_items = histories.get(user_id, set())
            ranking: Iterable[Hashable] = ()
            if position >= 0:
                user_scores = next(scores)
                user_scores[[item_positions[item_id] for item_id in seen_items]] = 0
                positive_positions = np.flatnonzero(user_scores > 0)
                order = np.argsort(-user_scores[positive_positions], kind="stable")[:k]
                ranking = (items[index] for index in positive_positions[order])
            selected = _select_items(ranking, seen_items, k, fallback)
            rows.extend((user_id, item_id) for item_id in selected)
    return pd.DataFrame(rows, columns=["user_id", "recs"])
